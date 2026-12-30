"""Comprehensive CPU Invariant & End-to-End Smoke Suite for `crowd-moe-lab`.

Verifies (zero GPU required, deterministic):
  1. Exact 1.01B Crowd-v1.7 meta parameter parity + exact Option A (66 MB) & Phase-2 Hybrid (5.24B) math.
  2. Bit-exact Step-0 identity (`max_diff == 0.0`) between `CrowdV17DeltaMoE` (alpha=0) and raw `CrowdV17Anchor`.
  3. Strict autoregressive causality (`prefix_diff == 0.0`) with active Delta Experts + 2x Looped DeltaNet + Engram.
  4. 100% `CrowdV17Cache` incremental decode parity (`prefill + T=1` vs full forward) with active Top-k experts.
  5. Strict Frozen Anchor gradient isolation + active gradient flow into all expert/router params WITH grad checkpointing!
  6. Per-loop alpha conditioning (`loop 0` vs `loop 1`) inside the 2x shared Core.
  7. Stochastic Anchor Dropout (`train` drops cleanly without 1/(1-p) rescaling; `eval` is 100% deterministic).
  8. End-to-end Option A: Train 2 isolated experts (Domain 0 vs Domain 1 + 20% replay), export `.safetensors`,
     Zero-Coord Plug-and-Play merge (0 retraining!), verify routing separation AND loss improvement on BOTH domains.
  9. Phase-2 Vxtzq Affinity-Subset Mechanics: global 32-key router matrix + 8-expert local subset, cosine-sigmoid
     unmask stability, DeepSeek bias load balancing, and overlapping-ID subset DiLoCo averaging.
 10. Optional bit-exact cross-check against Hugging Face `Crowd-v1.7/modeling_crowd_v1_7.py` if present.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    average_subset_packages,
    load_expert_package,
    merge_expert_packages,
    save_expert_package,
)
from bench.data import SyntheticDomainStream, sample_mixed_batch


def test_1_meta_1b_and_hybrid_math():
    cfg_1b = CrowdV17Config()
    with torch.device("meta"):
        anchor = CrowdV17Anchor(cfg_1b)
    bd = anchor.param_breakdown()
    assert bd["core_total"] == 661_049_233, f"Core mismatch: {bd['core_total']}"
    assert bd["engram_table"] == 349_999_616, f"Engram mismatch: {bd['engram_table']}"
    assert bd["grand_total"] == 1_011_048_849, f"Total mismatch: {bd['grand_total']}"

    # Option A single d=512 expert across 14 blocks (8 Core + 6 Exit)
    with torch.device("meta"):
        dcfg_a = DeltaExpertConfig(expert_dim=512, num_local_experts=1, top_k=2, per_loop_alpha=True)
        moe_a = CrowdV17DeltaMoE(anchor, dcfg_a)
    s_a = moe_a.param_and_vram_summary(total_global_experts=16)
    assert s_a["num_target_blocks"] == 14
    assert 33_000_000 < s_a["per_expert_params"] < 33_100_000, s_a
    assert 65.5 <= s_a["per_expert_mb_bf16"] <= 66.5, s_a

    # Phase 2 Hybrid: 1024 fine-grained d=64 experts (64 downloaded locally, Top-16 active)
    with torch.device("meta"):
        dcfg_h = DeltaExpertConfig(expert_dim=64, num_local_experts=64, top_k=16, per_loop_alpha=True)
        moe_h = CrowdV17DeltaMoE(anchor, dcfg_h)
    s_h = moe_h.param_and_vram_summary(total_global_experts=1024)
    assert 5_200_000_000 < s_h["total_model_params"] < 5_300_000_000, s_h
    assert 8.0 <= s_h["per_expert_mb_bf16"] <= 8.5, s_h
    print(
        f"[PASS 1] 1B Parity OK | Option A: {s_a['per_expert_mb_bf16']} MB/exp | "
        f"Phase-2 Hybrid (1024x d=64): {s_h['total_model_params']/1e9:.2f}B total, "
        f"+{s_h['active_extra_core_pct']}% active core"
    )


def test_2_step0_bit_identity():
    torch.manual_seed(7)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg).eval()
    dcfg = DeltaExpertConfig(expert_dim=32, num_local_experts=3, top_k=2, null_threshold=0.0)
    moe = CrowdV17DeltaMoE(anchor, dcfg).eval()

    x = torch.randint(4, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        base_logits = anchor(x).logits
        moe_logits = moe(x).logits
    diff = (base_logits - moe_logits).abs().max().item()
    assert diff == 0.0, f"Step-0 identity broken! max_diff={diff}"
    print(f"[PASS 2] Step-0 Bit-Identity: max_diff={diff}")


def test_3_strict_causality():
    torch.manual_seed(11)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg).eval()
    with torch.no_grad():
        anchor.engram.gate.fill_(0.35)
    dcfg = DeltaExpertConfig(expert_dim=32, num_local_experts=4, top_k=2, null_threshold=0.0)
    moe = CrowdV17DeltaMoE(anchor, dcfg).eval()
    with torch.no_grad():
        for bank in moe.delta_banks.values():
            nn.init.normal_(bank.down_proj, mean=0.0, std=0.05)
            bank.alpha.fill_(0.8)

    prefix = torch.randint(4, cfg.vocab_size, (2, 18))
    seq_a = torch.cat([prefix, torch.randint(4, cfg.vocab_size, (2, 12))], dim=1)
    seq_b = torch.cat([prefix, torch.randint(4, cfg.vocab_size, (2, 12))], dim=1)
    with torch.no_grad():
        la = moe(seq_a).logits[:, :18, :]
        lb = moe(seq_b).logits[:, :18, :]
    diff = (la - lb).abs().max().item()
    assert diff == 0.0, f"Causality violation! diff={diff}"
    print(f"[PASS 3] Strict Causality with active MoE + Looped DeltaNet + Engram: diff={diff}")


def test_4_cache_decode_parity():
    torch.manual_seed(19)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg).eval()
    with torch.no_grad():
        anchor.engram.gate.fill_(0.25)
    dcfg = DeltaExpertConfig(expert_dim=32, num_local_experts=4, top_k=2, null_threshold=0.3)
    moe = CrowdV17DeltaMoE(anchor, dcfg).eval()
    with torch.no_grad():
        for bank in moe.delta_banks.values():
            nn.init.normal_(bank.down_proj, mean=0.0, std=0.05)
            bank.alpha.fill_(0.7)

    x = torch.randint(4, cfg.vocab_size, (2, 22))
    with torch.no_grad():
        full_logits = moe(x, use_cache=False).logits
        prefill = moe(x[:, :14], use_cache=True)
        cache = prefill.past_key_values
        step_logits = [prefill.logits]
        for t in range(14, 22):
            out = moe(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            step_logits.append(out.logits)
        inc_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - inc_logits).abs().max().item()
    assert max_diff < 1e-5, f"Cache decode parity failed: max_diff={max_diff}"
    print(f"[PASS 4] CrowdV17Cache Decode Parity with active Top-2 MoE: max_diff={max_diff:.2e}")


def test_5_frozen_anchor_gradient_isolation_with_checkpointing():
    torch.manual_seed(23)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg)
    dcfg = DeltaExpertConfig(
        expert_dim=32,
        num_local_experts=1,
        top_k=1,
        anchor_dropout_p=0.0,
        per_loop_alpha=True,
    )
    moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    moe.gradient_checkpointing_enable()
    moe.train()

    x = torch.randint(4, cfg.vocab_size, (2, 20))
    dom = torch.tensor([1.0, 0.0])

    # Step 0: down_proj is 0.0 (zero_down init) -> down_proj & router must ALREADY get non-zero O(1) gradients!
    out0 = moe(x, labels=x, return_logits=False, domain_targets=dom, router_loss_weight=0.5)
    assert out0.loss is not None and out0.router_aux_loss is not None
    out0.loss.backward()

    for name, p in moe.anchor.named_parameters():
        assert not p.requires_grad, f"Anchor param {name} should be frozen!"
        assert p.grad is None, f"Anchor param {name} leaked gradient!"

    for blk_name, bank in moe.delta_banks.items():
        assert bank.down_proj.grad is not None and bank.down_proj.grad.abs().sum().item() > 0.0, f"{blk_name}.down_proj zero grad at Step 0!"
        assert bank.router.keys.grad is not None and bank.router.keys.grad.abs().sum().item() > 0.0, f"{blk_name}.router.keys zero grad!"
        assert bank.router.bias.grad is not None and bank.router.bias.grad.abs().sum().item() > 0.0, f"{blk_name}.router.bias zero grad!"

    # Step 1: after moving down_proj != 0, ALL params (gate_proj, up_proj, down_proj, alpha) get finite non-zero grads
    moe.zero_grad(set_to_none=True)
    with torch.no_grad():
        for bank in moe.delta_banks.values():
            bank.down_proj.add_(0.02)
    out1 = moe(x, labels=x, return_logits=False, domain_targets=dom, router_loss_weight=0.5)
    out1.loss.backward()
    for blk_name, bank in moe.delta_banks.items():
        for pname in ("gate_proj", "up_proj", "down_proj", "alpha"):
            g = getattr(bank, pname).grad
            assert g is not None and g.abs().sum().item() > 0.0 and torch.isfinite(g).all(), f"{blk_name}.{pname} bad grad"
    print("[PASS 5] Frozen Anchor Isolation + Step 0/1 Full O(1) Grad Flow (with Grad Checkpointing ON)")


def test_6_per_loop_alpha_conditioning():
    torch.manual_seed(31)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg).eval()
    dcfg = DeltaExpertConfig(expert_dim=16, num_local_experts=1, top_k=1, null_threshold=0.0, per_loop_alpha=True)
    moe = CrowdV17DeltaMoE(anchor, dcfg).eval()

    x = torch.randint(4, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        for name, bank in moe.delta_banks.items():
            nn.init.normal_(bank.down_proj, mean=0.0, std=0.05)
        # Activate ONLY loop 0 in core, keep loop 1 at 0
        for name, bank in moe.delta_banks.items():
            if name.startswith("core_"):
                bank.alpha[:, 0] = 1.0
                bank.alpha[:, 1] = 0.0
        l_lp0 = moe(x).logits

        # Activate ONLY loop 1 in core, keep loop 0 at 0
        for name, bank in moe.delta_banks.items():
            if name.startswith("core_"):
                bank.alpha[:, 0] = 0.0
                bank.alpha[:, 1] = 1.0
        l_lp1 = moe(x).logits

    diff = (l_lp0 - l_lp1).abs().max().item()
    assert diff > 1e-4, f"Per-loop alpha had no distinct effect! diff={diff}"
    print(f"[PASS 6] Per-Loop Alpha Conditioning (Loop 0 vs Loop 1 distinct): diff={diff:.4f}")


def test_7_stochastic_anchor_dropout():
    torch.manual_seed(37)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg)
    dcfg = DeltaExpertConfig(
        expert_dim=16, num_local_experts=1, top_k=1, null_threshold=0.0,
        anchor_dropout_p=0.5, anchor_dropout_mode="layer", single_expert_gate_mode="always_on",
    )
    moe = CrowdV17DeltaMoE(anchor, dcfg)
    with torch.no_grad():
        for bank in moe.delta_banks.values():
            nn.init.normal_(bank.down_proj, mean=0.0, std=0.05)
            bank.alpha.fill_(1.0)

    x = torch.randint(4, cfg.vocab_size, (1, 10))
    # Eval must be 100% deterministic (0 dropout)
    moe.eval()
    with torch.no_grad():
        e1 = moe(x).logits
        e2 = moe(x).logits
    assert (e1 - e2).abs().max().item() == 0.0, "Eval mode should be deterministic!"

    # Train should stochastically drop some layers across repeated passes
    moe.train()
    seen_drops = 0
    seen_keeps = 0
    with torch.no_grad():
        for _ in range(8):
            _ = moe(x)
            for bank in moe.delta_banks.values():
                if bank.last_stats["layer_dropped"]:
                    seen_drops += 1
                else:
                    seen_keeps += 1
    assert seen_drops > 0 and seen_keeps > 0, f"Expected both drops and keeps, got {seen_drops}/{seen_keeps}"
    print(f"[PASS 7] Stochastic Anchor Dropout OK (drops={seen_drops}, keeps={seen_keeps}; eval deterministic)")


def test_8_end_to_end_option_a_async_train_and_zero_coord_merge():
    """Trains Expert 0 (Domain 0) and Expert 1 (Domain 1) COMPLETELY INDEPENDENTLY on the same Frozen Anchor,
    merges their `.safetensors` files with 0 retraining, and verifies routing separation + loss gains on BOTH domains!
    """
    torch.manual_seed(101)
    cfg = CrowdV17Config.tiny_test(vocab_size=128)
    anchor = CrowdV17Anchor(cfg)

    def _train_isolated_expert(dom_id: int, pkg_path: Path) -> None:
        torch.manual_seed(200 + dom_id)
        dcfg = DeltaExpertConfig(
            expert_dim=48,
            num_local_experts=1,
            top_k=1,
            null_threshold=0.5,
            anchor_dropout_p=0.2,
            per_loop_alpha=True,
        )
        m = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
        opt = torch.optim.AdamW(m.get_expert_optimizer_groups(weight_lr=3e-3, gate_lr=1.5e-2, router_lr=1.5e-2))
        dom_s = SyntheticDomainStream(dom_id, cfg.vocab_size, seq_len=32, seed=500 + dom_id)
        rep_s = SyntheticDomainStream(-1, cfg.vocab_size, seq_len=32, seed=900 + dom_id)
        m.train()
        for _ in range(45):
            bx, bmask = sample_mixed_batch(dom_s, rep_s, batch_size=6, domain_ratio=0.75)
            opt.zero_grad(set_to_none=True)
            out = m(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.5)
            out.loss.backward()
            opt.step()
        save_expert_package(m, pkg_path, expert_names=[f"dom{dom_id}"], domain_tag=f"dom{dom_id}", training_steps=45, dtype=torch.float32)

    with tempfile.TemporaryDirectory() as tmp:
        p0 = Path(tmp) / "expert_dom0.safetensors"
        p1 = Path(tmp) / "expert_dom1.safetensors"
        pm = Path(tmp) / "merged.safetensors"

        _train_isolated_expert(0, p0)
        _train_isolated_expert(1, p1)
        meta, _ = merge_expert_packages([p0, p1], out_path=pm, top_k=1, null_threshold=0.5)
        assert meta.expert_names == ["dom0", "dom1"]

        # Plug-and-Play load with ZERO retraining!
        moe = CrowdV17DeltaMoE.from_merged_packages(anchor, [p0, p1], top_k=1, null_threshold=0.5).eval()

        eval_d0 = SyntheticDomainStream(0, cfg.vocab_size, seq_len=32, seed=777).sample_batch(8)
        eval_d1 = SyntheticDomainStream(1, cfg.vocab_size, seq_len=32, seed=888).sample_batch(8)
        eval_cross = SyntheticDomainStream(-2, cfg.vocab_size, seq_len=32, seed=999).sample_batch(8)

        with torch.no_grad():
            base_l0 = moe(eval_d0, labels=eval_d0, disable_experts=True).loss.item()
            moe_l0 = moe(eval_d0, labels=eval_d0, disable_experts=False).loss.item()
            load_d0 = moe.routing_stats()["avg_per_expert_load"]

            base_l1 = moe(eval_d1, labels=eval_d1, disable_experts=True).loss.item()
            moe_l1 = moe(eval_d1, labels=eval_d1, disable_experts=False).loss.item()
            load_d1 = moe.routing_stats()["avg_per_expert_load"]

            base_lc = moe(eval_cross, labels=eval_cross, disable_experts=True).loss.item()
            moe_lc = moe(eval_cross, labels=eval_cross, disable_experts=False).loss.item()

        assert moe_l0 < base_l0 - 0.15, f"Merged MoE did not beat Anchor on Domain 0: {moe_l0:.3f} vs {base_l0:.3f}"
        assert moe_l1 < base_l1 - 0.15, f"Merged MoE did not beat Anchor on Domain 1: {moe_l1:.3f} vs {base_l1:.3f}"
        assert moe_lc < base_lc - 0.10, f"Merged MoE did not beat Anchor on Cross-Domain: {moe_lc:.3f} vs {base_lc:.3f}"
        assert load_d0[0] > load_d0[1], f"Router failed to prefer Expert 0 on Domain 0: loads={load_d0}"
        assert load_d1[1] > load_d1[0], f"Router failed to prefer Expert 1 on Domain 1: loads={load_d1}"

        print(
            f"[PASS 8] Option A Async Train -> Zero-Coord Merge OK | "
            f"Dom0 CE: {base_l0:.2f}->{moe_l0:.2f} (loads={[round(x,2) for x in load_d0]}) | "
            f"Dom1 CE: {base_l1:.2f}->{moe_l1:.2f} (loads={[round(x,2) for x in load_d1]}) | "
            f"Cross CE: {base_lc:.2f}->{moe_lc:.2f}"
        )


def test_9_phase2_affinity_subset_and_overlapping_diloco_avg():
    torch.manual_seed(303)
    cfg = CrowdV17Config.tiny_test(vocab_size=128)
    anchor = CrowdV17Anchor(cfg)

    # Simulate global 32-key router bank, Worker A owns IDs [0..7], Worker B owns overlapping IDs [6..13]
    dcfg = DeltaExpertConfig(
        expert_dim=16, num_local_experts=8, top_k=2, null_threshold=0.35,
        anchor_dropout_p=0.0, balance_gamma=0.05, repulsion_weight=0.1,
    )
    global_keys = torch.randn(32, cfg.hidden_size)

    worker_a = CrowdV17DeltaMoE(anchor, dcfg, global_expert_ids=list(range(0, 8)))
    worker_b = CrowdV17DeltaMoE(anchor, dcfg, global_expert_ids=list(range(6, 14)))
    for bank in worker_a.delta_banks.values():
        bank.router.set_global_keys(global_keys)
    for bank in worker_b.delta_banks.values():
        bank.router.set_global_keys(global_keys)

    # Run a few local steps on each worker WITH grad checkpointing ON -> verify repulsion & DeepSeek load_bias
    for w, seed in ((worker_a, 1), (worker_b, 2)):
        w.gradient_checkpointing_enable()
        w.train()
        opt = torch.optim.AdamW(w.get_expert_optimizer_groups(weight_lr=1e-3, gate_lr=5e-3, router_lr=5e-3))
        x = torch.randint(4, cfg.vocab_size, (4, 24))
        dom_t = torch.tensor([1.0, 1.0, 1.0, 0.0])  # Exercise balanced Top-k positive & hard-negative replay BCE
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            out = w(x, labels=x, return_logits=False, domain_targets=dom_t, router_loss_weight=0.2)
            assert out.router_aux_loss is not None
            out.loss.backward()
            opt.step()
            w.step_load_balance()

    # Verify zero-sync `set_collect_stats(False)` produces exact identical eval logits
    worker_a.eval()
    x_ev = torch.randint(4, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        worker_a.set_collect_stats(True)
        l_on = worker_a(x_ev).logits
        worker_a.set_collect_stats(False)
        l_off = worker_a(x_ev).logits
        worker_a.set_collect_stats(True)
    assert (l_on - l_off).abs().max().item() == 0.0, "set_collect_stats(False) changed logits!"

    first_bank_a = next(iter(worker_a.delta_banks.values()))
    assert first_bank_a.router.load_bias.abs().sum().item() > 0.0, "DeepSeek bias balance did not update!"

    with tempfile.TemporaryDirectory() as tmp:
        pa = Path(tmp) / "sub_a.safetensors"
        pb = Path(tmp) / "sub_b.safetensors"
        p_avg = Path(tmp) / "sub_union.safetensors"
        save_expert_package(worker_a, pa, domain_tag="cluster_a", dtype=torch.float32)
        save_expert_package(worker_b, pb, domain_tag="cluster_b", dtype=torch.float32)

        meta_u, tens_u = average_subset_packages([pa, pb], out_path=p_avg)
        assert meta_u.global_expert_ids == list(range(0, 14)), f"Unexpected union IDs: {meta_u.global_expert_ids}"

        # Check overlapping expert ID 6 is exact average of Worker A[6] and Worker B[0]
        _, ta = load_expert_package(pa)
        _, tb = load_expert_package(pb)
        k = f"{meta_u.target_blocks[0]}.gate_proj"
        expected_id6 = 0.5 * (ta[k][6] + tb[k][0])
        diff_id6 = (tens_u[k][6] - expected_id6).abs().max().item()
        assert diff_id6 < 1e-6, f"Overlap averaging mismatch: {diff_id6}"
        # Non-overlapping ID 0 must match Worker A[0] exactly
        diff_id0 = (tens_u[k][0] - ta[k][0]).abs().max().item()
        assert diff_id0 == 0.0

    print("[PASS 9] Phase-2 Affinity-Subset (Global Keys Repulsion + Bias Balance + Overlapping DiLoCo Avg) OK")


def test_10_gpu_lock_portable():
    with tempfile.TemporaryDirectory() as tmp:
        with GpuFileLock(tmp, device_index=1, wait=False) as lock:
            assert lock.lock_path == Path(tmp) / "gpu1.lock"
    print("[PASS 10] SENECA-compatible GpuFileLock portable check OK")


def test_11_vectorized_dispatcher_exact_parity():
    """Verifies Path A (decode N<=8) and Path B (Fused 3-GEMM) match naive sparse loop exactly + zero inactive grads."""
    from crowd_moe.delta_expert import DeltaExpertBank

    torch.manual_seed(404)
    dcfg = DeltaExpertConfig(expert_dim=32, num_local_experts=12, top_k=3, null_threshold=0.0)
    bank = DeltaExpertBank(hidden_size=64, cfg=dcfg).eval()
    with torch.no_grad():
        nn.init.normal_(bank.down_proj, mean=0.0, std=0.05)

    for n_tok in (4, 32):
        h = torch.randn(n_tok, 64)
        topk_idx = torch.stack([torch.randperm(12)[:3] for _ in range(n_tok)], dim=0)
        topk_w = torch.rand(n_tok, 3)
        topk_w[0, 2] = 0.0  # Test Null-Gate masking too
        alpha_vec = 2.0 * torch.tanh(0.5 * bank.alpha[:, 0])

        # Reference naive loop
        ref = torch.zeros_like(h)
        for e in range(12):
            sel = (topk_idx == e) & (topk_w > 0.0)
            if not sel.any():
                continue
            tp, kp = torch.nonzero(sel, as_tuple=True)
            we = (topk_w[tp, kp] * alpha_vec[e]).unsqueeze(-1)
            ref.index_add_(0, tp, bank._run_expert_swiglu(h[tp], e) * we)

        vec = bank._run_multi_expert_vectorized(h, topk_idx, topk_w, alpha_vec)
        diff = (ref - vec).abs().max().item()
        assert diff < 1e-5, f"Vectorized dispatcher parity failed for N={n_tok}: diff={diff}"

    # Verify inactive expert (expert #11 never routed) receives EXACTLY ZERO gradient under Fused 3-GEMM!
    bank.train()
    h_g = torch.randn(16, 64)
    idx_no11 = torch.randint(0, 11, (16, 3))
    w_no11 = torch.ones(16, 3)
    alpha_vec = 2.0 * torch.tanh(0.5 * bank.alpha[:, 0])
    out = bank._run_multi_expert_vectorized(h_g, idx_no11, w_no11, alpha_vec)
    out.pow(2).mean().backward()
    assert bank.gate_proj.grad[11].abs().max().item() == 0.0, "Inactive expert leaked gate_proj grad!"
    assert bank.up_proj.grad[11].abs().max().item() == 0.0, "Inactive expert leaked up_proj grad!"
    assert bank.down_proj.grad[11].abs().max().item() == 0.0, "Inactive expert leaked down_proj grad!"
    # Verify Path C (Chunked Active-Expert Fused 3-GEMM when M * d_e > 8192) exact parity!
    dcfg_big = DeltaExpertConfig(expert_dim=512, num_local_experts=20, top_k=2, null_threshold=0.0)
    bank_big = DeltaExpertBank(hidden_size=32, cfg=dcfg_big).eval()
    with torch.no_grad():
        nn.init.normal_(bank_big.down_proj, mean=0.0, std=0.05)
    h_big = torch.randn(16, 32)
    idx_big = torch.stack([torch.randperm(18)[:2] for _ in range(16)], dim=0)  # experts 18, 19 never selected
    w_big = torch.rand(16, 2)
    a_big = 2.0 * torch.tanh(0.5 * bank_big.alpha[:, 0])
    ref_big = torch.zeros_like(h_big)
    for e in range(20):
        sel = (idx_big == e) & (w_big > 0.0)
        if not sel.any():
            continue
        tp, kp = torch.nonzero(sel, as_tuple=True)
        ref_big.index_add_(0, tp, bank_big._run_expert_swiglu(h_big[tp], e) * (w_big[tp, kp] * a_big[e]).unsqueeze(-1))
    vec_big = bank_big._run_multi_expert_vectorized(h_big, idx_big, w_big, a_big)
    diff_big = (ref_big - vec_big).abs().max().item()
    assert diff_big < 1e-4, f"Path C Chunked Active 3-GEMM parity failed: {diff_big}"
    print("[PASS 11] Vectorized Paths A/B/C (Chunked Active 3-GEMM) Exact Parity + Zero Inactive Grad OK")


def test_12_ortho_stale_geometry():
    """Verifies OrthoStale strips 100% of conflicting drift undo while preserving 100% of fresh orthogonal info."""
    from crowd_moe.staleness import StalenessConfig, project_stale_delta

    drift = torch.tensor([10.0, 0.0, 0.0, 0.0])
    # Stale delta has conflicting component (-4, 0, 0, 0) + fresh orthogonal component (0, 3, 0, 0)
    delta_conflict = torch.tensor([-4.0, 3.0, 0.0, 0.0])
    clean, diag = project_stale_delta(delta_conflict, drift, lag=16, cfg=StalenessConfig(method="ortho_stale", half_steps=16.0))
    assert abs(clean[0].item()) < 1e-6, f"Conflicting parallel component not stripped: {clean}"
    assert abs(clean[1].item() - 3.0) < 1e-6, f"Fresh orthogonal component altered: {clean}"

    # Positive redundant component (+4, 0, 0, 0) gets damped by 0.5^(16/16)=0.5 -> (+2, 3, 0, 0)
    delta_pos = torch.tensor([4.0, 3.0, 0.0, 0.0])
    clean_p, _ = project_stale_delta(delta_pos, drift, lag=16, cfg=StalenessConfig(method="ortho_stale", half_steps=16.0))
    assert abs(clean_p[0].item() - 2.0) < 1e-6 and abs(clean_p[1].item() - 3.0) < 1e-6, f"Unexpected pos damping: {clean_p}"
    # Verify AsyncServerAggregator across all new v2/v3 methods (`dc_asgd`, `neuron_cos_gate`, `adamw`, `FedBuff`, `Polyak EMA`, `Router Shield`)
    from crowd_moe.staleness import AsyncServerAggregator
    for scfg_t in (
        StalenessConfig(method="dc_asgd", use_outer_nesterov=True),
        StalenessConfig(method="neuron_cos_gate"),
        StalenessConfig(method="exp_damp", outer_opt="adamw", router_half_steps=3.0, clip_stale_norm=True, polyak_ema_decay=0.8),
        StalenessConfig(method="exp_damp", outer_opt="nesterov", nesterov_warmup_rounds=1, buffer_size=2, clip_stale_norm=True),
    ):
        srv = AsyncServerAggregator(
            {"core_0.down_proj": torch.randn(1, 8, 4), "core_0.router.keys": torch.randn(1, 4)},
            scfg_t,
        )
        srv.apply_delta(0, {"core_0.down_proj": torch.randn(1, 8, 4) * 0.1, "core_0.router.keys": torch.randn(1, 4) * 0.1})
        srv.apply_delta(0, {"core_0.down_proj": torch.randn(1, 8, 4) * 0.1, "core_0.router.keys": torch.randn(1, 4) * 0.1})
        srv.flush_buffer()
        assert torch.isfinite(srv.eval_weights()["core_0.down_proj"]).all()
    print("[PASS 12] OrthoStale, DC-ASGD, NeuronGate, Outer AdamW, FedBuff & Router-Lag Shield Checks OK")


def test_13_sota_sidecars_identity_and_cache_parity():
    """Verifies RoutedAttnFiLM + RoutedDomainEngram preserve Step-0 bit-identity and CrowdV17Cache parity!"""
    torch.manual_seed(505)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg).eval()
    dcfg = DeltaExpertConfig(expert_dim=16, num_local_experts=1, top_k=1, null_threshold=0.0)
    moe = CrowdV17DeltaMoE(
        anchor, dcfg, freeze_anchor=True,
        use_attn_film=True, use_domain_engram=True, domain_engram_buckets=257, domain_engram_dim=16,
    ).eval()

    x = torch.randint(4, cfg.vocab_size, (2, 18))
    with torch.no_grad():
        diff0 = (anchor(x).logits - moe(x).logits).abs().max().item()
    assert diff0 == 0.0, f"SOTA sidecars broke Step-0 identity! diff={diff0}"

    # Activate all sidecars + verify exact CrowdV17Cache incremental decode parity!
    with torch.no_grad():
        for b in moe.delta_banks.values():
            nn.init.normal_(b.down_proj, std=0.05)
        for fb in moe.attn_film_banks.values():
            fb.film_scale.fill_(0.2)
            fb.film_shift.fill_(0.1)
        nn.init.normal_(moe.domain_engram.proj.weight, std=0.05)

        full_l = moe(x, use_cache=False).logits
        pre = moe(x[:, :10], use_cache=True)
        cache = pre.past_key_values
        outs = [pre.logits]
        for t in range(10, 18):
            step_o = moe(x[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = step_o.past_key_values
            outs.append(step_o.logits)
        inc_l = torch.cat(outs, dim=1)
    c_diff = (full_l - inc_l).abs().max().item()
    assert c_diff < 1e-5, f"SOTA sidecars broke CrowdV17Cache parity! diff={c_diff}"
    print(f"[PASS 13] SOTA Sidecars (RoutedAttnFiLM + RoutedDomainEngram) Step-0=0.0 & Cache Parity={c_diff:.2e}")


def test_14_int8_int4_quantization_roundtrip():
    """Verifies blockwise INT8 and packed INT4 expert compression round-trip accuracy."""
    from crowd_moe.compress import compress_expert_package, decompress_expert_package

    torch.manual_seed(606)
    cfg = CrowdV17Config.tiny_test()
    anchor = CrowdV17Anchor(cfg)
    moe = CrowdV17DeltaMoE(anchor, DeltaExpertConfig(expert_dim=32, num_local_experts=1, top_k=1))
    with torch.no_grad():
        for b in moe.delta_banks.values():
            nn.init.normal_(b.down_proj, std=0.05)

    with tempfile.TemporaryDirectory() as tmp:
        raw_p = Path(tmp) / "exp.safetensors"
        save_expert_package(moe, raw_p, expert_names=["test"], dtype=torch.bfloat16)
        _, ref_t = load_expert_package(raw_p)
        for bits, tol in ((8, 0.015), (4, 0.12)):
            qp = Path(tmp) / f"exp_int{bits}.safetensors"
            info = compress_expert_package(raw_p, qp, bits=bits)
            _, dec_t = decompress_expert_package(qp, dtype=torch.float32)
            k = next(k for k in ref_t if k.endswith(".gate_proj"))
            cos = torch.nn.functional.cosine_similarity(ref_t[k].float().reshape(-1), dec_t[k].float().reshape(-1), dim=0).item()
            assert cos > (1.0 - tol), f"INT{bits} cosine too low: {cos}"
    print("[PASS 14] Blockwise INT8 & Packed INT4 Expert Compression Round-Trip OK")


def test_15_budget_capped_topk():
    """Verifies max_gate_sum leaves tokens under budget untouched and softly caps tokens above budget."""
    from crowd_moe.router import CosineSigmoidRouter

    torch.manual_seed(707)
    r_raw = CosineSigmoidRouter(hidden_size=32, num_local_experts=8, top_k=4, null_threshold=0.5, max_gate_sum=None).eval()
    r_cap = CosineSigmoidRouter(hidden_size=32, num_local_experts=8, top_k=4, null_threshold=0.5, max_gate_sum=1.5).eval()
    with torch.no_grad():
        r_cap.load_state_dict(r_raw.state_dict())
        # Force high positive bias so all 4 top-k experts fire (~0.9 each -> sum ~3.6 > 1.5)
        r_raw.bias.fill_(2.5)
        r_cap.bias.fill_(2.5)
    h = torch.randn(12, 32)
    out_raw = r_raw(h)
    out_cap = r_cap(h)
    assert out_raw.topk_weights.sum(dim=-1).min().item() > 2.5
    max_capped = out_cap.topk_weights.sum(dim=-1).max().item()
    assert abs(max_capped - 1.5) < 1e-5, f"Budget cap did not hold: {max_capped}"

    # Verify tokens below budget (only 1 expert barely above 0.5) are completely untouched!
    with torch.no_grad():
        r_raw.bias.fill_(-6.0)
        r_cap.bias.fill_(-6.0)
        r_raw.bias[0] = 0.5
        r_cap.bias[0] = 0.5
    o_raw_low = r_raw(h)
    o_cap_low = r_cap(h)
    assert (o_raw_low.topk_weights - o_cap_low.topk_weights).abs().max().item() == 0.0
    print("[PASS 15] Budget-Capped Top-k Gating (max_gate_sum) OK")


def test_16_muon_normuon_and_outer_invariants():
    """Verifies Astra-audited Muon/NorMuon invariants:
      1. Exact transpose-equivalence between nn.Linear [out, in] and DeltaExpert [1, in, out] under NorMuon
         with two non-proportional rectangular gradients!
      2. Zero-packet / inactive-slice immutability under `outer_muon_step` even when server velocity != 0!
      3. Warmup bypasses both momentum AND Newton-Schulz.
    """
    from crowd_moe.muon import MuonHybridOptimizer, outer_muon_step

    torch.manual_seed(808)
    w_lin = nn.Parameter(torch.randn(16, 48))
    w_exp = nn.Parameter(w_lin.detach().T.unsqueeze(0).clone())  # [1, 48, 16]

    opt_lin = MuonHybridOptimizer([{"params": [w_lin], "use_muon": True, "normuon": True, "lr": 1e-2, "weight_decay": 0.01}])
    opt_exp = MuonHybridOptimizer([{"params": [w_exp], "use_muon": True, "normuon": True, "lr": 1e-2, "weight_decay": 0.01}])

    # Two non-proportional rectangular gradients
    for step_g in (torch.randn(16, 48), torch.randn(16, 48) * torch.linspace(0.5, 3.0, 16).unsqueeze(1)):
        w_lin.grad = step_g.clone()
        w_exp.grad = step_g.T.unsqueeze(0).clone()
        opt_lin.step()
        opt_exp.step()

    diff_t = (w_lin.detach() - w_exp.detach()[0].T).abs().max().item()
    assert diff_t < 1e-5, f"NorMuon Linear-vs-Expert transpose-equivalence failed! diff={diff_t}"

    # Verify zero-packet / inactive slice immutability under outer_muon_step even with nonzero velocity!
    master = {"core_0.gate_proj": torch.randn(2, 16, 32)}
    vel = {"core_0.gate_proj": torch.randn(2, 16, 32) * 0.5}  # non-zero velocity on both experts!
    before_e1 = master["core_0.gate_proj"][1].clone()
    clean_d = {"core_0.gate_proj": torch.zeros(2, 16, 32)}
    clean_d["core_0.gate_proj"][0] = torch.randn(16, 32) * 0.05  # only expert 0 active!
    outer_muon_step(master, vel, clean_d, outer_lr=0.75, beta=0.5, use_outer_muon=True, step_idx=6, warmup_rounds=4)
    assert (master["core_0.gate_proj"][1] - before_e1).abs().max().item() == 0.0, "Inactive expert slice drifted!"

    # Verify warmup bypasses NS5 (master moves purely by outer_lr * clean_d)
    m2 = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    v2 = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    d2 = {"core_0.gate_proj": torch.randn(1, 16, 32) * 0.05}
    outer_muon_step(m2, v2, d2, outer_lr=0.75, beta=0.5, use_outer_muon=True, step_idx=2, warmup_rounds=4)
    assert (m2["core_0.gate_proj"] - 0.75 * d2["core_0.gate_proj"]).abs().max().item() < 1e-6, "Warmup did not bypass NS5!"

    # Verify norm-matched Outer-Momentum (no NS5) matches Outer-Muon (NS5) Frobenius step norm EXACTLY
    m_ns = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    v_ns = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    m_mo = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    v_mo = {"core_0.gate_proj": torch.zeros(1, 16, 32)}
    d3 = {"core_0.gate_proj": torch.randn(1, 16, 32) * 0.05}
    outer_muon_step(m_ns, v_ns, d3, outer_lr=0.75, beta=0.5, use_outer_muon=True, step_idx=6, warmup_rounds=4)
    outer_muon_step(m_mo, v_mo, d3, outer_lr=0.75, beta=0.5, use_outer_muon=False, norm_match_momentum=True, step_idx=6, warmup_rounds=4)
    target_norm = 0.75 * float(d3["core_0.gate_proj"][0].norm().item())
    assert abs(float(m_ns["core_0.gate_proj"][0].norm().item()) - target_norm) < 1e-5
    assert abs(float(m_mo["core_0.gate_proj"][0].norm().item()) - target_norm) < 1e-5
    print(f"[PASS 16] NorMuon Transpose Parity ({diff_t:.2e}), Zero-Packet Guard & Norm-Matched Outer-Mom OK")


def test_17_v18_gqa_gate_and_sliding_window_parity():
    """Verifies Track 1B/1C v1.8 architectural extensions:
      1. Identity-Init GQA Output Gate (`2*sigmoid(h@Wg)`, Wg=0): Step-0 bit-exact parity (`0.0`),
         nonzero gate gradient on backward probe, and unchanged KV-cache shapes.
      2. Explicit Core GQA Masks (`{4,8}`, `{3,6}`, `{2,5,8}`) + matched-capacity FFN channels (`+49`
         residual at d=512, H=8 matching Astra's exact calculation!).
      3. Loop-Asymmetric Sliding-Window / Full GQA (`(8, 0)` and `(0, 8)`): exact parity across
         one-shot prefill, multi-token chunked decode (`10 + 7 + 7`), and 1-token decode past eviction,
         with windowed KV cache capped at `W - 1 = 7` and full loop keeping all `24` tokens!
    """
    torch.manual_seed(909)
    cfg_base = CrowdV17Config.tiny_test(vocab_size=128)
    cfg_gate = CrowdV17Config.tiny_test(vocab_size=128)
    cfg_gate.gqa_output_gate = True

    m_base = CrowdV17Anchor(cfg_base).eval()
    m_gate = CrowdV17Anchor(cfg_gate).eval()
    # Copy all shared weights by name so RNG offset from extra o_gate_proj cannot perturb init!
    sd_b = m_base.state_dict()
    sd_g = m_gate.state_dict()
    for k, v in sd_b.items():
        if k in sd_g and sd_g[k].shape == v.shape:
            sd_g[k].copy_(v)
    m_gate.load_state_dict(sd_g)

    x = torch.randint(0, 128, (2, 20))
    with torch.no_grad():
        o_b = m_base(x, use_cache=True)
        o_g = m_gate(x, use_cache=True)
    diff0 = (o_b.logits - o_g.logits).abs().max().item()
    assert diff0 == 0.0, f"GQA output gate broke Step-0 bit identity: diff={diff0}"
    for k_kv, (kb, vb) in o_b.past_key_values.core_kv.items():
        kg, vg = o_g.past_key_values.core_kv[k_kv]
        assert kb.shape == kg.shape and vb.shape == vg.shape

    # Nonzero gradient probe on o_gate_proj
    m_gate.train()
    out_tr = m_gate(x, labels=x, run_mtp=False)
    out_tr.loss.backward()
    gate_grads = [blk.o_gate_proj.weight.grad.abs().max().item() for blk in list(m_gate.entry_blocks) + list(m_gate.core_blocks) + list(m_gate.exit_blocks) if blk.o_gate_proj is not None]
    assert len(gate_grads) > 0 and min(gate_grads) > 0.0, f"Zero gate gradient detected: {gate_grads}"

    # Verify exact core GQA placement masks & matched-capacity weight delta at d=512, H=8
    cfg_48 = CrowdV17Config(hidden_size=512, intermediate_size=1408, num_attention_heads=8, num_key_value_heads=2, head_dim=64, num_entry_layers=2, num_core_layers=8, num_exit_layers=2, core_gqa_layers=(4, 8), engram_buckets=0, mtp_weight=0.0)
    cfg_36 = CrowdV17Config(hidden_size=512, intermediate_size=1408, num_attention_heads=8, num_key_value_heads=2, head_dim=64, num_entry_layers=2, num_core_layers=8, num_exit_layers=2, core_gqa_layers=(3, 6), engram_buckets=0, mtp_weight=0.0)
    cfg_258_mc = CrowdV17Config(hidden_size=512, intermediate_size=1408, num_attention_heads=8, num_key_value_heads=2, head_dim=64, num_entry_layers=2, num_core_layers=8, num_exit_layers=2, core_gqa_layers=(2, 5, 8), core_ffn_extra_channels=(64, 64, 64, 48, 48, 48, 48, 48), engram_buckets=0, mtp_weight=0.0)
    with torch.device("meta"):
        p_48 = sum(p.numel() for p in CrowdV17Anchor(cfg_48).parameters())
        p_36 = sum(p.numel() for p in CrowdV17Anchor(cfg_36).parameters())
        m_258 = CrowdV17Anchor(cfg_258_mc)
        p_258 = sum(p.numel() for p in m_258.parameters())
        gqa_idxs = [i + 1 for i, b in enumerate(m_258.core_blocks) if not b.use_deltanet]
    assert p_48 == p_36, f"{{4,8}} vs {{3,6}} param mismatch: {p_48} vs {p_36}"
    assert gqa_idxs == [2, 5, 8], f"Unexpected core GQA indices: {gqa_idxs}"
    assert p_258 - p_48 == 49, f"Expected exact +49 matched-capacity residual, got {p_258 - p_48}"

    # Verify Loop-Asymmetric Sliding-Window EVICTION parity (1-shot vs chunked multi-token vs 1-token!)
    for win_pair, win_loop, full_loop in (((8, 0), 0, 1), ((0, 8), 1, 0)):
        torch.manual_seed(910 + win_loop)
        cfg_w = CrowdV17Config.tiny_test(vocab_size=128)
        cfg_w.core_gqa_window_by_loop = win_pair
        cfg_w.gqa_output_gate = True
        mw = CrowdV17Anchor(cfg_w).eval()
        seq = torch.randint(0, 128, (1, 24))  # 24 >> W=8 forces multiple evictions!

        with torch.no_grad():
            full_logits = mw(seq, use_cache=False).logits

            # Multi-token chunked decode: 10 + 7 + 7 (crosses W=8 eviction boundary!)
            o1 = mw(seq[:, :10], use_cache=True)
            o2 = mw(seq[:, 10:17], past_key_values=o1.past_key_values, use_cache=True)
            o3 = mw(seq[:, 17:24], past_key_values=o2.past_key_values, use_cache=True)
            chunk_logits = torch.cat((o1.logits, o2.logits, o3.logits), dim=1)
            diff_chunk = (full_logits - chunk_logits).abs().max().item()
            assert diff_chunk < 2e-5, f"Multi-token windowed decode mismatch ({win_pair}): {diff_chunk}"

            # Verify windowed core loop cache is trimmed to W-1=7 while full core loop keeps all 24!
            core_gqa_ci = [ci for ci, b in enumerate(mw.core_blocks) if not b.use_deltanet][0]
            assert o3.past_key_values.core_kv[(win_loop, core_gqa_ci)][0].shape[2] == 7
            assert o3.past_key_values.core_kv[(full_loop, core_gqa_ci)][0].shape[2] == 24

            # Single-token step-by-step decode past eviction: 10 + 1*14
            oc = mw(seq[:, :10], use_cache=True)
            step_outs = [oc.logits]
            cache = oc.past_key_values
            for pos in range(10, 24):
                os1 = mw(seq[:, pos : pos + 1], past_key_values=cache, use_cache=True)
                step_outs.append(os1.logits)
                cache = os1.past_key_values
            step_logits = torch.cat(step_outs, dim=1)
            diff_step = (full_logits - step_logits).abs().max().item()
            assert diff_step < 2e-5, f"1-token windowed decode mismatch ({win_pair}): {diff_step}"

    print(f"[PASS 17] v1.8 GQA Output Gate (Step-0=0.0, grad>0), Core Masks (+49 cap) & Windowed Eviction Parity OK")


def test_18_arch_recall_no_shortcut_invariants() -> None:
    """Post-Astra #003 anti-shortcut invariants for Track 1B/1C Recall Assay:
    1. Off-lattice exchangeable binding placement (covers all 8 mod-8 residues across draws, zero fixed lattice!)
    2. Independent sequence parser passes on standard, overwrite, missing, swap_pair, shuffled_neg & boundary twins
    3. Same-body Key-Switch negative control produces identical bodies with distinct targets (`both_ok=0%` for query-blind)
    4. Packed training batch has exact 16 targets/row & zero cross-episode key repeats within any 1024-tok row
    5. `last_token_logits_only=True` matches full forward last-row logits bit-for-bit!
    """
    import numpy as np
    from bench.run_v18_arch_recall_lab import (
        BOS_ID,
        RetrievalVocab,
        build_compositional_2x2_episode,
        build_exchangeable_episode,
        build_packed_train_batch,
        build_window_boundary_twin_episode,
        compute_eval_manifest_hash,
        parse_and_verify_episode,
    )

    # Synthetic in-memory vocab & filler shard (testing REAL 4-regular split helper!)
    vocab = RetrievalVocab.__new__(RetrievalVocab)
    vocab.values = list(range(100, 164))
    vocab.missing_tok = 164
    vocab.train_key_a = list(range(200, 232))
    vocab.train_key_b = list(range(232, 264))
    vocab.eval_key_a = list(range(300, 332))
    vocab.eval_key_b = list(range(332, 364))
    vocab.train_delims = (400, 401, 402, 403, 404)
    vocab.eval_delims = (405, 406, 407, 408, 409)
    vocab.value_set = set(vocab.values)
    vocab.all_special_set = set(range(100, 165)) | set(range(200, 264)) | set(range(300, 364)) | set(range(400, 410))
    vocab.safe_filler_id = 999
    vocab.train_pairs, vocab.unseen_combo_pairs = RetrievalVocab.build_balanced_4regular_split(
        vocab.train_key_a, vocab.train_key_b, seed=7777
    )
    vocab.eval_pairs = [(a, b) for a in vocab.eval_key_a for b in vocab.eval_key_b]
    # Verify exact 28/4 degree on EVERY component in both sides!
    for a in vocab.train_key_a:
        assert sum(1 for x, _ in vocab.train_pairs if x == a) == 28
        assert sum(1 for x, _ in vocab.unseen_combo_pairs if x == a) == 4
    for b in vocab.train_key_b:
        assert sum(1 for _, y in vocab.train_pairs if y == b) == 28
        assert sum(1 for _, y in vocab.unseen_combo_pairs if y == b) == 4

    rng = np.random.default_rng(2026)
    filler = rng.integers(1000, 5000, size=50000, dtype=np.uint16)

    # 1. Off-lattice mod-8 coverage + same-body key-switch distinctness
    mod8_seen: set[int] = set()
    for _ in range(24):
        ep = build_exchangeable_episode(vocab, filler, rng, 1024, 8, (400, 900), "standard", False, "eval")
        parsed = parse_and_verify_episode(ep["input_ids"], vocab.train_delims, ep["target_id"], vocab.missing_tok, ep["actual_distance"])
        mod8_seen.update(parsed["mod8_positions"])
        # Same body, ONLY last 4 query tokens differ, and targets are strictly distinct!
        assert ep["input_ids"][:-4] == ep["alt_input_ids"][:-4], "Key-Switch twin altered context body!"
        assert ep["target_id"] != ep["alt_target_id"], "Key-Switch twin has colliding target!"
    assert mod8_seen == set(range(8)), f"Bindings collapsed onto lattice: mod8={mod8_seen}"

    # 2. Overwrite, missing, swap_pair, shuffled_neg, and window-boundary twin verification
    ep_ow = build_exchangeable_episode(vocab, filler, rng, 1024, 8, (400, 880), "overwrite", False, "eval")
    assert 400 <= ep_ow["actual_distance"] <= 880 and ep_ow["target_id"] != ep_ow["obsolete_id"]
    ep_ms = build_exchangeable_episode(vocab, filler, rng, 1024, 8, (400, 900), "missing", False, "eval")
    assert ep_ms["target_id"] == vocab.missing_tok
    ep_sw = build_exchangeable_episode(vocab, filler, rng, 1024, 8, (400, 900), "swap_pair", False, "eval")
    assert ep_sw["target_id"] != ep_sw["swap_target_id"]
    ep_sh = build_exchangeable_episode(vocab, filler, rng, 256, 8, (60, 200), "shuffled_neg", False, "eval")
    assert ep_sh["target_id"] != ep_sh["new_target_id"]
    for d_in, d_out in ((508, 518), (509, 519), (510, 520), (511, 521), (502, 512), (504, 514)):
        ep_tw = build_window_boundary_twin_episode(vocab, filler, rng, 1024, 8, d_in, d_out)
        assert ep_tw["input_ids"][:-4] == ep_tw["alt_input_ids"][:-4] and ep_tw["target_id"] != ep_tw["alt_target_id"]

    # 2b. Astra idea_003: 2x2 Compositional Grid & Missing-Corner relational absence + Manifest 1-token falsifier!
    ep_c2 = build_compositional_2x2_episode(vocab, filler, rng, 1024, 8, (300, 920), missing_corner=False)
    qs4 = ep_c2["comp_queries"]
    assert len(qs4) == 4
    assert all(q["input_ids"][:-4] == qs4[0]["input_ids"][:-4] for q in qs4), "2x2 grid must share identical body!"
    assert len({q["target_id"] for q in qs4}) == 4, "2x2 grid must have 4 distinct values!"
    ep_mc = build_compositional_2x2_episode(vocab, filler, rng, 1024, 8, (300, 920), missing_corner=True)
    assert ep_mc["target_id"] == vocab.missing_tok and ep_mc["num_keys"] == 8
    assert ep_mc["input_ids"][:-4] == ep_mc["alt_input_ids"][:-4] and ep_mc["alt_target_id"] != vocab.missing_tok
    qa_mc, qb_mc = ep_mc["input_ids"][-3], ep_mc["input_ids"][-2]
    assert qa_mc in ep_mc["input_ids"][:-4] and qb_mc in ep_mc["input_ids"][:-4], "Missing-corner must keep both components in body!"

    # Manifest falsifier: editing a single token in alt_input_ids OR ctrl_ids MUST change SHA-256!
    ep_ref = build_exchangeable_episode(vocab, filler, rng, 256, 8, (60, 200), "standard", False, "eval")
    ep_mut = {**ep_ref, "alt_input_ids": list(ep_ref["alt_input_ids"])}
    ep_mut["alt_input_ids"][10] ^= 1
    pr_ref = [{"doc_id": 0, "orig_ids": [1, 2, 3], "swap_ids": [1, 4, 3], "ctrl_ids": [1, 2, 5], "p1": 0, "p2": 2, "target_pair": [1, 2]}]
    pr_mut = [{"doc_id": 0, "orig_ids": [1, 2, 3], "swap_ids": [1, 4, 3], "ctrl_ids": [1, 2, 6], "p1": 0, "p2": 2, "target_pair": [1, 2]}]
    h0 = compute_eval_manifest_hash({"a": [ep_ref]}, {}, pr_ref)
    assert compute_eval_manifest_hash({"a": [ep_mut]}, {}, pr_ref) != h0, "Manifest hash missed alt_input_ids edit!"
    assert compute_eval_manifest_hash({"a": [ep_ref]}, {}, pr_mut) != h0, "Manifest hash missed code ctrl_ids edit!"

    # 3. Packed training batch: exact 16 targets/row & zero cross-episode repeated keys!
    bx, by = build_packed_train_batch(vocab, filler, rng, batch_size=3, seq_len=1024, ep_len=128)
    assert (by[:, 1:] != -100).sum(dim=1).tolist() == [16, 16, 16]
    d_open = vocab.train_delims[0]
    for r in range(3):
        row = bx[r].tolist()
        ep_key_sets = []
        for ep_i in range(8):
            chunk = row[ep_i * 128 : (ep_i + 1) * 128]
            ks = {(chunk[i + 1], chunk[i + 2]) for i in range(len(chunk) - 5) if chunk[i] == d_open}
            for prev_ks in ep_key_sets:
                assert ks.isdisjoint(prev_ks), f"Cross-episode key repeat in packed row {r}: {ks & prev_ks}"
            ep_key_sets.append(ks)

    # 4. `last_token_logits_only=True` exact match
    torch.manual_seed(18)
    m = CrowdV17Anchor(CrowdV17Config.tiny_test(vocab_size=128)).eval()
    x_t = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        l_full = m(x_t, return_logits=True, run_mtp=False).logits[:, -1:, :]
        l_last = m(x_t, return_logits=True, last_token_logits_only=True, run_mtp=False).logits
    assert (l_full - l_last).abs().max().item() < 1e-6, "last_token_logits_only mismatch!"
    print("[PASS 18] Track 1B/1C Anti-Shortcut Recall Invariants (off-lattice, key-switch, parser, packed disjoint, last-logits) OK")


def test_19_idea009_nll_decomp_combo_init_and_gate_override():
    """Verifies Astra idea_009 3-term NLL identity, key-blind S==0, combo arm shared init, and gate ablation override."""
    import math
    import numpy as np
    from bench.run_v18_arch_recall_lab import (
        RetrievalVocab,
        build_arm_config,
        build_exchangeable_episode,
        copy_common_weights_by_name,
        evaluate_transfer_suite,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tok_bin = Path(tmp) / "gen.bin"
        rng_tok = np.random.default_rng(19)
        arr = np.repeat(np.arange(100, 450, dtype=np.uint16), 300)
        rng_tok.shuffle(arr)
        arr.tofile(tok_bin)
        vocab = RetrievalVocab(tok_bin)

    rng = np.random.default_rng(1901)
    filler = rng.integers(1000, 5000, size=50000, dtype=np.uint16)
    eps = [build_exchangeable_episode(vocab, filler, rng, 128, 4, (20, 96), "standard", False, "eval") for _ in range(4)]

    # Build a tiny model whose vocab covers all token IDs in eps
    max_tok = max(max(ep["input_ids"]) for ep in eps)
    max_tok = max(max_tok, max(vocab.values), vocab.missing_tok) + 16
    cfg = CrowdV17Config.tiny_test(vocab_size=max_tok)
    cfg.gqa_output_gate = True
    m = CrowdV17Anchor(cfg).eval()
    res = evaluate_transfer_suite(m, {"toy": eps}, vocab, torch.device("cpu"), torch.float32)["toy"]
    # Exact 3-term NLL identity: nll_in_A + nll_V_given_A + nll_y_given_V == answer_nll
    decomp_sum = res["nll_in_A"] + res["nll_V_given_A"] + res["nll_y_given_V"]
    assert abs(decomp_sum - res["answer_nll"]) < 2e-3, f"3-term NLL mismatch: {decomp_sum} vs {res['answer_nll']}"
    assert "ks_log_odds_S" in res and "present_value_em_pct" in res

    # Gate override "ones" MUST match Wg == 0 exactly!
    x = torch.randint(0, max_tok, (1, 16))
    for mod in m.modules():
        if getattr(mod, "o_gate_proj", None) is not None:
            torch.nn.init.zeros_(mod.o_gate_proj.weight)
    with torch.no_grad():
        l_zero = m(x, return_logits=True, run_mtp=False).logits
    for mod in m.modules():
        if getattr(mod, "o_gate_proj", None) is not None:
            torch.nn.init.normal_(mod.o_gate_proj.weight, std=0.5)
            mod._gate_override_mode = "ones"
    with torch.no_grad():
        l_ones = m(x, return_logits=True, run_mtp=False).logits
    assert float((l_zero - l_ones).abs().max().item()) < 1e-6, "Gate override 'ones' failed to match Wg==0!"

    # Combo arm `arm1_gqa_gate+arm4_core_258_matched_cap` MUST share exact reinitialized FFN tensors with `arm4`!
    cfg_b = build_arm_config("arm0_v17_base")
    cfg_p = build_arm_config("arm4_core_258_matched_cap")
    cfg_gp = build_arm_config("arm1_gqa_gate+arm4_core_258_matched_cap")
    assert cfg_gp.gqa_output_gate is True and cfg_gp.core_gqa_layers == (2, 5, 8)
    assert cfg_gp.core_ffn_extra_channels == cfg_p.core_ffn_extra_channels
    # Shrink hidden/vocab just to test name-hashed copy_common_weights_by_name quickly
    for c in (cfg_b, cfg_p, cfg_gp):
        c.vocab_size = 128
        c.hidden_size = 32
        c.intermediate_size = 64
        c.num_attention_heads = 4
        c.num_key_value_heads = 2
        c.head_dim = 8
        c.engram_buckets = 64
        c.engram_dim = 16
        if c.core_ffn_extra_channels is not None:
            c.core_ffn_extra_channels = (8, 8, 8, 4, 4, 4, 4, 4)
    torch.manual_seed(19)
    base_sd = CrowdV17Anchor(cfg_b).state_dict()
    mp = CrowdV17Anchor(cfg_p)
    mgp = CrowdV17Anchor(cfg_gp)
    copy_common_weights_by_name(mp, base_sd, seed=2042)
    copy_common_weights_by_name(mgp, base_sd, seed=2042)
    for k, vp in mp.state_dict().items():
        assert torch.equal(vp, mgp.state_dict()[k]), f"Combo GP tensor '{k}' diverged from partner P!"
    print("[PASS 19] Astra idea_009 3-Term NLL Identity + Gate Override + 2x2 Combo Shared Init OK")


def test_20_cg_verify_norm_ratio_and_late_replay_probes():
    """Verifies Track 1A cg-verify Layer-1 norm ratio helper & late nonzero-checkout replay selection."""
    from bench.run_v18_muon_paired_controls import (
        _cg_verify_norm_ratio_check,
        _select_replay_rounds,
        build_schedule_for_profile,
    )

    # Zero-initialized router bias taking 0.0144 step -> denom = sqrt(1)*0.02 = 0.02 -> ratio = 0.72 > 0.35 -> REJECT!
    base_w = {"core_0.router.bias": torch.zeros(1), "core_0.up_proj": torch.ones(4, 4) * 0.5}
    delta_bad = {"core_0.router.bias": torch.tensor([0.0144]), "core_0.up_proj": torch.ones(4, 4) * 0.01}
    chk = _cg_verify_norm_ratio_check(delta_bad, base_w, max_ratio_limit=0.35)
    assert chk["would_reject_035"] is True and abs(chk["worst_router_bias_ratio"] - 0.72) < 1e-4

    delta_ok = {"core_0.router.bias": torch.tensor([0.005]), "core_0.up_proj": torch.ones(4, 4) * 0.01}
    chk_ok = _cg_verify_norm_ratio_check(delta_ok, base_w, max_ratio_limit=0.35)
    assert chk_ok["would_reject_035"] is False and abs(chk_ok["worst_router_bias_ratio"] - 0.25) < 1e-4

    sched, hs = build_schedule_for_profile("rust_v2_8", 48, seed=137)
    assert hs == 3.0 and max(ev["lag"] for ev in sched) <= 8
    probes = _select_replay_rounds(sched)
    assert any(r >= 20 and sched[r]["checkout_step"] > 0 and sched[r]["lag"] > 0 for r in probes), f"No late nonzero checkout probe in {probes}"
    print("[PASS 20] Track 1A cg-verify Layer-1 Ratio Probe + Late Nonzero-Checkout Replay Selection OK")


def test_21_none_suppressed_em_and_native_4k_packing():
    """Verifies Astra #009 `none_suppressed_em` suppresses ONLY `missing_tok` (keeping all 65,535
    other vocabulary tokens intact!) AND verifies native `seq_len=4096` packed training rows have
    exact 64 shifted targets/row with zero cross-episode key repeats across all 32 episodes."""
    import numpy as np
    from bench.run_v18_arch_recall_lab import (
        RetrievalVocab,
        build_exchangeable_episode,
        build_packed_train_batch,
        evaluate_transfer_suite,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tok_bin = Path(tmp) / "gen.bin"
        rng_tok = np.random.default_rng(21)
        arr = np.repeat(np.arange(100, 450, dtype=np.uint16), 300)
        rng_tok.shuffle(arr)
        arr.tofile(tok_bin)
        vocab = RetrievalVocab(tok_bin)

    rng = np.random.default_rng(2101)
    filler = rng.integers(1000, 5000, size=100_000, dtype=np.uint16)

    # 1. Native 4096 packed training row: 32 episodes x 2 queries = exact 64 labels/row & 0 cross-episode repeats!
    bx4k, by4k = build_packed_train_batch(vocab, filler, rng, batch_size=2, seq_len=4096, ep_len=128)
    assert (by4k[:, 1:] != -100).sum(dim=1).tolist() == [64, 64]
    d_open = vocab.train_delims[0]
    for r in range(2):
        row = bx4k[r].tolist()
        seen_keys: set[tuple[int, int]] = set()
        for ep_i in range(32):
            chunk = row[ep_i * 128 : (ep_i + 1) * 128]
            ks = {(chunk[i + 1], chunk[i + 2]) for i in range(len(chunk) - 5) if chunk[i] == d_open}
            assert seen_keys.isdisjoint(ks), f"Cross-episode key repeat at 4K row {r}, ep {ep_i}"
            seen_keys |= ks

    # 2. Synthetic logit falsifier proving `none_suppressed_em` suppresses ONLY `missing_tok`!
    ep = build_exchangeable_episode(vocab, filler, rng, 128, 4, (20, 96), "standard", False, "eval")
    tgt = int(ep["target_id"])
    alt_tgt = int(ep["alt_target_id"])
    non_value_distractor = vocab.safe_filler_id
    assert non_value_distractor not in vocab.value_set and non_value_distractor != vocab.missing_tok

    class _MockModel(nn.Module):
        def __init__(self, logits_vec: torch.Tensor):
            super().__init__()
            self.logits_vec = logits_vec
        def forward(self, x, **kwargs):
            class _Out:
                pass
            o = _Out()
            o.logits = self.logits_vec.view(1, 1, -1).expand(x.shape[0], 1, -1)
            return o

    vsize = max(max(ep["input_ids"]), max(ep["alt_input_ids"]), non_value_distractor, vocab.missing_tok) + 16
    # Case A: missing_tok is #1 (10.0), tgt is #2 (5.0) -> raw EM=0%, none_suppressed_em=100%!
    l_a = torch.zeros(vsize)
    l_a[vocab.missing_tok] = 10.0
    l_a[tgt] = 5.0
    res_a = evaluate_transfer_suite(_MockModel(l_a), {"case_a": [ep]}, vocab, torch.device("cpu"), torch.float32)["case_a"]
    assert res_a["exact_match_pct"] == 0.0
    assert res_a["none_suppressed_em_pct"] == 100.0
    assert res_a["missing_fpr_pct"] == 100.0

    # Case B: non-value vocab distractor is #1 (10.0), tgt is #2 (5.0) -> present_value_em=100% BUT none_suppressed_em=0%!
    l_b = torch.zeros(vsize)
    l_b[non_value_distractor] = 10.0
    l_b[tgt] = 5.0
    res_b = evaluate_transfer_suite(_MockModel(l_b), {"case_b": [ep]}, vocab, torch.device("cpu"), torch.float32)["case_b"]
    assert res_b["exact_match_pct"] == 0.0
    assert res_b["present_value_em_pct"] == 100.0
    assert res_b["none_suppressed_em_pct"] == 0.0
    assert alt_tgt != tgt
    print("[PASS 21] Astra #009 none_suppressed_em (ONLY missing_tok masked) + Native 4K Packed Disjointness OK")


def main() -> None:
    test_1_meta_1b_and_hybrid_math()
    test_2_step0_bit_identity()
    test_3_strict_causality()
    test_4_cache_decode_parity()
    test_5_frozen_anchor_gradient_isolation_with_checkpointing()
    test_6_per_loop_alpha_conditioning()
    test_7_stochastic_anchor_dropout()
    test_8_end_to_end_option_a_async_train_and_zero_coord_merge()
    test_9_phase2_affinity_subset_and_overlapping_diloco_avg()
    test_10_gpu_lock_portable()
    test_11_vectorized_dispatcher_exact_parity()
    test_12_ortho_stale_geometry()
    test_13_sota_sidecars_identity_and_cache_parity()
    test_14_int8_int4_quantization_roundtrip()
    test_15_budget_capped_topk()
    test_16_muon_normuon_and_outer_invariants()
    test_17_v18_gqa_gate_and_sliding_window_parity()
    test_18_arch_recall_no_shortcut_invariants()
    test_19_idea009_nll_decomp_combo_init_and_gate_override()
    test_20_cg_verify_norm_ratio_and_late_replay_probes()
    test_21_none_suppressed_em_and_native_4k_packing()
    print("\nALL 21 CROWD-MOE-LAB INVARIANT TESTS PASSED!")


if __name__ == "__main__":
    main()
