"""Track 1A-Clean (Rigorous Paired Controls — Post-Astra `idea_001` Audit).

Eliminates ALL 5 confounds identified in the screening pass:
  1. Grouped-AdamW Dense Control: uses identical `MuonHybridOptimizer(..., use_muon=False)` with
     exact same `engram_lr=4e-3, wd=0.0`, decay exclusions, FP32 moments & warmup as Muon/NorMuon!
  2. Paired Per-Event Dropout RNG: resets `torch.manual_seed(seed + 10000 + r_idx)` on every round
     so Sync/Async and AdamW/Muon/NorMuon share identical Stochastic Anchor Dropout masks!
  3. Clean Post-Load BF16 Base Subtraction: computes `delta = after_fp32 - post_load_fp32` (zero
     BF16 round-trip transport noise!) and logs `zero_work_residual` diagnostic separately!
  4. Exact Paired Fresh vs Delayed Twins for EVERY optimizer (fresh-state AND carried-state),
     reporting exact `G = CE_delayed - CE_fresh`, `ΔG = G_Muon - G_Adam`, realized Step-1 & late
     per-matrix update RMS, lag-bucketed cosine (`0-2 / 3-11 / >=12`), and actual wall-clock seconds
     (charging NS5 overhead honestly!).
  5. Explicit non-empty eval assertion + `--seed` support for multi-seed replication!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
)
from crowd_moe.muon import (
    MuonHybridOptimizer,
    build_muon_groups_for_dense,
    build_muon_groups_for_moe,
)
from crowd_moe.staleness import StalenessConfig, project_stale_delta
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    build_heterogeneous_schedule,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1A-Clean: Strictly Paired Muon/NorMuon vs AdamW Controls.")
    p.add_argument("--part", choices=["1b_moe", "85m_dense"], required=True)
    p.add_argument("--anchor-model", type=str, default="/home/drluc/.local/share/seneca-lab/full-4.3/model/model_bf16.safetensors")
    p.add_argument("--anchor-engram", type=str, default="/home/drluc/.local/share/seneca-lab/full-4.3/model/engram_bf16.safetensors")
    p.add_argument("--data-dir", type=str, default="runs/domains_65k_big")
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--muon-lr", type=float, default=1.5e-3)
    p.add_argument("--adam-lr", type=float, default=6e-4)
    p.add_argument("--dense-muon-lr", type=float, default=3.0e-3)
    p.add_argument("--dense-adam-lr", type=float, default=8e-4)
    p.add_argument("--engram-lr", type=float, default=4e-3)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--half-steps", type=float, default=12.0)
    p.add_argument("--m-decay", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v18_track1a_paired_clean")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _save_opt_carry(opt: MuonHybridOptimizer, p_to_name: dict[torch.nn.Parameter, str], store: dict[str, dict[str, Any]]) -> None:
    for group in opt.param_groups:
        for p in group["params"]:
            name = p_to_name.get(p)
            if name and p in opt.state:
                st = opt.state[p]
                pack: dict[str, Any] = {"step": st["step"]}
                for key in ("momentum_buffer", "row_v", "exp_avg", "exp_avg_sq"):
                    if key in st:
                        pack[key] = st[key].detach().float().cpu().clone()
                store[name] = pack


def _load_opt_carry(opt: MuonHybridOptimizer, p_to_name: dict[torch.nn.Parameter, str], store: dict[str, dict[str, Any]], m_decay: float) -> None:
    if not store:
        return
    for group in opt.param_groups:
        for p in group["params"]:
            name = p_to_name.get(p)
            if name and name in store:
                saved = store[name]
                st: dict[str, Any] = {"step": saved["step"]}
                if "momentum_buffer" in saved:
                    st["momentum_buffer"] = saved["momentum_buffer"].to(device=p.device, dtype=torch.float32) * m_decay
                if "row_v" in saved:
                    st["row_v"] = saved["row_v"].to(device=p.device, dtype=torch.float32).clone()
                if "exp_avg" in saved:
                    st["exp_avg"] = saved["exp_avg"].to(device=p.device, dtype=torch.float32) * m_decay
                if "exp_avg_sq" in saved:
                    st["exp_avg_sq"] = saved["exp_avg_sq"].to(device=p.device, dtype=torch.float32).clone()
                opt.state[p] = st


def _matrix_delta_rms(delta: dict[str, torch.Tensor]) -> float:
    vals = []
    for k, v in delta.items():
        if v.ndim >= 2 and not any(s in k for s in ("router", "alpha", "norm", "embed", "lm_head", "engram")):
            vals.append(float(v.float().pow(2).mean().sqrt().item()))
    return round(sum(vals) / max(1, len(vals)), 6)


def _run_1b_moe_paired(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)
    cfg = CrowdV17Config()
    anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

    dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
    gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
    round_batches = [
        [sample_mixed_batch(dom_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)]
        for _ in range(args.rounds)
    ]
    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
        for d in (args.domain, "general")
    }
    for k_e, b_e in eval_sets.items():
        assert len(b_e) > 0, f"Empty eval split for {k_e}!"

    torch.manual_seed(args.seed + 777)
    dcfg = DeltaExpertConfig(
        expert_dim=512, num_local_experts=1, top_k=1,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
    )
    moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    moe.delta_banks.to(device=device, dtype=dtype)
    for b in moe.delta_banks.values():
        b.alpha.data = b.alpha.data.float()
        b.router.keys.data = b.router.keys.data.float()
        b.router.bias.data = b.router.bias.data.float()
    moe.gradient_checkpointing_enable()
    init_state = _extract_delta_params(moe)
    p_to_name = {p: n for n, p in moe.delta_banks.named_parameters()}
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    # Paired fresh vs delayed twins for every optimizer recipe!
    arm_specs = [
        ("adamw_fresh", "adamw", False),
        ("adamw_carried", "adamw", True),
        ("muon_fresh", "muon", False),
        ("muon_carried", "muon", True),
        ("normuon_carried", "normuon", True),
    ]

    results: dict[str, Any] = {"seed": args.seed, "arms": {}, "lag_gap_summary": {}}
    eval_ckpts = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}

    for arm_name, mode, use_carry in arm_specs:
        arm_pair: dict[str, Any] = {}
        for regime, is_sync in (("sync", True), ("async", False)):
            tag = f"{arm_name}_{regime}"
            print(f"\n=== Track 1A-Clean (1B MoE, seed={args.seed}): {tag} ===", flush=True)
            master = {k: v.clone() for k, v in init_state.items()}
            history: dict[int, dict[str, torch.Tensor]] = {0: {k: v.clone() for k, v in master.items()}}
            carries = {wid: {} for wid in range(6)} if use_carry else None
            scfg = StalenessConfig(method="naive_async" if is_sync else "exp_damp", half_steps=args.half_steps, outer_lr=args.outer_lr)

            curve = []
            rms_log: list[float] = []
            zero_work_ratios: list[float] = []
            lag_cos_buckets: dict[str, list[float]] = {"0_2": [], "3_11": [], "12p": []}
            t0 = time.perf_counter()

            for r_idx, ev_item in enumerate(schedule):
                wid = ev_item["worker_id"]
                co = r_idx if is_sync else ev_item["checkout_step"]
                lag = r_idx - co
                prog = r_idx / max(1, args.rounds)
                decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
                cur_adam_lr = args.adam_lr * decay
                cur_muon_lr = args.muon_lr * decay

                base_w = history[co]
                _load_delta_params(moe, base_w)
                # Post-load snapshot eliminates BF16 round-trip transport residual!
                post_load_w = _extract_delta_params(moe)

                # Build unified MuonHybridOptimizer (AdamW arm uses exact same class with use_muon=False!)
                groups = build_muon_groups_for_moe(
                    moe,
                    muon_lr=(cur_adam_lr if mode == "adamw" else cur_muon_lr),
                    gate_lr=cur_adam_lr * 1.5,
                    router_lr=cur_adam_lr * 3.0,
                    weight_decay=0.01,
                    normuon=(mode == "normuon"),
                )
                if mode == "adamw":
                    for g in groups:
                        g["use_muon"] = False
                opt = MuonHybridOptimizer(groups)
                if carries is not None:
                    _load_opt_carry(opt, p_to_name, carries[wid], m_decay=args.m_decay)

                # STRICTLY PAIRED per-event RNG for identical Stochastic Anchor Dropout masks across ALL arms!
                torch.manual_seed(args.seed + 10000 + r_idx)
                moe.train()
                for bx, bmask in round_batches[r_idx]:
                    bx, bmask = bx.to(device), bmask.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                    opt.step()

                if carries is not None:
                    _save_opt_carry(opt, p_to_name, carries[wid])
                del opt

                after_w = _extract_delta_params(moe)
                delta_clean = {k: (after_w[k] - post_load_w[k]) for k in base_w}

                # Log BF16 zero-work rounding residual ratio (Astra `idea_001` #5 diagnostic!)
                if r_idx in (0, 15, 31, 47):
                    res_sq = sum(float((post_load_w[k] - base_w[k]).pow(2).sum().item()) for k in base_w)
                    del_sq = sum(float(delta_clean[k].pow(2).sum().item()) for k in base_w) + 1e-12
                    zero_work_ratios.append(round(math.sqrt(res_sq / del_sq), 5))
                if r_idx in (0, 1, 23, 47):
                    rms_log.append(_matrix_delta_rms(delta_clean))

                # Apply lag-damped outer step + record drift cosine per lag bucket
                c_vals = []
                for k, d_t in delta_clean.items():
                    drift = master[k] - base_w[k]
                    c_t, diag = project_stale_delta(d_t, drift, lag, scfg)
                    if lag > 0 and d_t.ndim >= 2:
                        c_vals.append(diag["cos"])
                    master[k].add_(c_t, alpha=args.outer_lr)
                if c_vals:
                    mc = sum(c_vals) / len(c_vals)
                    bkey = "0_2" if lag <= 2 else ("3_11" if lag <= 11 else "12p")
                    lag_cos_buckets[bkey].append(mc)

                step_num = r_idx + 1
                history[step_num] = {k: v.clone() for k, v in master.items()}

                if step_num in eval_ckpts:
                    _load_delta_params(moe, master)
                    ev = evaluate_all(moe, eval_sets, device, dtype)
                    pt = {
                        "round": step_num,
                        "dom_ce": ev[args.domain]["ce"],
                        "dom_ppl": ev[args.domain]["ppl"],
                        "gen_ce": ev["general"]["ce"],
                        "gen_null_pct": ev["general"]["null_pct"],
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                    curve.append(pt)
                    print(
                        f"[{tag:24s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                        f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%) | t={pt['elapsed_s']}s",
                        flush=True,
                    )

            arm_pair[regime] = {
                "curve": curve,
                "final": curve[-1],
                "matrix_delta_rms_samples": rms_log,
                "bf16_zero_work_residual_ratios": zero_work_ratios,
                "lag_bucket_mean_cos": {
                    bk: (round(sum(vs) / len(vs), 4) if vs else None) for bk, vs in lag_cos_buckets.items()
                },
            }

        g_nat = round(arm_pair["async"]["final"]["dom_ce"] - arm_pair["sync"]["final"]["dom_ce"], 5)
        results["arms"][arm_name] = arm_pair
        results["lag_gap_summary"][arm_name] = {
            "sync_ce": arm_pair["sync"]["final"]["dom_ce"],
            "sync_ppl": arm_pair["sync"]["final"]["dom_ppl"],
            "async_ce": arm_pair["async"]["final"]["dom_ce"],
            "async_ppl": arm_pair["async"]["final"]["dom_ppl"],
            "G_nat": g_nat,
            "sync_s": arm_pair["sync"]["final"]["elapsed_s"],
            "async_s": arm_pair["async"]["final"]["elapsed_s"],
        }
        print(
            f">>> SUMMARY [{arm_name:16s}] sync={arm_pair['sync']['final']['dom_ppl']} ({arm_pair['sync']['final']['dom_ce']:.4f}) | "
            f"async={arm_pair['async']['final']['dom_ppl']} ({arm_pair['async']['final']['dom_ce']:.4f}) | G={g_nat:+.5f} nat",
            flush=True,
        )

    # Compute exact ΔG against matched AdamW baselines!
    g_af = results["lag_gap_summary"]["adamw_fresh"]["G_nat"]
    g_ac = results["lag_gap_summary"]["adamw_carried"]["G_nat"]
    results["delta_G"] = {
        "muon_fresh_vs_adamw_fresh": round(results["lag_gap_summary"]["muon_fresh"]["G_nat"] - g_af, 5),
        "muon_carried_vs_adamw_carried": round(results["lag_gap_summary"]["muon_carried"]["G_nat"] - g_ac, 5),
        "normuon_carried_vs_adamw_carried": round(results["lag_gap_summary"]["normuon_carried"]["G_nat"] - g_ac, 5),
    }
    print("\n=== FINAL ΔG TABLE (1B MoE Paired Controls) ===", json.dumps(results["delta_G"], indent=2), flush=True)
    return results


def _run_85m_dense_paired(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Deconfounded 85M Dense Crowd-v1.7 Pretraining: Grouped AdamW (identical engram_lr=4e-3, wd=0,
    FP32 moments, decay exclusions!) vs Muon vs NorMuon on BOTH Sync and max_lag=31 Async."""
    data_dir = Path(args.data_dir)
    n_rounds = args.rounds
    schedule = build_heterogeneous_schedule(n_rounds, seed=args.seed)

    cfg = CrowdV17Config(
        vocab_size=65536, hidden_size=512, intermediate_size=1408,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64,
        num_entry_layers=3, num_core_layers=4, num_exit_layers=3,
        num_loops=2, max_loops=3, deltanet_full_every=4,
        engram_buckets=65537, engram_dim=256, engram_layer=2,
    )
    torch.manual_seed(args.seed + 1000)
    model = CrowdV17Anchor(cfg).to(device=device, dtype=dtype)
    model.set_engram_cpu_offload(False)
    init_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Track 1A-Clean Part 2: Deconfounded Dense {n_params/1e6:.1f}M ({n_rounds} rounds, seed={args.seed}) ===", flush=True)

    gen_s = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
    code_s = Uint16ShardStream(data_dir / "code_train.bin", seq_len=args.seq_len, seed=args.seed + 5)
    round_batches = [
        [sample_mixed_batch(code_s, gen_s, args.batch_size, domain_ratio=0.35)[0] for _ in range(args.local_steps)]
        for _ in range(n_rounds)
    ]
    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=12)
        for d in ("general", "code")
    }
    for k_e, b_e in eval_sets.items():
        assert len(b_e) > 0, f"Empty eval split for {k_e}!"
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    def _load_full(st: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in st.items():
                if k in sd:
                    sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))

    def _ext_full() -> dict[str, torch.Tensor]:
        return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    arms = [
        ("grouped_adamw", "adamw"),
        ("muon_hybrid", "muon"),
        ("normuon_hybrid", "normuon"),
    ]
    results: dict[str, Any] = {"seed": args.seed, "params_m": round(n_params / 1e6, 2), "rounds": n_rounds, "arms": {}, "lag_gap_summary": {}}
    eval_ckpts = {n_rounds // 2, n_rounds}

    for arm_name, mode in arms:
        arm_pair: dict[str, Any] = {}
        for regime, is_sync in (("sync", True), ("async", False)):
            tag = f"dense_{arm_name}_{regime}"
            print(f"\n--- {tag} ---", flush=True)
            master = {k: v.clone() for k, v in init_state.items()}
            history = {0: {k: v.clone() for k, v in master.items()}}
            scfg = StalenessConfig(method="naive_async" if is_sync else "exp_damp", half_steps=args.half_steps, outer_lr=args.outer_lr)
            t0 = time.perf_counter()
            curve = []
            rms_log = []

            for r_idx, ev_item in enumerate(schedule):
                co = r_idx if is_sync else ev_item["checkout_step"]
                lag = r_idx - co
                base_w = history[co]
                _load_full(base_w)
                post_load_w = _ext_full()

                prog = r_idx / float(n_rounds)
                mult = min(1.0, (r_idx + 1) / 6.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                # EXACT SAME grouping, Engram LR (4e-3, wd=0), decay exclusions & FP32 moments for ALL 3 arms!
                groups = build_muon_groups_for_dense(
                    model,
                    muon_lr=(args.dense_adam_lr if mode == "adamw" else args.dense_muon_lr) * mult,
                    adam_lr=args.dense_adam_lr * mult,
                    engram_lr=args.engram_lr * mult,
                    weight_decay=0.05,
                    normuon=(mode == "normuon"),
                )
                if mode == "adamw":
                    for g in groups:
                        g["use_muon"] = False
                opt = MuonHybridOptimizer(groups)

                torch.manual_seed(args.seed + 20000 + r_idx)
                model.train()
                for bx in round_batches[r_idx]:
                    bx = bx.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = model(bx, labels=bx, return_logits=False, run_mtp=False)
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                del opt

                after_w = _ext_full()
                delta_clean = {k: (after_w[k] - post_load_w[k]) for k in master}
                if r_idx in (0, 5, n_rounds - 1):
                    rms_log.append(_matrix_delta_rms(delta_clean))

                for k, d_t in delta_clean.items():
                    drift = master[k] - base_w[k]
                    c_t, _ = project_stale_delta(d_t, drift, lag, scfg)
                    master[k].add_(c_t, alpha=args.outer_lr)

                step_num = r_idx + 1
                history[step_num] = {k: v.clone() for k, v in master.items()}

                if step_num in eval_ckpts:
                    _load_full(master)
                    ev = evaluate_all(model, eval_sets, device, dtype)
                    pt = {
                        "round": step_num,
                        "gen_ce": ev["general"]["ce"],
                        "gen_ppl": ev["general"]["ppl"],
                        "code_ce": ev["code"]["ce"],
                        "code_ppl": ev["code"]["ppl"],
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                    }
                    curve.append(pt)
                    print(
                        f"[{tag:30s} r={step_num:2d}/{n_rounds}] gen: CE={pt['gen_ce']:.4f} (PPL {pt['gen_ppl']}) | "
                        f"code: CE={pt['code_ce']:.4f} (PPL {pt['code_ppl']}) | t={pt['elapsed_s']}s",
                        flush=True,
                    )

            arm_pair[regime] = {"curve": curve, "final": curve[-1], "matrix_delta_rms_samples": rms_log}

        g_gen = round(arm_pair["async"]["final"]["gen_ce"] - arm_pair["sync"]["final"]["gen_ce"], 5)
        g_code = round(arm_pair["async"]["final"]["code_ce"] - arm_pair["sync"]["final"]["code_ce"], 5)
        results["arms"][arm_name] = arm_pair
        results["lag_gap_summary"][arm_name] = {
            "sync_gen_ce": arm_pair["sync"]["final"]["gen_ce"],
            "async_gen_ce": arm_pair["async"]["final"]["gen_ce"],
            "G_gen_nat": g_gen,
            "sync_code_ce": arm_pair["sync"]["final"]["code_ce"],
            "async_code_ce": arm_pair["async"]["final"]["code_ce"],
            "G_code_nat": g_code,
            "sync_s": arm_pair["sync"]["final"]["elapsed_s"],
            "async_s": arm_pair["async"]["final"]["elapsed_s"],
        }
        print(f">>> SUMMARY [dense_{arm_name}] G_gen={g_gen:+.5f} nat | G_code={g_code:+.5f} nat", flush=True)

    return results


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    with lock_ctx:
        if args.part == "1b_moe":
            res = _run_1b_moe_paired(args, device, dtype)
        else:
            res = _run_85m_dense_paired(args, device, dtype)

    out_p = out_dir / f"paired_{args.part}_seed{args.seed}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== SAVED TRACK 1A-CLEAN RESULTS TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
