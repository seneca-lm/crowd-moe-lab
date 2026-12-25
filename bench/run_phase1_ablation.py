"""End-to-End Phase-1 (Option A) & Phase-2 (Subset Drift) Controlled Ablation Suite.

Runs safely on a single GPU (respecting SENECA's `gpu*.lock` so GPU 0 stays free for live cross-checks):
  1. Pre-trains (or loads) a shared 85M-Mini Crowd-v1.7 Anchor on real general tokens.
  2. Evaluates Baseline 0 (Frozen Anchor) and Baseline 1 (Compute-Matched Dense Continuation).
  3. Trains isolated Domain Experts (Code, Math, Science/German) completely asynchronously on 80/20 mixes.
  4. Merges them with ZERO retraining (Zero-Coord Plug-and-Play) and evaluates Single-Domain, General & Cross-Domain!
  5. Runs targeted ablations:
       - Stochastic Anchor Dropout (p=0.30 vs p=0.00)
       - Per-Loop Alpha in Looped Core (True vs False)
       - Zero-Coord vs +150-step Router-Only Calibration
  6. Runs Phase-2 Vxtzq Affinity-Subset Drift Test (2 subsets of 16 out of 32 fine-grained experts):
       - Naive `masked_softmax` vs `cosine_sigmoid` + global router matrix when unmasked globally!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

from safetensors.torch import save_file
import torch

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from bench.data import Uint16ShardStream, sample_mixed_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full Phase-1 & Phase-2 Crowd-v1.7 MoE ablations.")
    p.add_argument("--data-dir", type=str, required=True, help="Directory created by bench.prepare_domains")
    p.add_argument("--vocab-size", type=int, default=65536)
    p.add_argument("--anchor-steps", type=int, default=400, help="Pre-training steps for shared mini Anchor")
    p.add_argument("--expert-steps", type=int, default=250, help="Isolated training steps per async expert")
    p.add_argument("--calib-steps", type=int, default=120, help="Router-only calibration ablation steps")
    p.add_argument("--subset-steps", type=int, default=150, help="Phase-2 subset drift ablation steps per subset")
    p.add_argument("--expert-dim", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/phase1_mini_ablation")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def evaluate_model(
    model: CrowdV17Anchor | CrowdV17DeltaMoE,
    eval_sets: dict[str, list[torch.LongTensor]],
    device: torch.device,
    dtype: torch.dtype,
    disable_experts: bool = False,
) -> dict[str, dict[str, Any]]:
    model.eval()
    results: dict[str, dict[str, Any]] = {}
    is_moe = isinstance(model, CrowdV17DeltaMoE)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    for name, batches in eval_sets.items():
        losses: list[float] = []
        nulls: list[float] = []
        loads: list[list[float]] = []
        for x in batches:
            x = x.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                if is_moe:
                    out = model(x, labels=x, return_logits=False, disable_experts=disable_experts)
                else:
                    out = model(x, labels=x, return_logits=False, run_mtp=False)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
            if is_moe and not disable_experts:
                rs = model.routing_stats()
                if rs:
                    nulls.append(rs["avg_null_fraction"])
                    loads.append(rs["avg_per_expert_load"])
        mean_ce = sum(losses) / max(1, len(losses))
        mean_load = (
            [round(sum(r[i] for r in loads) / len(loads), 3) for i in range(len(loads[0]))]
            if loads
            else []
        )
        results[name] = {
            "ce": round(mean_ce, 4),
            "ppl": round(math.exp(min(mean_ce, 20.0)), 2),
            "null_pct": round(100.0 * sum(nulls) / len(nulls), 1) if nulls else 100.0,
            "loads": mean_load,
        }
    return results


def train_dense_anchor(
    cfg: CrowdV17Config,
    general_stream: Uint16ShardStream,
    steps: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> CrowdV17Anchor:
    torch.manual_seed(seed)
    model = CrowdV17Anchor(cfg).to(device=device, dtype=dtype)
    model.train()
    # Keep engram table WD=0
    no_decay, decay = [], []
    seen: set[int] = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "embed" in n or "engram" in n or "norm" in n or "loop_" in n or "alpha" in n or "beta" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1.5e-3,
        betas=(0.9, 0.95),
    )
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Cosine decay schedule with 10% warmup
        if step < max(10, steps // 10):
            lr_mult = step / max(10, steps // 10)
        else:
            prog = (step - max(10, steps // 10)) / max(1, steps - max(10, steps // 10))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = 1.5e-3 * lr_mult

        x = general_stream.sample_batch(batch_size).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = model(x, labels=x, return_logits=False, run_mtp=False)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            tok_s = (step * batch_size * general_stream.seq_len) / max(1e-6, time.perf_counter() - t0)
            print(f"[anchor {step:4d}/{steps}] ce={out.loss.item():.4f} tok/s={tok_s:.0f}", flush=True)
    return model


def train_single_async_expert(
    anchor: CrowdV17Anchor,
    domain_name: str,
    domain_stream: Uint16ShardStream,
    replay_stream: Uint16ShardStream,
    dcfg: DeltaExpertConfig,
    steps: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    out_pkg: Path,
    seed: int,
) -> Path:
    torch.manual_seed(seed)
    moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    moe.delta_banks.to(device=device, dtype=dtype)
    for bank in moe.delta_banks.values():
        bank.alpha.data = bank.alpha.data.float()
        bank.router.keys.data = bank.router.keys.data.float()
        bank.router.bias.data = bank.router.bias.data.float()

    opt = torch.optim.AdamW(moe.get_expert_optimizer_groups(weight_lr=8e-4, gate_lr=3e-3, router_lr=3e-3, weight_decay=0.01))
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    moe.train()
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        prog = step / max(1, steps)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = 8e-4 * lr_mult
        opt.param_groups[1]["lr"] = 3e-3 * lr_mult
        opt.param_groups[2]["lr"] = 3e-3 * lr_mult

        x, dom_mask = sample_mixed_batch(domain_stream, replay_stream, batch_size, domain_ratio=0.80)
        x, dom_mask = x.to(device), dom_mask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = moe(x, labels=x, return_logits=False, domain_targets=dom_mask, router_loss_weight=0.35)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            rs = moe.routing_stats()
            tok_s = (step * batch_size * domain_stream.seq_len) / max(1e-6, time.perf_counter() - t0)
            print(
                f"[exp:{domain_name} {step:4d}/{steps}] loss={out.loss.item():.4f} "
                f"aux={out.router_aux_loss.item() if out.router_aux_loss is not None else 0.0:.4f} "
                f"alpha={rs.get('avg_abs_tanh_alpha', 0.0):.3f} tok/s={tok_s:.0f}",
                flush=True,
            )

    return save_expert_package(moe, out_pkg, expert_names=[domain_name], domain_tag=domain_name, training_steps=steps, dtype=dtype)


def run_phase2_drift_ablation(
    anchor: CrowdV17Anchor,
    dom_streams: list[tuple[str, Uint16ShardStream]],
    eval_sets: dict[str, list[torch.LongTensor]],
    steps: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> dict[str, Any]:
    """Directly tests Vxtzq's Trap #1: Masked Softmax Logit Drift vs Cosine-Sigmoid + Global Router Matrix!

    Trains two 16-expert affinity subsets (out of 32 fine-grained d=32 experts, Top-4 active)
    independently on Domain 0 and Domain 1, then unmasks all 32 experts globally and measures
    routing balance & Cross-Domain CE!
    """
    drift_results: dict[str, Any] = {}
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    for mode in ("masked_softmax", "cosine_sigmoid"):
        print(f"\n=== Phase-2 Subset Drift Ablation: mode={mode} ===", flush=True)
        torch.manual_seed(777)
        global_keys = torch.randn(32, anchor.config.hidden_size)
        pkgs: list[Path] = []
        for idx in range(2):
            dom_name, stream = dom_streams[idx]
            g_ids = list(range(idx * 16, (idx + 1) * 16))
            dcfg = DeltaExpertConfig(
                expert_dim=32,
                num_local_experts=16,
                top_k=4,
                routing_mode=mode,
                null_threshold=0.45 if mode == "cosine_sigmoid" else 0.0,
                per_loop_alpha=True,
                anchor_dropout_p=0.15,
                balance_gamma=0.002,
                repulsion_weight=0.05 if mode == "cosine_sigmoid" else 0.0,
            )
            m = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True, global_expert_ids=g_ids)
            m.delta_banks.to(device=device, dtype=dtype)
            for b in m.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
                if mode == "cosine_sigmoid":
                    b.router.set_global_keys(global_keys)
                else:
                    # Simulate realistic async bias/scale divergence between disjoint softmax subsets
                    b.router.bias.data.fill_(1.2 if idx == 0 else -1.2)

            opt = torch.optim.AdamW(m.get_expert_optimizer_groups(weight_lr=8e-4, gate_lr=3e-3, router_lr=3e-3))
            m.train()
            for step in range(1, steps + 1):
                x = stream.sample_batch(batch_size).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = m(x, labels=x, return_logits=False, router_loss_weight=0.15)
                assert out.loss is not None
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(m.delta_banks.parameters(), 1.0)
                opt.step()
                m.step_load_balance()

            p = out_dir / f"phase2_{mode}_sub{idx}.safetensors"
            save_expert_package(
                m, p,
                expert_names=[f"{dom_name}_{i}" for i in range(16)],
                domain_tag=dom_name,
                training_steps=steps,
                dtype=dtype,
            )
            pkgs.append(p)

        # Unmask ALL 32 experts globally (ZERO retraining!)
        merged = CrowdV17DeltaMoE.from_merged_packages(
            anchor, pkgs, top_k=4, null_threshold=0.45 if mode == "cosine_sigmoid" else 0.0
        )
        ev = evaluate_model(merged, eval_sets, device, dtype, disable_experts=False)
        # Measure subset balance on Domain 0 and Domain 1
        d0_name, d1_name = dom_streams[0][0], dom_streams[1][0]
        d0_loads = ev[d0_name]["loads"]
        d1_loads = ev[d1_name]["loads"]
        sub0_on_d0 = round(sum(d0_loads[:16]), 3)
        sub1_on_d0 = round(sum(d0_loads[16:]), 3)
        sub0_on_d1 = round(sum(d1_loads[:16]), 3)
        sub1_on_d1 = round(sum(d1_loads[16:]), 3)

        drift_results[mode] = {
            "eval": {k: {"ce": v["ce"], "ppl": v["ppl"], "null_pct": v["null_pct"]} for k, v in ev.items()},
            "routing_share": {
                f"on_{d0_name}": {"subset0": sub0_on_d0, "subset1": sub1_on_d0},
                f"on_{d1_name}": {"subset0": sub0_on_d1, "subset1": sub1_on_d1},
            },
        }
        print(
            f"[phase2:{mode}] on_{d0_name}: sub0={sub0_on_d0}/sub1={sub1_on_d0} (CE={ev[d0_name]['ce']}) | "
            f"on_{d1_name}: sub0={sub0_on_d1}/sub1={sub1_on_d1} (CE={ev[d1_name]['ce']})",
            flush=True,
        )
    return drift_results


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    # Pick available non-general domains (at least 2, up to 3) with enough tokens
    chosen_domains: list[str] = []
    for cand in ("code", "math", "german", "science"):
        info = manifest.get("domains", {}).get(cand, {})
        if info.get("train_tokens", 0) >= 80_000 and info.get("val_tokens", 0) >= 8_000:
            chosen_domains.append(cand)
    chosen_domains = chosen_domains[:3]
    if len(chosen_domains) < 2:
        raise RuntimeError(f"Need >=2 domains with sufficient tokens, found: {chosen_domains} in {manifest}")

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config.mini_85m(vocab_size=args.vocab_size)
        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_train_streams = [
            (d, Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 10 * i))
            for i, d in enumerate(chosen_domains)
        ]

        # Build deterministic held-out evaluation sets
        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in chosen_domains + ["general"]:
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.batch_size, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.batch_size, max_batches=args.eval_batches)

        print(f"=== Domains selected: {chosen_domains} | Eval batches: { {k: len(v) for k, v in eval_sets.items()} } ===", flush=True)

        # 1. Train shared 85M-Mini Crowd-v1.7 Anchor on General corpus
        anchor_path = out_dir / "anchor_mini.safetensors"
        anchor = train_dense_anchor(cfg, gen_train, args.anchor_steps, args.batch_size, device, dtype, args.seed)
        save_file({k: v.detach().cpu() for k, v in anchor.state_dict().items() if k != "lm_head.weight"}, str(anchor_path))

        all_results: dict[str, Any] = {
            "config": {"domains": chosen_domains, "anchor_steps": args.anchor_steps, "expert_steps": args.expert_steps, "expert_dim": args.expert_dim},
            "anchor_params": anchor.param_breakdown(),
        }

        all_results["baseline_anchor"] = evaluate_model(anchor, eval_sets, device, dtype)
        print("\n[Baseline 0: Frozen Anchor]", json.dumps({k: v["ce"] for k, v in all_results["baseline_anchor"].items()}), flush=True)

        # 2. Compute-Matched Dense Continuation Baseline (unfrozen copy trained on combined domain + replay mix)
        print("\n=== Baseline 1: Compute-Matched Dense Continuation ===", flush=True)
        dense_cont = copy.deepcopy(anchor).to(device=device, dtype=dtype)
        dense_cont.train()
        opt_d = torch.optim.AdamW(dense_cont.parameters(), lr=4e-4, weight_decay=0.05)
        use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        # Same total steps as 1 expert * num_domains (actually equal token exposure to all experts combined!)
        total_cont_steps = args.expert_steps * len(chosen_domains)
        for step in range(1, total_cont_steps + 1):
            _, ds = dom_train_streams[(step - 1) % len(dom_train_streams)]
            x, _ = sample_mixed_batch(ds, gen_train, args.batch_size, domain_ratio=0.80)
            x = x.to(device)
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = dense_cont(x, labels=x, return_logits=False, run_mtp=False)
            assert out.loss is not None
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(dense_cont.parameters(), 1.0)
            opt_d.step()
        all_results["baseline_dense_cont"] = evaluate_model(dense_cont, eval_sets, device, dtype)
        print("[Baseline 1: Dense Continuation]", json.dumps({k: v["ce"] for k, v in all_results["baseline_dense_cont"].items()}), flush=True)
        del dense_cont, opt_d
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Option A Main Config: Stochastic Anchor Dropout (p=0.30) + Per-Loop Alpha
        print("\n=== Phase 1A: Option A (Anchor Dropout p=0.30, per_loop_alpha=True) ===", flush=True)
        dcfg_main = DeltaExpertConfig(
            expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=True, anchor_dropout_p=0.30,
        )
        pkgs_main: list[Path] = []
        for i, (dname, dstream) in enumerate(dom_train_streams):
            p = train_single_async_expert(
                anchor, dname, dstream, gen_train, dcfg_main,
                args.expert_steps, args.batch_size, device, dtype,
                out_dir / f"main_expert_{dname}.safetensors", seed=args.seed + 100 + i,
            )
            pkgs_main.append(p)

        moe_zero_coord = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs_main, top_k=2, null_threshold=0.5)
        all_results["option_a_zero_coord_top2"] = evaluate_model(moe_zero_coord, eval_sets, device, dtype)
        moe_zero_coord_top1 = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs_main, top_k=1, null_threshold=0.5)
        all_results["option_a_zero_coord_top1"] = evaluate_model(moe_zero_coord_top1, eval_sets, device, dtype)
        print("[Option A Zero-Coord Top-2]", json.dumps({k: v["ce"] for k, v in all_results["option_a_zero_coord_top2"].items()}), flush=True)

        # 4. Router-Only Calibration Ablation (+120 fast steps, experts frozen!)
        print(f"\n=== Phase 1B: Router-Only Calibration (+{args.calib_steps} steps) ===", flush=True)
        moe_cal = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs_main, top_k=2, null_threshold=0.5, anchor_dropout_p=0.0)
        moe_cal.set_router_only_mode(True)
        opt_c = torch.optim.AdamW(moe_cal.get_expert_optimizer_groups(router_lr=3e-3))
        moe_cal.train()
        for step in range(1, args.calib_steps + 1):
            _, ds = dom_train_streams[(step - 1) % len(dom_train_streams)]
            x, _ = sample_mixed_batch(ds, gen_train, args.batch_size, domain_ratio=0.75)
            x = x.to(device)
            opt_c.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe_cal(x, labels=x, return_logits=False, router_loss_weight=0.0)
            assert out.loss is not None
            out.loss.backward()
            opt_c.step()
        all_results["option_a_router_calibrated"] = evaluate_model(moe_cal, eval_sets, device, dtype)
        print("[Option A Router-Calibrated]", json.dumps({k: v["ce"] for k, v in all_results["option_a_router_calibrated"].items()}), flush=True)

        # 5. Ablation: NO Stochastic Anchor Dropout (p=0.0)
        print("\n=== Phase 1C Ablation: No Anchor Dropout (p=0.00) ===", flush=True)
        dcfg_nodrop = DeltaExpertConfig(
            expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=True, anchor_dropout_p=0.0,
        )
        pkgs_nodrop: list[Path] = []
        for i, (dname, dstream) in enumerate(dom_train_streams):
            p = train_single_async_expert(
                anchor, dname, dstream, gen_train, dcfg_nodrop,
                args.expert_steps, args.batch_size, device, dtype,
                out_dir / f"nodrop_expert_{dname}.safetensors", seed=args.seed + 100 + i,
            )
            pkgs_nodrop.append(p)
        moe_nodrop = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs_nodrop, top_k=2, null_threshold=0.5)
        all_results["ablation_no_anchor_dropout"] = evaluate_model(moe_nodrop, eval_sets, device, dtype)
        print("[Ablation No Anchor Dropout]", json.dumps({k: v["ce"] for k, v in all_results["ablation_no_anchor_dropout"].items()}), flush=True)

        # 6. Ablation: Shared Loop Alpha (per_loop_alpha=False)
        print("\n=== Phase 1D Ablation: Shared Loop Alpha (per_loop_alpha=False) ===", flush=True)
        dcfg_shared_lp = DeltaExpertConfig(
            expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=False, anchor_dropout_p=0.30,
        )
        pkgs_shlp: list[Path] = []
        for i, (dname, dstream) in enumerate(dom_train_streams):
            p = train_single_async_expert(
                anchor, dname, dstream, gen_train, dcfg_shared_lp,
                args.expert_steps, args.batch_size, device, dtype,
                out_dir / f"sharedlp_expert_{dname}.safetensors", seed=args.seed + 100 + i,
            )
            pkgs_shlp.append(p)
        moe_shlp = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs_shlp, top_k=2, null_threshold=0.5)
        all_results["ablation_shared_loop_alpha"] = evaluate_model(moe_shlp, eval_sets, device, dtype)
        print("[Ablation Shared Loop Alpha]", json.dumps({k: v["ce"] for k, v in all_results["ablation_shared_loop_alpha"].items()}), flush=True)

        # 7. Phase-2 Vxtzq Affinity-Subset Drift Ablation
        all_results["phase2_subset_drift"] = run_phase2_drift_ablation(
            anchor, dom_train_streams, eval_sets, args.subset_steps, args.batch_size, device, dtype, out_dir
        )

        res_file = out_dir / "ablation_results.json"
        res_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED FULL RESULTS TO {res_file} ===", flush=True)


if __name__ == "__main__":
    main()
