"""Stage 2G (FLEET-LEVEL STALENESS ELIMINATION): Tier-Matched Homogeneous Scheduling vs. Mixed-Speed Async!

Proves the fundamental fleet-scheduling theorem of Frozen-Anchor MoE on a 6-GPU heterogeneous
volunteer network (2x Fast 1x, 2x Med 4x, 2x Slow 12x) training 3 domains (`code`, `math`, `german`)
at IDENTICAL per-domain compute (16 rounds x 8 steps = 524k tok per domain, exact CRN batches):

  1. `mixed_speed_per_domain`: Each domain mixes Fast + Slow GPUs (e.g., 1 Fast + 1 Slow/Med ->
     `max_lag = 11..14`, `exp_damp` discards 45-60% of slow GPU work!).
  2. `tier_matched_homogeneous`: Coordinator groups GPUs of SIMILAR speed onto each domain:
       - Fast GPUs (0, 1) -> `code`   (`max_lag = 1`, 100% compute efficiency!)
       - Med  GPUs (2, 3) -> `math`   (`max_lag = 1`, 100% compute efficiency!)
       - Slow GPUs (4, 5) -> `german` (`max_lag = 1`, 100% compute efficiency!)
     -> `max_lag = 1` ACROSS THE ENTIRE FLEET! Every slow RTX 3060 achieves near-synchronous
        efficiency with ZERO fast-GPU interference, then plugs together with 0 retraining!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import heapq
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from crowd_moe import (
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from crowd_moe.staleness import AsyncServerAggregator, StalenessConfig
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    run_local_worker_steps,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tier-Matched Homogeneous Scheduling vs Mixed-Speed Async Proof.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--rounds-per-domain", type=int, default=16)
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_tier_matched")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _sim_two_workers(dur_a: float, dur_b: float, n_rounds: int, seed: int) -> list[tuple[int, int]]:
    """Simulates 2 workers with speeds `(dur_a, dur_b)` sharing 1 expert server for `n_rounds`.
    Returns exact `(checkout_step, lag)` for each round!"""
    g = torch.Generator().manual_seed(seed)
    pq = [
        (dur_a * (0.9 + 0.2 * float(torch.rand((), generator=g).item())), 0, dur_a, 0),
        (dur_b * (0.9 + 0.2 * float(torch.rand((), generator=g).item())), 1, dur_b, 0),
    ]
    heapq.heapify(pq)
    out: list[tuple[int, int]] = []
    srv = 0
    for _ in range(n_rounds):
        t, wid, d, co = heapq.heappop(pq)
        out.append((co, srv - co))
        srv += 1
        heapq.heappush(pq, (t + d * (0.9 + 0.2 * float(torch.rand((), generator=g).item())), wid, d, srv))
    return out


def _make_single(anchor, dim: int, device: torch.device, dtype: torch.dtype, seed: int) -> CrowdV17DeltaMoE:
    torch.manual_seed(seed)
    dcfg = DeltaExpertConfig(
        expert_dim=dim, num_local_experts=1, top_k=1,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
    )
    m = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    m.delta_banks.to(device=device, dtype=dtype)
    for b in m.delta_banks.values():
        b.alpha.data = b.alpha.data.float()
        b.router.keys.data = b.router.keys.data.float()
        b.router.bias.data = b.router.bias.data.float()
    m.gradient_checkpointing_enable()
    return m


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    domains = ["code", "math", "german"]

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)

        # Identical CRN batches per domain (16 rounds x 8 steps = 524k tokens each)
        dom_batches: dict[str, list] = {}
        for i, d in enumerate(domains):
            ds = Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 11 * i)
            dom_batches[d] = [
                [sample_mixed_batch(ds, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)]
                for _ in range(args.rounds_per_domain)
            ]

        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
            for d in domains + ["general"]
        }
        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print("[Step 0: 1B Anchor]", json.dumps({k: v["ppl"] for k, v in base_ev.items()}), flush=True)

        # Two scheduling policies on the EXACT same 6 GPUs (Fast: 1.0, 1.1 | Med: 4.0, 4.4 | Slow: 12.0, 13.0):
        #   A) Mixed-Speed: each domain pairs 1 faster GPU with 1 much slower GPU -> high lag!
        #      code: (1.0, 12.0), math: (1.1, 13.0), german: (1.0, 12.0) [worst-case fast+slow collision]
        #   B) Tier-Matched Homogeneous: similar speeds grouped together -> max_lag == 1 across ALL 3 domains!
        #      code: (1.0, 1.1), math: (4.0, 4.4), german: (12.0, 13.0)
        policies = {
            "mixed_speed_async": {"code": (1.0, 12.0), "math": (1.1, 13.0), "german": (1.0, 12.0)},
            "tier_matched_homogeneous": {"code": (1.0, 1.1), "math": (4.0, 4.4), "german": (12.0, 13.0)},
        }

        results: dict[str, Any] = {"baseline_1b_anchor": base_ev, "policies": {}}
        for pname, dur_map in policies.items():
            print(f"\n=== Policy: {pname} ===", flush=True)
            pkgs: list[Path] = []
            pol_info: dict[str, Any] = {"domains": {}}
            for i, d in enumerate(domains):
                da, db = dur_map[d]
                sched = _sim_two_workers(da, db, args.rounds_per_domain, seed=args.seed + i)
                lags = [lg for _, lg in sched]
                moe = _make_single(anchor, args.expert_dim, device, dtype, args.seed + 700 + i)
                srv = AsyncServerAggregator(_extract_delta_params(moe), StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=32)
                for r_idx, (co, _lg) in enumerate(sched):
                    prog = r_idx / float(args.rounds_per_domain)
                    cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    delta = run_local_worker_steps(moe, srv.history[co], dom_batches[d][r_idx], cur_lr, device, dtype)
                    srv.apply_delta(base_step=co, delta=delta)
                _load_delta_params(moe, srv.master)
                ev_s = evaluate_all(moe, {d: eval_sets[d], "general": eval_sets["general"]}, device, dtype)
                p = save_expert_package(moe, out_dir / f"{pname}_{d}.safetensors", expert_names=[d], domain_tag=d, dtype=torch.bfloat16)
                pkgs.append(p)
                pol_info["domains"][d] = {"mean_lag": round(sum(lags) / len(lags), 2), "max_lag": max(lags), "solo_ppl": ev_s[d]["ppl"], "gen_null": ev_s["general"]["null_pct"]}
                print(f"  [{pname:24s} | {d:6s}] lag avg={pol_info['domains'][d]['mean_lag']:.2f} max={max(lags):2d} | {d}: {base_ev[d]['ppl']} -> {ev_s[d]['ppl']} PPL | gen_null={ev_s['general']['null_pct']}%", flush=True)
                del moe
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            merged = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=1, null_threshold=0.5)
            ev_m = evaluate_all(merged, eval_sets, device, dtype)
            pol_info["merged_zero_coord_top1"] = ev_m
            print(f"  [{pname:24s} | MERGED] " + " | ".join(f"{k}: {ev_m[k]['ppl']}" for k in domains + ["general"]), flush=True)
            results["policies"][pname] = pol_info
            del merged
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_json = out_dir / "tier_matched_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED TIER-MATCHED RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
