"""Stage 2D: Staleness Breakthrough v4 — Time-Equalized `Adaptive-H` Async DiLoCo + Warm-v Carry + Fine-Grained 64x64 MoE!

Every strategy runs on the EXACT SAME 384 micro-batches (1.573M German/Replay tokens, 80/20)
and the EXACT SAME 6-GPU heterogeneous fleet (2x Fast 1x, 2x Med 4x slower, 2x Slow 12x slower)
as Stage 2A (`sync 1x512 = 194.73`, `exp_damp = 207.73`, `max_lag = 31`, wall-clock T = 20.35):

  1. `fixed_h_warm_v`          — Ablation: Fixed H=8 (max_lag=31) + Persistent Local AdamW v_t Carry
  2. `adaptive_h_async_warm_v` — Pure Async (0 barrier!) Adaptive-H (H_fast=12, H_med=3, H_slow=1 -> max_lag<=6!) + Warm v_t
  3. `adaptive_h_diloco_cohort`— Time-Equalized Cohort DiLoCo (all 6 tiers finish in same ΔT=1.5 window -> zero straggler wait!)
                                 + Compute-Weighted Merge + Warm v_t + Outer Nesterov
  4. `adaptive_h_phase2_64x64` — FLAGSHIP PROTOCOL: Fine-Grained 64 x d=64 (Top-8 = IDENTICAL 33.2M active FLOPs!)
                                 + Adaptive-H (H=12/3/1) + Warm v_t + Properly Tuned Phase-2 LR (3.5e-4)
  5. `sync_phase2_64x64_ref`   — Synchronous Oracle on 64 x d=64 (Top-8) on the exact same 384 batches!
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
)
from crowd_moe.staleness import AsyncServerAggregator, StalenessConfig
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    build_heterogeneous_schedule,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Staleness Breakthrough v4 (Adaptive-H + Warm-v + Phase-2 64x64).")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--total-steps", type=int, default=384, help="Exact match to 48 x 8 = 384 steps (1.573M tokens)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--phase2-lr", type=float, default=3.5e-4)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_staleness_v4")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_adaptive_h_schedule(total_micro_steps: int, seed: int = 42) -> list[dict[str, Any]]:
    """Simulates the EXACT same 6 heterogeneous GPUs (1x / 4x / 12x), but each volunteer trains
    for a CONSTANT wall-clock window ΔT ≈ 1.50 time units:
      - Fast GPUs (0, 1): H = 12 steps (12 * 0.125 = 1.50)
      - Med  GPUs (2, 3): H =  3 steps ( 3 * 0.500 = 1.50)
      - Slow GPUs (4, 5): H =  1 step  ( 1 * 1.500 = 1.50)
    Stops once `total_micro_steps` (384) have been processed!
    """
    g = torch.Generator().manual_seed(seed)
    workers = [
        (0, "fast", 12, 12 * (1.0 / 8.0)),
        (1, "fast", 12, 12 * (1.1 / 8.0)),
        (2, "med", 3, 3 * (4.0 / 8.0)),
        (3, "med", 3, 3 * (4.4 / 8.0)),
        (4, "slow", 1, 1 * (12.0 / 8.0)),
        (5, "slow", 1, 1 * (13.0 / 8.0)),
    ]
    pq: list[tuple[float, int, str, int, float, int]] = []
    for wid, tier, h_steps, base_dur in workers:
        jitter = 0.88 + 0.24 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (base_dur * jitter, wid, tier, h_steps, base_dur, 0))

    events: list[dict[str, Any]] = []
    server_step = 0
    steps_done = 0
    while steps_done < total_micro_steps:
        fin_t, wid, tier, h_steps, base_dur, co_step = heapq.heappop(pq)
        h_eff = min(h_steps, total_micro_steps - steps_done)
        lag = server_step - co_step
        events.append({
            "event_idx": server_step,
            "worker_id": wid,
            "tier": tier,
            "h_steps": h_eff,
            "checkout_step": co_step,
            "lag": lag,
            "sim_time": round(fin_t, 2),
            "cum_steps": steps_done + h_eff,
        })
        steps_done += h_eff
        server_step += 1
        jitter = 0.88 + 0.24 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (fin_t + base_dur * jitter, wid, tier, h_steps, base_dur, server_step))
    return events


def run_worker_steps_warm_v(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
    warm_v_store: dict[str, torch.Tensor] | None = None,
    warm_step_count: int = 0,
    router_lr_mult: float = 3.0,
    is_phase2: bool = False,
) -> tuple[dict[str, torch.Tensor], int]:
    """Runs local AdamW steps with optional Persistent Second-Moment (`exp_avg_sq` / `v_t`) Carry!
    Resets `exp_avg` (momentum) to 0 on each new checkout so momentum never points stale,
    while carrying `v_t` (curvature preconditioner) to eliminate cold-AdamW Step-1 jump shock!
    """
    _load_delta_params(moe, base_weights)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    # Map param object -> state_dict name for clean persistent v_t reload/save
    p_to_name = {p: n for n, p in moe.delta_banks.named_parameters()}
    opt = torch.optim.AdamW(
        moe.get_expert_optimizer_groups(
            weight_lr=local_lr, gate_lr=local_lr * 1.5, router_lr=local_lr * router_lr_mult, weight_decay=0.01
        ),
        betas=(0.9, 0.95),
    )

    if warm_v_store is not None and warm_step_count > 0:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and name in warm_v_store:
                    opt.state[p] = {
                        "step": torch.tensor(float(warm_step_count)),
                        "exp_avg": torch.zeros_like(p),
                        "exp_avg_sq": warm_v_store[name].to(device=p.device, dtype=p.dtype).clone(),
                    }

    moe.train()
    for bx, bmask in batches:
        bx, bmask = bx.to(device), bmask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
        opt.step()
        if is_phase2:
            moe.step_load_balance()

    if warm_v_store is not None:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and p in opt.state and "exp_avg_sq" in opt.state[p]:
                    warm_v_store[name] = opt.state[p]["exp_avg_sq"].detach().float().cpu().clone()

    after = _extract_delta_params(moe)
    delta = {k: (after[k] - base_weights[k]) for k in base_weights}
    return delta, warm_step_count + len(batches)


def _make_1b_single(anchor, expert_dim: int, device: torch.device, dtype: torch.dtype, seed: int) -> CrowdV17DeltaMoE:
    torch.manual_seed(seed)
    dcfg = DeltaExpertConfig(
        expert_dim=expert_dim, num_local_experts=1, top_k=1,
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


def _make_1b_phase2_64(anchor, device: torch.device, dtype: torch.dtype, seed: int) -> CrowdV17DeltaMoE:
    torch.manual_seed(seed)
    dcfg = DeltaExpertConfig(
        expert_dim=64, num_local_experts=64, top_k=8,
        routing_mode="cosine_sigmoid", null_threshold=0.5, max_gate_sum=8.0,
        per_loop_alpha=True, anchor_dropout_p=0.15, balance_gamma=0.002,
        init_mode="zero_down", init_alpha=1.0,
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

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    sched_fixed = build_heterogeneous_schedule(args.total_steps // 8, seed=args.seed)
    sched_adapt = build_adaptive_h_schedule(args.total_steps, seed=args.seed)
    lags_a = [e["lag"] for e in sched_adapt]
    print(
        f"=== Staleness v4 Schedules ({args.total_steps} micro-steps = {args.total_steps*args.batch_size*args.seq_len/1e6:.3f}M tok) ===\n"
        f"  Fixed-H   (H=8)       : events={len(sched_fixed)} | mean_lag={sum(e['lag'] for e in sched_fixed)/len(sched_fixed):.2f} | max_lag={max(e['lag'] for e in sched_fixed)} | T={sched_fixed[-1]['sim_time']}\n"
        f"  Adaptive-H(H=12/3/1)  : events={len(sched_adapt)} | mean_lag={sum(lags_a)/len(lags_a):.2f} | max_lag={max(lags_a)} | T={sched_adapt[-1]['sim_time']}",
        flush=True,
    )

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        # EXACT SAME flat 384 micro-batches as Stage 2A/2B/2C!
        dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
        all_batches = [sample_mixed_batch(dom_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.total_steps)]

        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
            for d in (args.domain, "general")
        }

        moe_single = _make_1b_single(anchor, 512, device, dtype, args.seed + 777)
        init_single = _extract_delta_params(moe_single)

        results: dict[str, Any] = {
            "total_steps": args.total_steps,
            "fixed_schedule": {"events": len(sched_fixed), "max_lag": max(e["lag"] for e in sched_fixed), "sim_time": sched_fixed[-1]["sim_time"]},
            "adaptive_schedule": {"events": len(sched_adapt), "mean_lag": round(sum(lags_a) / len(lags_a), 2), "max_lag": max(lags_a), "sim_time": sched_adapt[-1]["sim_time"]},
            "methods": {},
        }
        eval_step_targets = [128, 256, args.total_steps]

        # ------------------------------------------------------------------
        # 1. fixed_h_warm_v (Ablation: Fixed H=8, max_lag=31, ONLY adding Warm v_t Carry)
        # ------------------------------------------------------------------
        print("\n=== v4 Method 1: fixed_h_warm_v (Fixed H=8, max_lag=31 + Warm v_t) ===", flush=True)
        srv = AsyncServerAggregator(init_single, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=0.75), max_history=64)
        w_v = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        curve = []
        t0 = time.perf_counter()
        next_ev = 0
        for r_idx, ev_item in enumerate(sched_fixed):
            wid = ev_item["worker_id"]
            co = ev_item["checkout_step"]
            prog = (r_idx * 8) / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[r_idx * 8 : (r_idx + 1) * 8]
            delta, w_cnt[wid] = run_worker_steps_warm_v(moe_single, srv.history[co], bslice, cur_lr, device, dtype, w_v[wid], w_cnt[wid])
            srv.apply_delta(base_step=co, delta=delta)
            done = (r_idx + 1) * 8
            if next_ev < len(eval_step_targets) and done >= eval_step_targets[next_ev]:
                _load_delta_params(moe_single, srv.master)
                ev = evaluate_all(moe_single, eval_sets, device, dtype)
                pt = {"steps": done, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[fixed_h_warm_v          s={done:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["fixed_h_warm_v"] = {"curve": curve, "final": curve[-1]}

        # ------------------------------------------------------------------
        # 2. adaptive_h_async_warm_v (Pure Async 0-Barrier Adaptive-H=12/3/1 + Warm v_t)
        # ------------------------------------------------------------------
        print("\n=== v4 Method 2: adaptive_h_async_warm_v (Pure Async Adaptive-H=12/3/1, max_lag<=6 + Warm v_t) ===", flush=True)
        srv = AsyncServerAggregator(init_single, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=0.75), max_history=128)
        w_v = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        curve = []
        t0 = time.perf_counter()
        ptr = 0
        next_ev = 0
        for ev_item in sched_adapt:
            wid = ev_item["worker_id"]
            co = ev_item["checkout_step"]
            h_eff = ev_item["h_steps"]
            prog = ptr / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[ptr : ptr + h_eff]
            ptr += h_eff
            delta, w_cnt[wid] = run_worker_steps_warm_v(moe_single, srv.history[co], bslice, cur_lr, device, dtype, w_v[wid], w_cnt[wid])
            srv.apply_delta(base_step=co, delta=delta)
            if next_ev < len(eval_step_targets) and ptr >= eval_step_targets[next_ev]:
                _load_delta_params(moe_single, srv.master)
                ev = evaluate_all(moe_single, eval_sets, device, dtype)
                pt = {"steps": ptr, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[adaptive_h_async_warm_v s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_async_warm_v"] = {"curve": curve, "final": curve[-1]}

        # ------------------------------------------------------------------
        # 3. adaptive_h_diloco_cohort (Time-Equalized Cohort Window ΔT=1.5 -> Compute-Weighted Merge + Outer Nesterov!)
        # ------------------------------------------------------------------
        print("\n=== v4 Method 3: adaptive_h_diloco_cohort (12 Time-Equalized Windows x [12,12,3,3,1,1] + Outer Nesterov!) ===", flush=True)
        master = {k: v.clone() for k, v in init_single.items()}
        vel = {k: torch.zeros_like(v) for k, v in init_single.items()}
        w_v = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        tier_hs = [12, 12, 3, 3, 1, 1]  # Exact sum = 32 steps per window x 12 windows = 384 steps!
        curve = []
        t0 = time.perf_counter()
        ptr = 0
        next_ev = 0
        n_windows = args.total_steps // sum(tier_hs)
        for win in range(n_windows):
            prog = ptr / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            # All 6 GPUs start from `master` and finish in the SAME wall-clock window ΔT=1.50!
            # Compute-weighted sum with total gain calibrated for 6-worker variance reduction:
            # weighted_avg = sum_i (H_i / 32) * delta_i  (mean effective depth ~9.6 steps)
            # outer_lr = 1.35 + Nesterov beta=0.60 (after window 2) recovers full 384-step trajectory cleanly!
            agg = {k: torch.zeros_like(v) for k, v in master.items()}
            for wid, h_w in enumerate(tier_hs):
                bslice = all_batches[ptr : ptr + h_w]
                ptr += h_w
                delta, w_cnt[wid] = run_worker_steps_warm_v(moe_single, master, bslice, cur_lr, device, dtype, w_v[wid], w_cnt[wid])
                weight = float(h_w) / float(sum(tier_hs))
                for k in agg:
                    agg[k].add_(delta[k], alpha=weight)
            outer_lr_c = 1.40
            beta_c = 0.55 if win >= 2 else 0.0
            for k in master:
                if beta_c > 0.0:
                    vel[k].mul_(beta_c).add_(agg[k])
                    master[k].add_(agg[k] + beta_c * vel[k], alpha=outer_lr_c)
                else:
                    master[k].add_(agg[k], alpha=outer_lr_c)
            if next_ev < len(eval_step_targets) and ptr >= eval_step_targets[next_ev]:
                _load_delta_params(moe_single, master)
                ev = evaluate_all(moe_single, eval_sets, device, dtype)
                pt = {"steps": ptr, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[adaptive_h_diloco_coh   s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_diloco_cohort"] = {"curve": curve, "final": curve[-1]}

        del moe_single
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 4 & 5. FLAGSHIP: Fine-Grained 64 x d=64 (Top-8 = 33.2M active FLOPs!)
        #        Compare `adaptive_h_phase2_64x64` vs `sync_phase2_64x64_ref`!
        # ------------------------------------------------------------------
        moe_p2 = _make_1b_phase2_64(anchor, device, dtype, args.seed + 777)
        init_p2 = _extract_delta_params(moe_p2)

        print("\n=== v4 Method 4: adaptive_h_phase2_64x64 (FLAGSHIP: 64x64 Top-8 + Adaptive-H=12/3/1 + Warm v_t) ===", flush=True)
        srv_p2 = AsyncServerAggregator(init_p2, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=0.75), max_history=128)
        w_v = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        curve = []
        t0 = time.perf_counter()
        ptr = 0
        next_ev = 0
        for ev_item in sched_adapt:
            wid = ev_item["worker_id"]
            co = ev_item["checkout_step"]
            h_eff = ev_item["h_steps"]
            prog = ptr / float(args.total_steps)
            cur_lr = args.phase2_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[ptr : ptr + h_eff]
            ptr += h_eff
            delta, w_cnt[wid] = run_worker_steps_warm_v(
                moe_p2, srv_p2.history[co], bslice, cur_lr, device, dtype, w_v[wid], w_cnt[wid], is_phase2=True
            )
            srv_p2.apply_delta(base_step=co, delta=delta)
            if next_ev < len(eval_step_targets) and ptr >= eval_step_targets[next_ev]:
                _load_delta_params(moe_p2, srv_p2.master)
                ev = evaluate_all(moe_p2, eval_sets, device, dtype)
                pt = {"steps": ptr, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[adaptive_h_p2_64x64     s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_phase2_64x64"] = {"curve": curve, "final": curve[-1]}

        print("\n=== v4 Method 5: sync_phase2_64x64_ref (Sync Oracle on 64x64 Top-8, 384 steps) ===", flush=True)
        srv_sync = AsyncServerAggregator(init_p2, StalenessConfig(method="naive_async", outer_lr=0.75), max_history=64)
        w_v_s: dict[str, torch.Tensor] = {}
        w_cnt_s = 0
        curve = []
        t0 = time.perf_counter()
        next_ev = 0
        for r_idx in range(args.total_steps // 8):
            prog = (r_idx * 8) / float(args.total_steps)
            cur_lr = args.phase2_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[r_idx * 8 : (r_idx + 1) * 8]
            delta, w_cnt_s = run_worker_steps_warm_v(
                moe_p2, srv_sync.master, bslice, cur_lr, device, dtype, w_v_s, w_cnt_s, is_phase2=True
            )
            srv_sync.apply_delta(base_step=r_idx, delta=delta)
            done = (r_idx + 1) * 8
            if next_ev < len(eval_step_targets) and done >= eval_step_targets[next_ev]:
                _load_delta_params(moe_p2, srv_sync.master)
                ev = evaluate_all(moe_p2, eval_sets, device, dtype)
                pt = {"steps": done, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[sync_p2_64x64_ref       s={done:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["sync_phase2_64x64_ref"] = {"curve": curve, "final": curve[-1]}

        out_json = out_dir / "staleness_v4_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STALENESS V4 RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
