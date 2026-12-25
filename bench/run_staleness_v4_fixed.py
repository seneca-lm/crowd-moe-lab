"""Stage 2D-Fixed: Staleness Breakthrough v4 — Time-Equalized `Adaptive-H` DiLoCo + Full `(m,v)` Carry + Fine-Grained `64x64`!

Fixes the Step-1 bias-correction bug in v4-draft (never zero `exp_avg` while setting `step=40`!)
and runs a crisp, apples-to-apples comparison on the EXACT SAME 384 micro-batches (1.573M German/Replay
tokens) and EXACT SAME 6-GPU heterogeneous fleet (1x / 4x / 12x) as Stage 2A (`sync 1x512 = 194.73`,
`exp_damp = 207.73`, `max_lag = 31`, wall-clock `T = 20.35`):

  1. `adaptive_h_async_clean`      — Pure Async (0 barrier!) Adaptive-H (H=12/3/1, max_lag=8) + clean local AdamW
  2. `adaptive_h_diloco_1x512`     — Time-Equalized Cohort DiLoCo (12 windows x [12,12,3,3,1,1], lag=0, 0 straggler wait!)
                                     + Full Local `(m,v)` Carry (DiLoCo/Streaming-DiLoCo) + Outer Nesterov
  3. `fixed_h_full_mv_carry`       — Ablation: Fixed H=8 (`max_lag=31`) + Full Local `(m,v)` Carry + `exp_damp`
  4. `adaptive_h_diloco_p2_64x64`  — **FLAGSHIP 4B-A1B PROTOCOL**: Fine-Grained `64 x d=64` (`Top-8` = IDENTICAL 33.2M active FLOPs!)
                                     + Time-Equalized Cohort DiLoCo (`H=12/3/1`, lag=0!) + Full `(m,v)` Carry + Outer Nesterov!
  5. `sync_p2_64x64_oracle`        — Synchronous `64 x d=64` (`Top-8`) oracle on the exact same 384 batches!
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
from bench.run_staleness_v4 import (
    _make_1b_phase2_64,
    _make_1b_single,
    build_adaptive_h_schedule,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Staleness Breakthrough v4-Fixed (Adaptive-H + Full m,v Carry + Phase-2 64x64).")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--total-steps", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--phase2-lr", type=float, default=4.5e-4)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_staleness_v4_fixed")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_worker_steps_clean(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
    opt_state_store: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    step_count: int = 0,
    router_lr_mult: float = 3.0,
    is_phase2: bool = False,
    m_decay_on_checkout: float = 0.5,
) -> tuple[dict[str, torch.Tensor], int]:
    """Runs local AdamW steps with either:
      - Clean fresh AdamW (`opt_state_store=None`), OR
      - Full `(m, v)` persistent state carry (`opt_state_store={}`): carries BOTH `exp_avg` (softly damped
        by `m_decay_on_checkout` on checkout) and `exp_avg_sq`, keeping exact AdamW bias correction!
    """
    _load_delta_params(moe, base_weights)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    p_to_name = {p: n for n, p in moe.delta_banks.named_parameters()}
    opt = torch.optim.AdamW(
        moe.get_expert_optimizer_groups(
            weight_lr=local_lr, gate_lr=local_lr * 1.5, router_lr=local_lr * router_lr_mult, weight_decay=0.01
        ),
        betas=(0.9, 0.95),
    )

    if opt_state_store is not None and step_count > 0:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and name in opt_state_store:
                    m_cpu, v_cpu = opt_state_store[name]
                    opt.state[p] = {
                        "step": torch.tensor(float(step_count)),
                        "exp_avg": (m_cpu.to(device=p.device, dtype=p.dtype) * float(m_decay_on_checkout)),
                        "exp_avg_sq": v_cpu.to(device=p.device, dtype=p.dtype).clone(),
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

    if opt_state_store is not None:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and p in opt.state and "exp_avg" in opt.state[p]:
                    opt_state_store[name] = (
                        opt.state[p]["exp_avg"].detach().float().cpu().clone(),
                        opt.state[p]["exp_avg_sq"].detach().float().cpu().clone(),
                    )

    after = _extract_delta_params(moe)
    delta = {k: (after[k] - base_weights[k]) for k in base_weights}
    del opt
    return delta, step_count + len(batches)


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
    eval_step_targets = [128, 256, args.total_steps]

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
        all_batches = [sample_mixed_batch(dom_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.total_steps)]
        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
            for d in (args.domain, "general")
        }

        moe_single = _make_1b_single(anchor, 512, device, dtype, args.seed + 777)
        init_single = _extract_delta_params(moe_single)
        results: dict[str, Any] = {"total_steps": args.total_steps, "methods": {}}

        # ------------------------------------------------------------------
        # 1. adaptive_h_async_clean (Pure Async 0-barrier Adaptive-H=12/3/1, max_lag=8, clean AdamW!)
        # ------------------------------------------------------------------
        print("\n=== v4-Fixed Method 1: adaptive_h_async_clean (0-Barrier Adaptive-H=12/3/1, max_lag=8) ===", flush=True)
        srv = AsyncServerAggregator(init_single, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=0.75), max_history=128)
        curve, t0, ptr, next_ev = [], time.perf_counter(), 0, 0
        for ev_item in sched_adapt:
            co, h_eff = ev_item["checkout_step"], ev_item["h_steps"]
            prog = ptr / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[ptr : ptr + h_eff]
            ptr += h_eff
            delta, _ = run_worker_steps_clean(moe_single, srv.history[co], bslice, cur_lr, device, dtype, opt_state_store=None)
            srv.apply_delta(base_step=co, delta=delta)
            if next_ev < len(eval_step_targets) and ptr >= eval_step_targets[next_ev]:
                _load_delta_params(moe_single, srv.master)
                ev = evaluate_all(moe_single, eval_sets, device, dtype)
                pt = {"steps": ptr, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[adaptive_h_async_clean   s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_async_clean"] = {"curve": curve, "final": curve[-1]}

        # ------------------------------------------------------------------
        # 2. fixed_h_full_mv_carry (Ablation: Fixed H=8, max_lag=31 + Full (m,v) Carry + exp_damp)
        # ------------------------------------------------------------------
        print("\n=== v4-Fixed Method 2: fixed_h_full_mv_carry (Fixed H=8, max_lag=31 + Full m,v Carry) ===", flush=True)
        srv = AsyncServerAggregator(init_single, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=0.75), max_history=64)
        w_st = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        curve, t0, next_ev = [], time.perf_counter(), 0
        for r_idx, ev_item in enumerate(sched_fixed):
            wid, co = ev_item["worker_id"], ev_item["checkout_step"]
            prog = (r_idx * 8) / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            bslice = all_batches[r_idx * 8 : (r_idx + 1) * 8]
            delta, w_cnt[wid] = run_worker_steps_clean(moe_single, srv.history[co], bslice, cur_lr, device, dtype, w_st[wid], w_cnt[wid], m_decay_on_checkout=0.5)
            srv.apply_delta(base_step=co, delta=delta)
            done = (r_idx + 1) * 8
            if next_ev < len(eval_step_targets) and done >= eval_step_targets[next_ev]:
                _load_delta_params(moe_single, srv.master)
                ev = evaluate_all(moe_single, eval_sets, device, dtype)
                pt = {"steps": done, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[fixed_h_full_mv_carry    s={done:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["fixed_h_full_mv_carry"] = {"curve": curve, "final": curve[-1]}

        # ------------------------------------------------------------------
        # 3. adaptive_h_diloco_1x512 (Time-Equalized Cohort DiLoCo: 12 windows x [12,12,3,3,1,1], lag=0!)
        # ------------------------------------------------------------------
        print("\n=== v4-Fixed Method 3: adaptive_h_diloco_1x512 (12 Time-Equalized Windows, lag=0 + Full m,v + Outer Nesterov!) ===", flush=True)
        master = {k: v.clone() for k, v in init_single.items()}
        vel = {k: torch.zeros_like(v) for k, v in init_single.items()}
        w_st = {wid: {} for wid in range(6)}
        w_cnt = {wid: 0 for wid in range(6)}
        tier_hs = [12, 12, 3, 3, 1, 1]
        curve, t0, ptr, next_ev = [], time.perf_counter(), 0, 0
        for win in range(args.total_steps // sum(tier_hs)):
            prog = ptr / float(args.total_steps)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            agg = {k: torch.zeros_like(v) for k, v in master.items()}
            for wid, h_w in enumerate(tier_hs):
                bslice = all_batches[ptr : ptr + h_w]
                ptr += h_w
                delta, w_cnt[wid] = run_worker_steps_clean(moe_single, master, bslice, cur_lr, device, dtype, w_st[wid], w_cnt[wid], m_decay_on_checkout=0.7)
                weight = float(h_w) / float(sum(tier_hs))
                for k in agg:
                    agg[k].add_(delta[k], alpha=weight)
            outer_lr_c = 1.65
            beta_c = 0.65 if win >= 2 else 0.0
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
                print(f"[adaptive_h_diloco_1x512  s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_diloco_1x512"] = {"curve": curve, "final": curve[-1]}

        del moe_single, w_st, master, vel, agg
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 4. FLAGSHIP: adaptive_h_diloco_p2_64x64 (Fine-Grained 64 x d=64, Top-8 = 33.2M active + Adaptive-H Cohort DiLoCo!)
        # ------------------------------------------------------------------
        moe_p2 = _make_1b_phase2_64(anchor, device, dtype, args.seed + 777)
        init_p2 = _extract_delta_params(moe_p2)

        print("\n=== v4-Fixed Method 4: adaptive_h_diloco_p2_64x64 (FLAGSHIP: 64x64 Top-8 + Adaptive-H Cohort DiLoCo, lag=0!) ===", flush=True)
        master_p2 = {k: v.clone() for k, v in init_p2.items()}
        vel_p2 = {k: torch.zeros_like(v) for k, v in init_p2.items()}
        # Store only 2 shared optimizer states (per-tier) to keep host RAM crisp for 64x64!
        w_st_p2 = {wid: {} for wid in range(6)}
        w_cnt_p2 = {wid: 0 for wid in range(6)}
        curve, t0, ptr, next_ev = [], time.perf_counter(), 0, 0
        for win in range(args.total_steps // sum(tier_hs)):
            prog = ptr / float(args.total_steps)
            cur_lr = args.phase2_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            agg_p2 = {k: torch.zeros_like(v) for k, v in master_p2.items()}
            for wid, h_w in enumerate(tier_hs):
                bslice = all_batches[ptr : ptr + h_w]
                ptr += h_w
                delta, w_cnt_p2[wid] = run_worker_steps_clean(
                    moe_p2, master_p2, bslice, cur_lr, device, dtype, w_st_p2[wid], w_cnt_p2[wid],
                    is_phase2=True, m_decay_on_checkout=0.7,
                )
                weight = float(h_w) / float(sum(tier_hs))
                for k in agg_p2:
                    agg_p2[k].add_(delta[k], alpha=weight)
            outer_lr_p2 = 1.50
            beta_p2 = 0.60 if win >= 2 else 0.0
            for k in master_p2:
                if beta_p2 > 0.0:
                    vel_p2[k].mul_(beta_p2).add_(agg_p2[k])
                    master_p2[k].add_(agg_p2[k] + beta_p2 * vel_p2[k], alpha=outer_lr_p2)
                else:
                    master_p2[k].add_(agg_p2[k], alpha=outer_lr_p2)
            if next_ev < len(eval_step_targets) and ptr >= eval_step_targets[next_ev]:
                _load_delta_params(moe_p2, master_p2)
                ev = evaluate_all(moe_p2, eval_sets, device, dtype)
                pt = {"steps": ptr, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[adaptive_h_diloco_64x64  s={ptr:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["adaptive_h_diloco_p2_64x64"] = {"curve": curve, "final": curve[-1]}

        del master_p2, vel_p2, w_st_p2, agg_p2
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 5. sync_p2_64x64_oracle (Continuous single-GPU AdamW on 64x64 Top-8, 384 steps)
        # ------------------------------------------------------------------
        print("\n=== v4-Fixed Method 5: sync_p2_64x64_oracle (Sync 64x64 Top-8, 384 steps) ===", flush=True)
        _load_delta_params(moe_p2, init_p2)
        opt_s = torch.optim.AdamW(
            moe_p2.get_expert_optimizer_groups(weight_lr=args.phase2_lr, gate_lr=args.phase2_lr * 1.5, router_lr=args.phase2_lr * 3.0, weight_decay=0.01),
            betas=(0.9, 0.95),
        )
        use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        curve, t0, next_ev = [], time.perf_counter(), 0
        for st_idx, (bx, bmask) in enumerate(all_batches, 1):
            moe_p2.train()
            prog = (st_idx - 1) / float(args.total_steps)
            mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            opt_s.param_groups[0]["lr"] = args.phase2_lr * mult
            opt_s.param_groups[1]["lr"] = args.phase2_lr * 1.5 * mult
            opt_s.param_groups[2]["lr"] = args.phase2_lr * 3.0 * mult
            bx, bmask = bx.to(device), bmask.to(device)
            opt_s.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe_p2(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(moe_p2.delta_banks.parameters(), 1.0)
            opt_s.step()
            moe_p2.step_load_balance()
            if next_ev < len(eval_step_targets) and st_idx >= eval_step_targets[next_ev]:
                ev = evaluate_all(moe_p2, eval_sets, device, dtype)
                pt = {"steps": st_idx, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[sync_p2_64x64_oracle     s={st_idx:3d}/384] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                next_ev += 1
        results["methods"]["sync_p2_64x64_oracle"] = {"curve": curve, "final": curve[-1]}

        out_json = out_dir / "staleness_v4_fixed_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STALENESS V4-FIXED RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
