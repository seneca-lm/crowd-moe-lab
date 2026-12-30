"""Track 1A-Clean (Publication-Grade Paired Controls — Post-Astra #001 & #002 Audits).

Eliminates ALL confounds identified in screening + Astra #001/#002 audits:
  1. Precision Purity: Trainable parameters stay in FP32 master precision with `torch.autocast(bf16)`
     (eliminating BF16 sub-ULP rounding & decay-to-1.0 bias, matching Rust `GpuAdamW` semantics!).
     Logs `precision_mode` explicitly and measures `unchanged_nonzero_grad_frac`.
  2. Matched Shrinkage Product (`ηλ`): Sets `muon_wd = base_wd * (adam_lr / muon_lr)` so BOTH
     AdamW and Muon/NorMuon apply identical per-step multiplicative shrinkage `1 - ηλ`.
  3. Disposable Paired Step-1 & Steps 2–8 RMS Calibration Pilot (`wd=0.0`, cloned init, identical
     batches/masks/clipping) + optional ±25% Sync LR Bracket on BOTH finalists so neither optimizer
     is undertuned before delayed evaluation.
  4. 3-Regime Causal Lag Decomposition:
       - `sync`         : fresh checkout (`lag=0`), damping `1.0`
       - `fresh_damped` : fresh checkout (`lag=0`), EXACT scheduled damping `0.5^(sched_lag / half_steps)`!
       - `async`        : delayed checkout (`co = checkout_step`), damping `0.5^(lag / half_steps)`
     Cleanly separates `G_step_size = CE_fresh_damped - CE_sync` from PURE stale-direction penalty
     `G_direction = CE_async - CE_fresh_damped`!
  5. True `cos(stale_packet, fresh_packet)` Replay Probes (outside `train_opt_s` timing!) at
     stratified lag events (`0`, `1-2`, `3-11`, `>=12`) alongside separate `cos(stale, drift)`.
  6. Norm-Matched Outer-Momentum (No NS5) vs Outer-Muon (NS5) vs Inner NorMuon + Outer-Muon:
     both outer directions normalized to identical per-slice `||d||_F`, isolating pure NS5 geometry!
  7. Scheduler Profiles: `stress_31` (`half_steps=12`, `max_lag=31`) AND `rust_v2_8` (`half_steps=3`,
     `max_lag=8`, matching `crowdgpt-v2/crates/cg-proto/src/scheduler.rs`)!
  8. Forced-Specialist Eval on 1B MoE (learned routing vs `null_threshold=-1e9`) separating routing
     gains from expert-weight quality!
  9. Pure `train_opt_s` wall-clock vs `total_wall_s`, unique run subdirectories, full effective config.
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
    outer_muon_step,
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
    p.add_argument("--sched-profile", choices=["stress_31", "rust_v2_8"], default="stress_31")
    p.add_argument("--precision", choices=["fp32_master", "bf16_inplace"], default="fp32_master")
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
    p.add_argument("--outer-beta", type=float, default=0.50)
    p.add_argument("--outer-warmup", type=int, default=4)
    p.add_argument("--half-steps", type=float, default=None, help="Overrides profile default (12.0 stress_31, 3.0 rust_v2_8)")
    p.add_argument("--m-decay", type=float, default=0.5)
    p.add_argument("--match-shrinkage", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--run-lr-bracket", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-fresh-damped", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-outer-arms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--arms-filter", type=str, default="", help="Optional comma-separated subset of arm names to run")
    p.add_argument("--outer-arms-filter", type=str, default="", help="Optional comma-separated subset of outer arm names to run")
    p.add_argument("--run-tag", type=str, default="", help="Unique run subdir tag (auto-generated if empty)")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v18_track1a_paired_clean")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_schedule_for_profile(profile: str, total_rounds: int, seed: int) -> tuple[list[dict[str, Any]], float]:
    """Returns `(schedule_events, default_half_steps)` for `stress_31` or `rust_v2_8`."""
    if profile == "stress_31":
        return build_heterogeneous_schedule(total_rounds, seed=seed), 12.0

    # `rust_v2_8`: TRUE Rust `cg-verify` lag>8 drop & recalibrated work (NO fictitious checkout clamping!)
    g = torch.Generator().manual_seed(seed + 505)
    workers = [
        (0, "fast", 1.0),
        (1, "fast", 1.15),
        (2, "med", 2.0),
        (3, "med", 2.3),
        (4, "slow", 3.5),
        (5, "slow", 4.0),
    ]
    pq: list[tuple[float, int, str, float, int]] = []
    for wid, tier, dur in workers:
        jitter = 0.85 + 0.30 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (dur * jitter, wid, tier, dur, 0))

    events: list[dict[str, Any]] = []
    server_step = 0
    dropped_stale = 0
    while len(events) < total_rounds:
        fin_t, wid, tier, base_dur, co_step = heapq.heappop(pq)
        lag = server_step - co_step
        if lag > 8:
            # Mirror `cg-verify/src/lib.rs`: reject stale lag > 8 submission, worker checks out fresh server_step!
            dropped_stale += 1
            jitter = 0.85 + 0.30 * float(torch.rand((), generator=g).item())
            heapq.heappush(pq, (fin_t + base_dur * jitter, wid, tier, base_dur, server_step))
            continue
        events.append({
            "round": server_step,
            "worker_id": wid,
            "tier": tier,
            "checkout_step": co_step,
            "lag": lag,
            "sim_time": round(fin_t, 2),
            "dropped_stale_so_far": dropped_stale,
        })
        server_step += 1
        jitter = 0.85 + 0.30 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (fin_t + base_dur * jitter, wid, tier, base_dur, server_step))
    return events, 3.0


def _lag_histogram(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    lags = [int(ev["lag"]) for ev in schedule]
    buckets = {"lag_0": 0, "lag_1_2": 0, "lag_3_11": 0, "lag_12p": 0}
    for l in lags:
        if l == 0:
            buckets["lag_0"] += 1
        elif l <= 2:
            buckets["lag_1_2"] += 1
        elif l <= 11:
            buckets["lag_3_11"] += 1
        else:
            buckets["lag_12p"] += 1
    return {
        "max_lag": max(lags) if lags else 0,
        "mean_lag": round(sum(lags) / max(1, len(lags)), 2),
        "dropped_stale_total": int(schedule[-1].get("dropped_stale_so_far", 0)) if schedule else 0,
        "buckets": buckets,
        "checkout_trace": [int(ev["checkout_step"]) for ev in schedule],
    }


def _select_replay_rounds(schedule: list[dict[str, Any]]) -> set[int]:
    """Selects stratified early + late nonzero-checkout probe rounds across lag buckets `0`, `1-2`, `3-11`, `>=12`."""
    chosen: set[int] = set()
    counts = {"0": 0, "1_2": 0, "3_11": 0, "12p": 0}
    late_counts = {"1_2": 0, "3_11": 0, "12p": 0}
    for r_idx, ev in enumerate(schedule):
        lag = int(ev["lag"])
        co = int(ev["checkout_step"])
        bk = "0" if lag == 0 else ("1_2" if lag <= 2 else ("3_11" if lag <= 11 else "12p"))
        if bk == "0" and r_idx > 0 and counts[bk] < 2:
            chosen.add(r_idx)
            counts[bk] += 1
        elif bk != "0" and r_idx >= 6 and counts[bk] < 2:
            chosen.add(r_idx)
            counts[bk] += 1
        # Astra #006: also probe late nonzero checkouts (r>=20, co>0) so checkout isn't initial state!
        if bk != "0" and r_idx >= 20 and co > 0 and late_counts[bk] < 2 and r_idx not in chosen:
            chosen.add(r_idx)
            late_counts[bk] += 1
    if schedule:
        chosen.add(0)
    return chosen


def _cg_verify_norm_ratio_check(
    delta: dict[str, torch.Tensor],
    base_w: dict[str, torch.Tensor],
    max_ratio_limit: float = 0.35,
) -> dict[str, Any]:
    """Mirrors `cg-verify/src/lib.rs:481-501` exact Layer-1 per-tensor norm-ratio check."""
    worst_ratio = 0.0
    worst_key = ""
    worst_router_bias = 0.0
    worst_matrix = 0.0
    n_exceed = 0
    for k, dt in delta.items():
        if k not in base_w:
            continue
        w = base_w[k].float()
        d = dt.float()
        d_norm = float(d.pow(2).sum().sqrt().item())
        w_norm = float(w.pow(2).sum().sqrt().item())
        denom = max(w_norm, math.sqrt(float(w.numel())) * 0.02)
        ratio = d_norm / max(denom, 1e-12)
        limit = max_ratio_limit * (10.0 if k == "engram.table.weight" else 1.0)
        if ratio > worst_ratio:
            worst_ratio = ratio
            worst_key = k
        if "router.bias" in k and ratio > worst_router_bias:
            worst_router_bias = ratio
        if _is_proj_matrix_key(k, dt) and ratio > worst_matrix:
            worst_matrix = ratio
        if ratio > limit:
            n_exceed += 1
    return {
        "worst_ratio": round(worst_ratio, 5),
        "worst_key": worst_key,
        "worst_router_bias_ratio": round(worst_router_bias, 5),
        "worst_matrix_ratio": round(worst_matrix, 5),
        "would_reject_035": n_exceed > 0,
        "n_tensors_exceed_035": n_exceed,
    }


def _is_proj_matrix_key(k: str, t: torch.Tensor) -> bool:
    return t.ndim >= 2 and not any(s in k for s in ("router", "alpha", "norm", "embed", "lm_head", "engram", "mtp", "loop_film"))


def _pooled_cos_and_ratio(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> tuple[float, float, int]:
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    n_active = 0
    for k, ta in a.items():
        if k not in b or not _is_proj_matrix_key(k, ta):
            continue
        fa = ta.float()
        fb = b[k].float()
        s_a = float(fa.pow(2).sum().item())
        s_b = float(fb.pow(2).sum().item())
        if s_a > 1e-16 and s_b > 1e-16:
            dot += float((fa * fb).sum().item())
            na2 += s_a
            nb2 += s_b
            n_active += 1
    if na2 <= 1e-16 or nb2 <= 1e-16:
        return 0.0, 0.0, n_active
    cos = dot / (math.sqrt(na2) * math.sqrt(nb2))
    ratio = math.sqrt(na2) / math.sqrt(nb2)
    return round(cos, 5), round(ratio, 5), n_active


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
        if _is_proj_matrix_key(k, v):
            rms = float(v.float().pow(2).mean().sqrt().item())
            if rms > 1e-12:
                vals.append(rms)
    return round(sum(vals) / max(1, len(vals)), 6)


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 == 1 else 0.5 * (float(s[m - 1]) + float(s[m]))


def _measure_step_rms_map(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> tuple[dict[str, float], int]:
    """Computes `r = ||W_after - W_before||_F / sqrt(numel)` for each actually-updated matrix tensor."""
    rms_map: dict[str, float] = {}
    dropped_zero = 0
    for k, wb in before.items():
        if not _is_proj_matrix_key(k, wb):
            continue
        diff = (after[k].float() - wb.float())
        r = float(diff.pow(2).mean().sqrt().item())
        if r > 1e-12:
            rms_map[k] = r
        else:
            dropped_zero += 1
    return rms_map, dropped_zero


def _compare_rms_maps(rms_a: dict[str, float], rms_m: dict[str, float], family_filter: str | tuple[str, ...] = "") -> dict[str, Any]:
    if isinstance(family_filter, str):
        common = [k for k in rms_a if k in rms_m and (not family_filter or family_filter in k)]
    else:
        common = [k for k in rms_a if k in rms_m and any(f in k for f in family_filter)]
    if not common:
        return {"count": 0, "median_ratio_m_over_a": None, "recommended_lr_mult": None}
    ratios = [rms_m[k] / rms_a[k] for k in common]
    log_diffs = [math.log(rms_a[k] / rms_m[k]) for k in common]
    return {
        "count": len(common),
        "median_adam_rms": round(_median([rms_a[k] for k in common]), 7),
        "median_muon_rms": round(_median([rms_m[k] for k in common]), 7),
        "median_ratio_m_over_a": round(_median(ratios), 4),
        "recommended_lr_mult": round(math.exp(_median(log_diffs)), 4),
    }


def _evaluate_1b_both_modes(moe: CrowdV17DeltaMoE, eval_sets: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Evaluates 1B MoE at (1) learned routing (`null_threshold=0.5`), (2) no-null sigmoid (`-1e9`),
    AND (3) true unit-weight `always_on` (isolates expert weights from sigmoid calibration!)."""
    learned = evaluate_all(moe, eval_sets, device, dtype)
    orig_state = []
    for b in moe.delta_banks.values():
        orig_state.append((b, b.router, b.router.null_threshold, b.cfg.single_expert_gate_mode))
        b.router.null_threshold = -1e9
    try:
        forced_no_null = evaluate_all(moe, eval_sets, device, dtype)
        for b, _, _, _ in orig_state:
            b.cfg.single_expert_gate_mode = "always_on"
        always_on_unit = evaluate_all(moe, eval_sets, device, dtype)
    finally:
        for b, r, thr, gm in orig_state:
            r.null_threshold = thr
            b.cfg.single_expert_gate_mode = gm
    return {"learned": learned, "forced_specialist": forced_no_null, "always_on_unit": always_on_unit}


# ==============================================================================
# PART 1: 1B MoE PAIRED CONTROLS
# ==============================================================================

def _run_1b_moe_paired(args: argparse.Namespace, device: torch.device, compute_dtype: torch.dtype) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    schedule, prof_half = build_schedule_for_profile(args.sched_profile, args.rounds, seed=args.seed)
    half_steps = float(args.half_steps) if args.half_steps is not None else prof_half
    replay_rounds = _select_replay_rounds(schedule)

    cfg = CrowdV17Config()
    anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, compute_dtype, engram_cpu_offload=False)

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
    param_dtype = torch.float32 if args.precision == "fp32_master" else compute_dtype
    moe.delta_banks.to(device=device, dtype=param_dtype)
    for b in moe.delta_banks.values():
        b.alpha.data = b.alpha.data.float()
        b.router.keys.data = b.router.keys.data.float()
        b.router.bias.data = b.router.bias.data.float()
    moe.gradient_checkpointing_enable()
    init_state = _extract_delta_params(moe)
    p_to_name = {p: n for n, p in moe.delta_banks.named_parameters()}
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)

    def _build_opt(
        mode: str,
        cur_adam_lr: float,
        cur_muon_lr: float,
        wd_override: float | None = None,
        matrix_adam_lr: float | None = None,
    ) -> MuonHybridOptimizer:
        base_wd = 0.01 if wd_override is None else wd_override
        mat_lr = (cur_adam_lr if matrix_adam_lr is None else matrix_adam_lr) if mode == "adamw" else cur_muon_lr
        eff_wd = (base_wd * (cur_adam_lr / max(1e-12, mat_lr))) if args.match_shrinkage else base_wd
        groups = build_muon_groups_for_moe(
            moe,
            muon_lr=mat_lr,
            gate_lr=cur_adam_lr * 1.5,
            router_lr=cur_adam_lr * 3.0,
            weight_decay=eff_wd,
            normuon=(mode == "normuon"),
        )
        if mode == "adamw":
            for g in groups:
                g["use_muon"] = False
        return MuonHybridOptimizer(groups)

    def _run_local_steps(
        base_w: dict[str, torch.Tensor],
        mode: str,
        cur_adam_lr: float,
        cur_muon_lr: float,
        batches: list[tuple[torch.LongTensor, torch.Tensor]],
        rng_seed: int,
        carry_in: dict[str, dict[str, Any]] | None,
        save_carry_to: dict[str, dict[str, Any]] | None,
        wd_override: float | None = None,
        matrix_adam_lr: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float, float]:
        _load_delta_params(moe, base_w)
        post_load_w = _extract_delta_params(moe)
        opt = _build_opt(mode, cur_adam_lr, cur_muon_lr, wd_override=wd_override, matrix_adam_lr=matrix_adam_lr)
        if carry_in is not None:
            _load_opt_carry(opt, p_to_name, carry_in, m_decay=args.m_decay)
        torch.manual_seed(rng_seed)
        moe.train()
        unchanged_frac = 0.0
        t_tr0 = time.perf_counter()
        for step_i, (bx, bmask) in enumerate(batches):
            bx, bmask = bx.to(device), bmask.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
            if step_i == 0:
                before_p = [(p, p.detach().clone(), p.grad.detach().clone()) for p in moe.delta_banks.parameters() if p.grad is not None and p.ndim >= 2]
            opt.step()
            if step_i == 0 and before_p:
                tot_nz = 0
                tot_unch = 0
                for p_ref, p_old, g_old in before_p:
                    nz = g_old.abs() > 1e-12
                    c_nz = int(nz.sum().item())
                    if c_nz > 0:
                        tot_nz += c_nz
                        tot_unch += int(((p_ref.detach() == p_old) & nz).sum().item())
                unchanged_frac = tot_unch / max(1, tot_nz)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t_tr0
        if save_carry_to is not None:
            _save_opt_carry(opt, p_to_name, save_carry_to)
        del opt
        after_w = _extract_delta_params(moe)
        delta_clean = {k: (after_w[k] - post_load_w[k]) for k in base_w}
        return delta_clean, post_load_w, train_s, unchanged_frac

    # --- Disposable Step-1 & Steps 2-8 RMS Calibration Pilot (wd=0.0) ---
    print(f"\n=== [1B MoE] Step-1 & Steps 2-8 RMS Calibration Pilot (precision={args.precision}, wd=0.0) ===", flush=True)
    rms_pilot: dict[str, Any] = {}
    step1_maps: dict[str, dict[str, float]] = {}
    steps28_maps: dict[str, dict[str, float]] = {}
    for m_cal in ("adamw", "muon", "normuon"):
        d1, pl1, _, unch1 = _run_local_steps(init_state, m_cal, args.adam_lr, args.muon_lr, round_batches[0][:1], args.seed + 90001, None, None, wd_override=0.0)
        after1 = {k: pl1[k] + d1[k] for k in pl1}
        r1, drop1 = _measure_step_rms_map(pl1, after1)
        step1_maps[m_cal] = r1

        d8, pl8, _, _ = _run_local_steps(init_state, m_cal, args.adam_lr, args.muon_lr, round_batches[0], args.seed + 90001, None, None, wd_override=0.0)
        after8 = {k: pl8[k] + d8[k] for k in pl8}
        r8, drop8 = _measure_step_rms_map(after1, after8)
        steps28_maps[m_cal] = r8
        rms_pilot[m_cal] = {
            "step1_active": len(r1),
            "step1_dropped_zero": drop1,
            "step1_unchanged_nz_grad_frac": round(unch1, 6),
            "steps2_8_active": len(r8),
            "steps2_8_dropped_zero": drop8,
        }
    for m_cal in ("muon", "normuon"):
        rms_pilot[f"{m_cal}_vs_adamw_step1_down"] = _compare_rms_maps(step1_maps["adamw"], step1_maps[m_cal], "down_proj")
        rms_pilot[f"{m_cal}_vs_adamw_steps2_8_down"] = _compare_rms_maps(steps28_maps["adamw"], steps28_maps[m_cal], "down_proj")
        rms_pilot[f"{m_cal}_vs_adamw_steps2_8_up"] = _compare_rms_maps(steps28_maps["adamw"], steps28_maps[m_cal], "up_proj")
        rms_pilot[f"{m_cal}_vs_adamw_steps2_8_gate"] = _compare_rms_maps(steps28_maps["adamw"], steps28_maps[m_cal], "gate_proj")
    print("RMS Pilot Summary:", json.dumps(rms_pilot, indent=2), flush=True)

    def _run_one_regime(
        tag: str,
        mode: str,
        use_carry: bool,
        regime: str,
        outer_mode: str = "exp_sgd",  # exp_sgd | outer_mom_no_ns | outer_muon_ns
        lr_mult: float = 1.0,
        do_replay_probes: bool = False,
        do_forced_eval: bool = True,
    ) -> dict[str, Any]:
        print(f"\n=== Track 1A-Clean (1B MoE, {args.sched_profile}, seed={args.seed}): {tag} ===", flush=True)
        master = {k: v.clone() for k, v in init_state.items()}
        history: dict[int, dict[str, torch.Tensor]] = {0: {k: v.clone() for k, v in master.items()}}
        vel = {k: torch.zeros_like(v) for k, v in master.items()} if outer_mode != "exp_sgd" else None
        carries = {wid: {} for wid in range(6)} if use_carry else None
        scfg = StalenessConfig(method="naive_async" if regime == "sync" else "exp_damp", half_steps=half_steps, outer_lr=args.outer_lr)

        curve = []
        rms_log: list[float] = []
        zero_work_ratios: list[float] = []
        unchanged_samples: list[float] = []
        drift_cos_buckets: dict[str, list[float]] = {"0_2": [], "3_11": [], "12p": []}
        replay_probes: dict[str, list[dict[str, Any]]] = {"0": [], "1_2": [], "3_11": [], "12p": []}
        cg_verify_reject_rounds = 0
        cg_verify_worst_ratio = 0.0
        cg_verify_worst_key = ""
        cg_verify_worst_router_bias = 0.0
        cg_verify_worst_matrix = 0.0
        train_opt_s = 0.0
        t0 = time.perf_counter()
        eval_ckpts = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}

        for r_idx, ev_item in enumerate(schedule):
            wid = int(ev_item["worker_id"])
            sched_lag = int(ev_item["lag"])
            co = r_idx if regime in ("sync", "fresh_damped") else int(ev_item["checkout_step"])
            eff_lag = 0 if regime == "sync" else (sched_lag if regime == "fresh_damped" else (r_idx - co))
            prog = r_idx / max(1, args.rounds)
            decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            # Matrix-only LR bracketing (Post-Astra idea_004!): keep router/alpha LRs & matrix shrinkage (ηλ) fixed!
            cur_adam_lr = args.adam_lr * decay
            cur_matrix_adam_lr = cur_adam_lr * (lr_mult if mode == "adamw" else 1.0)
            cur_muon_lr = args.muon_lr * decay * (lr_mult if mode != "adamw" else 1.0)

            base_w = history[co]
            rng_seed = args.seed + 10000 + r_idx
            carry_snap = None
            if carries is not None and do_replay_probes and regime == "async" and r_idx in replay_rounds:
                carry_snap = {k_c: {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in v_c.items()} for k_c, v_c in carries[wid].items()}

            delta_clean, post_load_w, step_train_s, unch_frac = _run_local_steps(
                base_w, mode, cur_adam_lr, cur_muon_lr, round_batches[r_idx], rng_seed,
                carries[wid] if carries is not None else None,
                carries[wid] if carries is not None else None,
                matrix_adam_lr=cur_matrix_adam_lr,
            )
            train_opt_s += step_train_s

            if r_idx in (0, 15, 31, args.rounds - 1):
                res_sq = sum(float((post_load_w[k] - base_w[k]).pow(2).sum().item()) for k in base_w)
                del_sq = sum(float(delta_clean[k].pow(2).sum().item()) for k in base_w) + 1e-12
                zero_work_ratios.append(round(math.sqrt(res_sq / del_sq), 6))
                unchanged_samples.append(round(unch_frac, 6))
            if r_idx in (0, 1, args.rounds // 2, args.rounds - 1):
                rms_log.append(_matrix_delta_rms(delta_clean))

            # Exact `cg-verify` Layer-1 admission norm-ratio telemetry (Astra #006!)
            ver_chk = _cg_verify_norm_ratio_check(delta_clean, base_w)
            if ver_chk["would_reject_035"]:
                cg_verify_reject_rounds += 1
            if ver_chk["worst_ratio"] > cg_verify_worst_ratio:
                cg_verify_worst_ratio = ver_chk["worst_ratio"]
                cg_verify_worst_key = ver_chk["worst_key"]
            if ver_chk["worst_router_bias_ratio"] > cg_verify_worst_router_bias:
                cg_verify_worst_router_bias = ver_chk["worst_router_bias_ratio"]
            if ver_chk["worst_matrix_ratio"] > cg_verify_worst_matrix:
                cg_verify_worst_matrix = ver_chk["worst_matrix_ratio"]

            # Stratified True `cos(stale_packet, fresh_packet)` Replay Probe (outside train_opt_s!)
            if do_replay_probes and regime == "async" and r_idx in replay_rounds:
                fresh_delta, _, _, _ = _run_local_steps(
                    master, mode, cur_adam_lr, cur_muon_lr, round_batches[r_idx], rng_seed,
                    carry_snap, None,  # does NOT mutate live worker carry!
                    matrix_adam_lr=cur_matrix_adam_lr,
                )
                cos_sf, ratio_sf, n_act = _pooled_cos_and_ratio(delta_clean, fresh_delta)
                rel_err_sf = round(math.sqrt(max(0.0, 1.0 + ratio_sf * ratio_sf - 2.0 * ratio_sf * cos_sf)), 5)
                drift_map = {k: (master[k] - base_w[k]) for k in base_w}
                cos_sd, _, _ = _pooled_cos_and_ratio(delta_clean, drift_map)
                bk = "0" if eff_lag == 0 else ("1_2" if eff_lag <= 2 else ("3_11" if eff_lag <= 11 else "12p"))
                replay_probes[bk].append({
                    "round": r_idx, "checkout_step": co, "lag": eff_lag,
                    "cos_stale_fresh": cos_sf, "norm_ratio_stale_fresh": ratio_sf,
                    "rel_packet_err": rel_err_sf, "cos_stale_drift": cos_sd, "active_mats": n_act,
                })

            # Compute damped packet (explicitly bypassing zero-drift shortcut for `fresh_damped`!)
            w_damp = 1.0 if regime == "sync" else (0.5 ** (float(max(0, eff_lag)) / max(1e-6, half_steps)))
            damped_delta: dict[str, torch.Tensor] = {}
            c_vals = []
            for k, d_t in delta_clean.items():
                if regime == "fresh_damped":
                    damped_delta[k] = d_t.float() * w_damp
                elif regime == "sync":
                    damped_delta[k] = d_t.float()
                else:
                    drift = master[k] - base_w[k]
                    c_t, diag = project_stale_delta(d_t, drift, eff_lag, scfg)
                    damped_delta[k] = c_t
                    if eff_lag > 0 and _is_proj_matrix_key(k, d_t):
                        c_vals.append(diag["cos"])
            if c_vals:
                bkey = "0_2" if eff_lag <= 2 else ("3_11" if eff_lag <= 11 else "12p")
                drift_cos_buckets[bkey].append(sum(c_vals) / len(c_vals))

            # Apply outer step
            t_out0 = time.perf_counter()
            if outer_mode == "exp_sgd":
                for k, c_t in damped_delta.items():
                    master[k].add_(c_t, alpha=args.outer_lr)
            else:
                assert vel is not None
                outer_muon_step(
                    master, vel, damped_delta,
                    outer_lr=args.outer_lr, beta=args.outer_beta,
                    use_outer_muon=(outer_mode == "outer_muon_ns"),
                    norm_match_momentum=True,
                    step_idx=r_idx + 1, warmup_rounds=args.outer_warmup,
                    device=device,
                )
            train_opt_s += time.perf_counter() - t_out0

            step_num = r_idx + 1
            history[step_num] = {k: v.clone() for k, v in master.items()}

            if step_num in eval_ckpts:
                _load_delta_params(moe, master)
                if step_num == args.rounds and do_forced_eval:
                    both = _evaluate_1b_both_modes(moe, eval_sets, device, compute_dtype)
                    ev = both["learned"]
                    ev_forced = both["forced_specialist"]
                    ev_unit = both["always_on_unit"]
                else:
                    ev = evaluate_all(moe, eval_sets, device, compute_dtype)
                    ev_forced = None
                    ev_unit = None
                pt = {
                    "round": step_num,
                    "dom_ce": ev[args.domain]["ce"],
                    "dom_ppl": ev[args.domain]["ppl"],
                    "gen_ce": ev["general"]["ce"],
                    "gen_null_pct": ev["general"]["null_pct"],
                    "train_opt_s": round(train_opt_s, 1),
                    "total_wall_s": round(time.perf_counter() - t0, 1),
                }
                if ev_forced is not None:
                    pt["forced_dom_ce"] = ev_forced[args.domain]["ce"]
                    pt["forced_dom_ppl"] = ev_forced[args.domain]["ppl"]
                    pt["forced_gen_ce"] = ev_forced["general"]["ce"]
                if ev_unit is not None:
                    pt["always_on_unit_dom_ce"] = ev_unit[args.domain]["ce"]
                    pt["always_on_unit_dom_ppl"] = ev_unit[args.domain]["ppl"]
                    pt["always_on_unit_gen_ce"] = ev_unit["general"]["ce"]
                curve.append(pt)
                forced_s = (
                    f" | forced={pt['forced_dom_ppl']} unit={pt['always_on_unit_dom_ppl']}"
                    if (ev_forced and ev_unit)
                    else ""
                )
                print(
                    f"[{tag:30s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                    f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%){forced_s} | train={pt['train_opt_s']}s wall={pt['total_wall_s']}s",
                    flush=True,
                )

        return {
            "curve": curve,
            "final": curve[-1],
            "matrix_delta_rms_samples": rms_log,
            "bf16_zero_work_residual_ratios": zero_work_ratios,
            "unchanged_nonzero_grad_fracs": unchanged_samples,
            "drift_cos_buckets": {bk: {"n": len(vs), "mean": round(sum(vs) / len(vs), 4) if vs else None} for bk, vs in drift_cos_buckets.items()},
            "replay_stale_vs_fresh": replay_probes if do_replay_probes and regime == "async" else None,
            "cg_verify_admission_stats": {
                "would_reject_035_rounds": cg_verify_reject_rounds,
                "total_rounds": len(schedule),
                "worst_ratio": cg_verify_worst_ratio,
                "worst_key": cg_verify_worst_key,
                "worst_router_bias_ratio": cg_verify_worst_router_bias,
                "worst_matrix_ratio": cg_verify_worst_matrix,
            },
        }

    results: dict[str, Any] = {
        "effective_config": {
            "part": "1b_moe", "sched_profile": args.sched_profile, "precision": args.precision,
            "seed": args.seed, "rounds": args.rounds, "local_steps": args.local_steps,
            "adam_lr": args.adam_lr, "muon_lr": args.muon_lr, "match_shrinkage": args.match_shrinkage,
            "outer_lr": args.outer_lr, "outer_beta": args.outer_beta, "outer_warmup": args.outer_warmup,
            "half_steps": half_steps, "m_decay": args.m_decay,
        },
        "lag_stats": _lag_histogram(schedule),
        "rms_calibration_pilot": rms_pilot,
        "lr_bracket": {},
        "arms": {},
        "outer_arms": {},
        "lag_gap_summary": {},
    }

    # Optional ±25% Fresh Sync Matrix-Only LR Bracket (keeps router/alpha & ηλ fixed, with forced/unit eval!)
    if args.run_lr_bracket:
        print("\n=== [1B MoE] ±25% Fresh Sync Matrix-Only LR Bracket (AdamW & Muon) ===", flush=True)
        for m_br in ("adamw", "muon"):
            br_out: dict[str, Any] = {}
            for mult in (0.75, 1.25):
                tag = f"bracket_{m_br}_{mult:.2f}x_sync"
                res_b = _run_one_regime(tag, m_br, False, "sync", lr_mult=mult, do_forced_eval=True)
                br_out[f"{mult:.2f}x"] = {
                    "dom_ce": res_b["final"]["dom_ce"],
                    "dom_ppl": res_b["final"]["dom_ppl"],
                    "gen_ce": res_b["final"]["gen_ce"],
                    "forced_dom_ppl": res_b["final"].get("forced_dom_ppl"),
                    "always_on_unit_dom_ppl": res_b["final"].get("always_on_unit_dom_ppl"),
                }
            results["lr_bracket"][m_br] = br_out

    arm_specs = [
        ("adamw_fresh", "adamw", False),
        ("adamw_carried", "adamw", True),
        ("muon_fresh", "muon", False),
        ("normuon_fresh", "normuon", False),
        ("muon_carried", "muon", True),
        ("normuon_carried", "normuon", True),
    ]
    if args.arms_filter:
        allow = {s.strip() for s in args.arms_filter.split(",") if s.strip()}
        arm_specs = [x for x in arm_specs if x[0] in allow]

    regimes = ("sync", "fresh_damped", "async") if args.include_fresh_damped else ("sync", "async")
    for arm_name, mode, use_carry in arm_specs:
        arm_pair: dict[str, Any] = {}
        for reg in regimes:
            arm_pair[reg] = _run_one_regime(
                f"{arm_name}_{reg}", mode, use_carry, reg,
                do_replay_probes=(reg == "async" and arm_name in ("adamw_fresh", "muon_fresh", "normuon_fresh", "normuon_carried")),
            )
        results["arms"][arm_name] = arm_pair
        sync_ce = arm_pair["sync"]["final"]["dom_ce"]
        async_ce = arm_pair["async"]["final"]["dom_ce"]
        summary_entry: dict[str, Any] = {
            "sync_ce": sync_ce, "sync_ppl": arm_pair["sync"]["final"]["dom_ppl"],
            "async_ce": async_ce, "async_ppl": arm_pair["async"]["final"]["dom_ppl"],
            "G_total_nat": round(async_ce - sync_ce, 5),
            "sync_forced_ppl": arm_pair["sync"]["final"].get("forced_dom_ppl"),
            "async_forced_ppl": arm_pair["async"]["final"].get("forced_dom_ppl"),
            "sync_train_s": arm_pair["sync"]["final"]["train_opt_s"],
            "async_train_s": arm_pair["async"]["final"]["train_opt_s"],
        }
        if "fresh_damped" in arm_pair:
            fd_ce = arm_pair["fresh_damped"]["final"]["dom_ce"]
            summary_entry["fresh_damped_ce"] = fd_ce
            summary_entry["fresh_damped_ppl"] = arm_pair["fresh_damped"]["final"]["dom_ppl"]
            summary_entry["G_step_size_nat"] = round(fd_ce - sync_ce, 5)
            summary_entry["G_direction_nat"] = round(async_ce - fd_ce, 5)
        results["lag_gap_summary"][arm_name] = summary_entry
        print(f">>> SUMMARY [1B {arm_name}] {json.dumps(summary_entry)}", flush=True)

    if args.include_outer_arms:
        outer_specs = [
            ("sync_adamw_fresh_outer_mom_no_ns", "adamw", False, "sync", "outer_mom_no_ns"),
            ("sync_adamw_fresh_outer_muon_ns", "adamw", False, "sync", "outer_muon_ns"),
            ("adamw_fresh_outer_mom_no_ns", "adamw", False, "async", "outer_mom_no_ns"),
            ("adamw_fresh_outer_muon_ns", "adamw", False, "async", "outer_muon_ns"),
            ("muon_fresh_outer_mom_no_ns", "muon", False, "async", "outer_mom_no_ns"),
            ("muon_fresh_outer_muon_ns", "muon", False, "async", "outer_muon_ns"),
            ("normuon_fresh_outer_mom_no_ns", "normuon", False, "async", "outer_mom_no_ns"),
            ("normuon_carried_outer_mom_no_ns", "normuon", True, "async", "outer_mom_no_ns"),
            ("normuon_carried_outer_muon_ns", "normuon", True, "async", "outer_muon_ns"),
        ]
        if args.outer_arms_filter:
            allow_o = {s.strip() for s in args.outer_arms_filter.split(",") if s.strip()}
            outer_specs = [x for x in outer_specs if x[0] in allow_o]
        for o_name, mode, use_carry, regime, o_mode in outer_specs:
            results["outer_arms"][o_name] = _run_one_regime(o_name, mode, use_carry, regime, outer_mode=o_mode)

    if "adamw_fresh" in results["lag_gap_summary"] and "muon_fresh" in results["lag_gap_summary"]:
        af = results["lag_gap_summary"]["adamw_fresh"]
        mf = results["lag_gap_summary"]["muon_fresh"]
        dg: dict[str, Any] = {"muon_fresh_vs_adamw_fresh_dG_total": round(mf["G_total_nat"] - af["G_total_nat"], 5)}
        if "G_direction_nat" in af:
            dg["muon_fresh_vs_adamw_fresh_dG_direction"] = round(mf["G_direction_nat"] - af["G_direction_nat"], 5)
        if "adamw_carried" in results["lag_gap_summary"]:
            ac = results["lag_gap_summary"]["adamw_carried"]
            for cand in ("muon_carried", "normuon_carried"):
                if cand in results["lag_gap_summary"]:
                    cc = results["lag_gap_summary"][cand]
                    dg[f"{cand}_vs_adamw_carried_dG_total"] = round(cc["G_total_nat"] - ac["G_total_nat"], 5)
                    if "G_direction_nat" in ac:
                        dg[f"{cand}_vs_adamw_carried_dG_direction"] = round(cc["G_direction_nat"] - ac["G_direction_nat"], 5)
        results["delta_G"] = dg
        print("\n=== FINAL ΔG TABLE (1B MoE) ===", json.dumps(dg, indent=2), flush=True)
    return results


# ==============================================================================
# PART 2: 85M DENSE PAIRED CONTROLS
# ==============================================================================

def _run_85m_dense_paired(args: argparse.Namespace, device: torch.device, compute_dtype: torch.dtype) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    n_rounds = args.rounds
    schedule, prof_half = build_schedule_for_profile(args.sched_profile, n_rounds, seed=args.seed)
    half_steps = float(args.half_steps) if args.half_steps is not None else prof_half
    replay_rounds = _select_replay_rounds(schedule)

    cfg = CrowdV17Config(
        vocab_size=65536, hidden_size=512, intermediate_size=1408,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64,
        num_entry_layers=3, num_core_layers=4, num_exit_layers=3,
        num_loops=2, max_loops=3, deltanet_full_every=4,
        engram_buckets=65537, engram_dim=256, engram_layer=2,
    )
    torch.manual_seed(args.seed + 1000)
    param_dtype = torch.float32 if args.precision == "fp32_master" else compute_dtype
    model = CrowdV17Anchor(cfg).to(device=device, dtype=param_dtype)
    model.set_engram_cpu_offload(False)
    init_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Track 1A-Clean Part 2: Deconfounded Dense {n_params/1e6:.1f}M ({n_rounds}r, {args.sched_profile}, {args.precision}, seed={args.seed}) ===", flush=True)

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
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)

    def _load_full(st: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in st.items():
                if k in sd:
                    sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))

    def _ext_full() -> dict[str, torch.Tensor]:
        return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    def _build_dense_opt(mode: str, mult: float, lr_mult: float = 1.0, wd_override: float | None = None) -> MuonHybridOptimizer:
        base_wd = 0.05 if wd_override is None else wd_override
        # Matrix-only LR bracketing (Post-Astra idea_004!): non-matrix Adam groups & matrix ηλ stay CONSTANT!
        base_adam_lr = args.dense_adam_lr * mult
        mat_lr = (base_adam_lr * lr_mult) if mode == "adamw" else (args.dense_muon_lr * mult * lr_mult)
        eff_mat_wd = (base_wd * (base_adam_lr / max(1e-12, mat_lr))) if args.match_shrinkage else base_wd
        groups = build_muon_groups_for_dense(
            model,
            muon_lr=mat_lr,
            adam_lr=base_adam_lr,
            engram_lr=args.engram_lr * mult,
            weight_decay=base_wd,
            normuon=(mode == "normuon"),
        )
        for g in groups:
            if g.get("name") == "muon_2d":
                g["weight_decay"] = eff_mat_wd
            if mode == "adamw":
                g["use_muon"] = False
        return MuonHybridOptimizer(groups)

    def _run_dense_local(
        base_w: dict[str, torch.Tensor],
        mode: str,
        mult: float,
        batches: list[torch.LongTensor],
        rng_seed: int,
        lr_mult: float = 1.0,
        wd_override: float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float, float]:
        _load_full(base_w)
        post_load_w = _ext_full()
        opt = _build_dense_opt(mode, mult, lr_mult=lr_mult, wd_override=wd_override)
        torch.manual_seed(rng_seed)
        model.train()
        unchanged_frac = 0.0
        t_tr0 = time.perf_counter()
        for step_i, bx in enumerate(batches):
            bx = bx.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out = model(bx, labels=bx, return_logits=False, run_mtp=False)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if step_i == 0:
                before_p = [(p, p.detach().clone(), p.grad.detach().clone()) for n, p in model.named_parameters() if p.grad is not None and _is_proj_matrix_key(n, p)]
            opt.step()
            if step_i == 0 and before_p:
                tot_nz = 0
                tot_unch = 0
                for p_ref, p_old, g_old in before_p:
                    nz = g_old.abs() > 1e-12
                    c_nz = int(nz.sum().item())
                    if c_nz > 0:
                        tot_nz += c_nz
                        tot_unch += int(((p_ref.detach() == p_old) & nz).sum().item())
                unchanged_frac = tot_unch / max(1, tot_nz)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_s = time.perf_counter() - t_tr0
        del opt
        after_w = _ext_full()
        delta_clean = {k: (after_w[k] - post_load_w[k]) for k in base_w}
        return delta_clean, post_load_w, train_s, unchanged_frac

    # --- Disposable Step-1 & Steps 2-8 RMS Calibration Pilot (wd=0.0, peak LR mult=1.0) ---
    print(f"\n=== [85M Dense] Step-1 & Steps 2-8 RMS Calibration Pilot (precision={args.precision}, wd=0.0) ===", flush=True)
    rms_pilot: dict[str, Any] = {}
    s1_maps: dict[str, dict[str, float]] = {}
    s28_maps: dict[str, dict[str, float]] = {}
    for m_cal in ("adamw", "muon", "normuon"):
        d1, pl1, _, unch1 = _run_dense_local(init_state, m_cal, 1.0, round_batches[0][:1], args.seed + 91001, wd_override=0.0)
        a1 = {k: pl1[k] + d1[k] for k in pl1}
        r1, drop1 = _measure_step_rms_map(pl1, a1)
        s1_maps[m_cal] = r1

        d8, pl8, _, _ = _run_dense_local(init_state, m_cal, 1.0, round_batches[0], args.seed + 91001, wd_override=0.0)
        a8 = {k: pl8[k] + d8[k] for k in pl8}
        r8, drop8 = _measure_step_rms_map(a1, a8)
        s28_maps[m_cal] = r8
        rms_pilot[m_cal] = {
            "step1_active": len(r1), "step1_dropped_zero": drop1,
            "step1_unchanged_nz_grad_frac": round(unch1, 6),
            "steps2_8_active": len(r8), "steps2_8_dropped_zero": drop8,
        }
    for m_cal in ("muon", "normuon"):
        rms_pilot[f"{m_cal}_vs_adamw_step1_all"] = _compare_rms_maps(s1_maps["adamw"], s1_maps[m_cal], "")
        rms_pilot[f"{m_cal}_vs_adamw_step1_attn"] = _compare_rms_maps(s1_maps["adamw"], s1_maps[m_cal], ("q_proj", "k_proj", "v_proj", "o_proj", "deltanet."))
        rms_pilot[f"{m_cal}_vs_adamw_step1_mlp"] = _compare_rms_maps(s1_maps["adamw"], s1_maps[m_cal], ("gate_proj", "up_proj", "down_proj"))
        rms_pilot[f"{m_cal}_vs_adamw_steps2_8_all"] = _compare_rms_maps(s28_maps["adamw"], s28_maps[m_cal], "")
    print("Dense RMS Pilot Summary:", json.dumps(rms_pilot, indent=2), flush=True)

    def _run_dense_regime(
        tag: str,
        mode: str,
        regime: str,
        outer_mode: str = "exp_sgd",  # exp_sgd | outer_mom_no_ns | outer_muon_ns
        lr_mult: float = 1.0,
        do_replay_probes: bool = False,
    ) -> dict[str, Any]:
        print(f"\n--- {tag} ---", flush=True)
        master = {k: v.clone() for k, v in init_state.items()}
        history = {0: {k: v.clone() for k, v in master.items()}}
        vel = {k: torch.zeros_like(v) for k, v in master.items()} if outer_mode != "exp_sgd" else None
        scfg = StalenessConfig(method="naive_async" if regime == "sync" else "exp_damp", half_steps=half_steps, outer_lr=args.outer_lr)
        t0 = time.perf_counter()
        train_opt_s = 0.0
        curve = []
        rms_log = []
        replay_probes: dict[str, list[dict[str, Any]]] = {"0": [], "1_2": [], "3_11": [], "12p": []}
        cg_verify_reject_rounds = 0
        cg_verify_worst_ratio = 0.0
        cg_verify_worst_key = ""
        cg_verify_worst_matrix = 0.0
        eval_ckpts = {n_rounds // 2, n_rounds}

        for r_idx, ev_item in enumerate(schedule):
            sched_lag = int(ev_item["lag"])
            co = r_idx if regime in ("sync", "fresh_damped") else int(ev_item["checkout_step"])
            eff_lag = 0 if regime == "sync" else (sched_lag if regime == "fresh_damped" else (r_idx - co))
            base_w = history[co]
            prog = r_idx / float(n_rounds)
            mult = min(1.0, (r_idx + 1) / 6.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            rng_seed = args.seed + 20000 + r_idx

            delta_clean, _, step_train_s, _ = _run_dense_local(base_w, mode, mult, round_batches[r_idx], rng_seed, lr_mult=lr_mult)
            train_opt_s += step_train_s
            if r_idx in (0, 5, n_rounds - 1):
                rms_log.append(_matrix_delta_rms(delta_clean))

            ver_chk = _cg_verify_norm_ratio_check(delta_clean, base_w)
            if ver_chk["would_reject_035"]:
                cg_verify_reject_rounds += 1
            if ver_chk["worst_ratio"] > cg_verify_worst_ratio:
                cg_verify_worst_ratio = ver_chk["worst_ratio"]
                cg_verify_worst_key = ver_chk["worst_key"]
            if ver_chk["worst_matrix_ratio"] > cg_verify_worst_matrix:
                cg_verify_worst_matrix = ver_chk["worst_matrix_ratio"]

            if do_replay_probes and regime == "async" and r_idx in replay_rounds:
                fresh_delta, _, _, _ = _run_dense_local(master, mode, mult, round_batches[r_idx], rng_seed, lr_mult=lr_mult)
                cos_sf, ratio_sf, n_act = _pooled_cos_and_ratio(delta_clean, fresh_delta)
                rel_err_sf = round(math.sqrt(max(0.0, 1.0 + ratio_sf * ratio_sf - 2.0 * ratio_sf * cos_sf)), 5)
                drift_map = {k: (master[k] - base_w[k]) for k in base_w}
                cos_sd, _, _ = _pooled_cos_and_ratio(delta_clean, drift_map)
                bk = "0" if eff_lag == 0 else ("1_2" if eff_lag <= 2 else ("3_11" if eff_lag <= 11 else "12p"))
                replay_probes[bk].append({
                    "round": r_idx, "checkout_step": co, "lag": eff_lag,
                    "cos_stale_fresh": cos_sf, "norm_ratio_stale_fresh": ratio_sf,
                    "rel_packet_err": rel_err_sf, "cos_stale_drift": cos_sd, "active_mats": n_act,
                })

            w_damp = 1.0 if regime == "sync" else (0.5 ** (float(max(0, eff_lag)) / max(1e-6, half_steps)))
            damped_delta: dict[str, torch.Tensor] = {}
            for k, d_t in delta_clean.items():
                if regime == "fresh_damped":
                    damped_delta[k] = d_t.float() * w_damp
                elif regime == "sync":
                    damped_delta[k] = d_t.float()
                else:
                    drift = master[k] - base_w[k]
                    c_t, _ = project_stale_delta(d_t, drift, eff_lag, scfg)
                    damped_delta[k] = c_t

            t_out0 = time.perf_counter()
            if outer_mode == "exp_sgd":
                for k, c_t in damped_delta.items():
                    master[k].add_(c_t, alpha=args.outer_lr)
            else:
                assert vel is not None
                outer_muon_step(
                    master, vel, damped_delta,
                    outer_lr=args.outer_lr, beta=args.outer_beta,
                    use_outer_muon=(outer_mode == "outer_muon_ns"),
                    norm_match_momentum=True,
                    step_idx=r_idx + 1, warmup_rounds=args.outer_warmup,
                    device=device,
                )
            train_opt_s += time.perf_counter() - t_out0

            step_num = r_idx + 1
            history[step_num] = {k: v.clone() for k, v in master.items()}

            if step_num in eval_ckpts:
                _load_full(master)
                ev = evaluate_all(model, eval_sets, device, compute_dtype)
                pt = {
                    "round": step_num,
                    "gen_ce": ev["general"]["ce"],
                    "gen_ppl": ev["general"]["ppl"],
                    "code_ce": ev["code"]["ce"],
                    "code_ppl": ev["code"]["ppl"],
                    "train_opt_s": round(train_opt_s, 1),
                    "total_wall_s": round(time.perf_counter() - t0, 1),
                }
                curve.append(pt)
                print(
                    f"[{tag:34s} r={step_num:2d}/{n_rounds}] gen: CE={pt['gen_ce']:.4f} (PPL {pt['gen_ppl']}) | "
                    f"code: CE={pt['code_ce']:.4f} (PPL {pt['code_ppl']}) | train={pt['train_opt_s']}s wall={pt['total_wall_s']}s",
                    flush=True,
                )

        return {
            "curve": curve,
            "final": curve[-1],
            "matrix_delta_rms_samples": rms_log,
            "replay_stale_vs_fresh": replay_probes if do_replay_probes and regime == "async" else None,
            "cg_verify_admission_stats": {
                "would_reject_035_rounds": cg_verify_reject_rounds,
                "total_rounds": len(schedule),
                "worst_ratio": cg_verify_worst_ratio,
                "worst_key": cg_verify_worst_key,
                "worst_matrix_ratio": cg_verify_worst_matrix,
            },
        }

    results: dict[str, Any] = {
        "effective_config": {
            "part": "85m_dense", "params_m": round(n_params / 1e6, 2),
            "sched_profile": args.sched_profile, "precision": args.precision,
            "seed": args.seed, "rounds": n_rounds, "local_steps": args.local_steps,
            "dense_adam_lr": args.dense_adam_lr, "dense_muon_lr": args.dense_muon_lr,
            "engram_lr": args.engram_lr, "match_shrinkage": args.match_shrinkage,
            "outer_lr": args.outer_lr, "outer_beta": args.outer_beta, "outer_warmup": args.outer_warmup,
            "half_steps": half_steps,
        },
        "lag_stats": _lag_histogram(schedule),
        "rms_calibration_pilot": rms_pilot,
        "lr_bracket": {},
        "arms": {},
        "outer_arms": {},
        "lag_gap_summary": {},
    }

    if args.run_lr_bracket:
        print("\n=== [85M Dense] ±25% Fresh Sync LR Bracket (Grouped AdamW & Muon) ===", flush=True)
        for m_br in ("adamw", "muon"):
            br_out: dict[str, Any] = {}
            for mult in (0.75, 1.25):
                tag = f"dense_bracket_{m_br}_{mult:.2f}x_sync"
                res_b = _run_dense_regime(tag, m_br, "sync", lr_mult=mult)
                br_out[f"{mult:.2f}x"] = {"gen_ce": res_b["final"]["gen_ce"], "code_ce": res_b["final"]["code_ce"]}
            results["lr_bracket"][m_br] = br_out

    arms = [
        ("grouped_adamw", "adamw"),
        ("muon_hybrid", "muon"),
        ("normuon_hybrid", "normuon"),
    ]
    if args.arms_filter:
        allow = {s.strip() for s in args.arms_filter.split(",") if s.strip()}
        arms = [x for x in arms if x[0] in allow]

    regimes = ("sync", "fresh_damped", "async") if args.include_fresh_damped else ("sync", "async")
    for arm_name, mode in arms:
        arm_pair: dict[str, Any] = {}
        for reg in regimes:
            arm_pair[reg] = _run_dense_regime(
                f"dense_{arm_name}_{reg}", mode, reg,
                do_replay_probes=(reg == "async"),
            )
        results["arms"][arm_name] = arm_pair
        sg, ag = arm_pair["sync"]["final"]["gen_ce"], arm_pair["async"]["final"]["gen_ce"]
        sc, ac = arm_pair["sync"]["final"]["code_ce"], arm_pair["async"]["final"]["code_ce"]
        entry: dict[str, Any] = {
            "sync_gen_ce": sg, "async_gen_ce": ag, "G_gen_total": round(ag - sg, 5),
            "sync_code_ce": sc, "async_code_ce": ac, "G_code_total": round(ac - sc, 5),
            "sync_train_s": arm_pair["sync"]["final"]["train_opt_s"],
            "async_train_s": arm_pair["async"]["final"]["train_opt_s"],
        }
        if "fresh_damped" in arm_pair:
            fg = arm_pair["fresh_damped"]["final"]["gen_ce"]
            fc = arm_pair["fresh_damped"]["final"]["code_ce"]
            entry["fresh_damped_gen_ce"] = fg
            entry["fresh_damped_code_ce"] = fc
            entry["G_gen_step_size"] = round(fg - sg, 5)
            entry["G_gen_direction"] = round(ag - fg, 5)
            entry["G_code_step_size"] = round(fc - sc, 5)
            entry["G_code_direction"] = round(ac - fc, 5)
        results["lag_gap_summary"][arm_name] = entry
        print(f">>> SUMMARY [dense_{arm_name}] {json.dumps(entry)}", flush=True)

    if args.include_outer_arms:
        outer_specs = [
            ("dense_sync_grouped_adamw_outer_mom_no_ns", "adamw", "sync", "outer_mom_no_ns"),
            ("dense_sync_grouped_adamw_outer_muon_ns", "adamw", "sync", "outer_muon_ns"),
            ("dense_grouped_adamw_outer_mom_no_ns", "adamw", "async", "outer_mom_no_ns"),
            ("dense_grouped_adamw_outer_muon_ns", "adamw", "async", "outer_muon_ns"),
            ("dense_normuon_outer_mom_no_ns", "normuon", "async", "outer_mom_no_ns"),
            ("dense_normuon_outer_muon_ns", "normuon", "async", "outer_muon_ns"),
        ]
        if args.outer_arms_filter:
            allow_o = {s.strip() for s in args.outer_arms_filter.split(",") if s.strip()}
            outer_specs = [x for x in outer_specs if x[0] in allow_o]
        for o_name, mode, reg, o_mode in outer_specs:
            results["outer_arms"][o_name] = _run_dense_regime(o_name, mode, reg, outer_mode=o_mode)

    if "grouped_adamw" in results["lag_gap_summary"]:
        ga = results["lag_gap_summary"]["grouped_adamw"]
        dg = {}
        for cand in ("muon_hybrid", "normuon_hybrid"):
            if cand in results["lag_gap_summary"]:
                cc = results["lag_gap_summary"][cand]
                dg[f"{cand}_dG_gen_total"] = round(cc["G_gen_total"] - ga["G_gen_total"], 5)
                dg[f"{cand}_dG_code_total"] = round(cc["G_code_total"] - ga["G_code_total"], 5)
                if "G_gen_direction" in ga:
                    dg[f"{cand}_dG_gen_direction"] = round(cc["G_gen_direction"] - ga["G_gen_direction"], 5)
                    dg[f"{cand}_dG_code_direction"] = round(cc["G_code_direction"] - ga["G_code_direction"], 5)
        results["delta_G"] = dg
        print("\n=== FINAL ΔG TABLE (85M Dense Deconfounded) ===", json.dumps(dg, indent=2), flush=True)
    return results


def main() -> None:
    args = parse_args()
    tag = args.run_tag.strip() or f"{args.part}_{args.sched_profile}_{args.precision}_r{args.rounds}_s{args.seed}"
    run_dir = Path(args.out_dir) / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    with lock_ctx:
        if args.part == "1b_moe":
            res = _run_1b_moe_paired(args, device, compute_dtype)
        else:
            res = _run_85m_dense_paired(args, device, compute_dtype)

    out_p = run_dir / "results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== SAVED TRACK 1A-CLEAN RESULTS TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
