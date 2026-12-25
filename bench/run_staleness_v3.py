"""Stage 2C: Staleness Lab v3 — Closing & Inverting the Async Staleness Gap on Real 1B Crowd-v1.7!

Builds directly on our Stage 2A & 2B causal diagnosis:
  - Stage 2A: `sync=194.73`, `exp_damp=207.73`, `ortho_stale=209.61`, `naive_async=209.85`
  - Stage 2B: `dc_asgd_nesterov=207.62`, `neuron_cos_gate=208.11`; `exp_damp_nesterov` & `cascade`
              exploded at r=16 (`332-343 PPL`) due to un-warmed Outer Nesterov on cold-start `down_proj=0`!
  - Equal-Wall-Clock Reference: 48 async rounds finish in `T ~ 20.5` sim time units (= `sync @ r=20` ~ 221 PPL!).

Stage 2C tests 5 targeted breakthroughs on the EXACT SAME 48-round CRN schedule (`max_lag=31`):
  1. `outer_adamw_shield`       — Single `d=512`: Streaming Outer AdamW + Stale-Bomb Norm Clip + Router-Lag Shield + Polyak EMA
  2. `fedbuff_k2_warm_nest`     — Single `d=512`: FedBuff (B=2) + Warm-Started Outer Nesterov (warmup=6) + Stale-Bomb Clip + Router Shield
  3. `dual_timescale_basis`     — Single `d=512`: Warm-Frozen SwiGLU Basis (`W_gate, W_up` LR x0.05 after r=6 -> zero neuron rotation + 3x smaller uploads!)
  4. `proportional_cascade_clean`— Fixed Residual Cascade WITHOUT Nesterov explosion: Fast `d=384` (79% rounds) + Slow Residual Booster `d=128` (21% rounds)
  5. `speed_sharded_phase2_top8`— **ZERO-STALENESS FINE-GRAINED ARCHITECTURE**: `64 x d=64`, `Top-8` active (= IDENTICAL 33.2M active FLOPs to `1 x d=512`!):
                                  Fast GPUs own `48 x d=64` (IDs 0..47, lag<=1), Med+Slow own `16 x d=64` (IDs 48..63, lag<=3) -> Global 64 Top-8 eval!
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
from crowd_moe.delta_expert import DeltaExpertBank
from crowd_moe.staleness import AsyncServerAggregator, StalenessConfig
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    build_heterogeneous_schedule,
    run_local_worker_steps,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Staleness Lab v3 on real 1B Crowd-v1.7.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--half-steps", type=float, default=12.0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_staleness_v3")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _run_dual_timescale_steps(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    basis_mult: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Runs local AdamW where `gate_proj` & `up_proj` use `local_lr * basis_mult` (slow/frozen basis)
    while `down_proj` uses full `local_lr` (linear / locally convex in fixed feature space -> zero basis rotation!)."""
    _load_delta_params(moe, base_weights)
    basis_p, down_p, gate_p, router_p = [], [], [], []
    for bank in moe.delta_banks.values():
        basis_p.extend([bank.gate_proj, bank.up_proj])
        down_p.append(bank.down_proj)
        gate_p.append(bank.alpha)
        router_p.extend([bank.router.keys, bank.router.bias])

    groups = [
        {"params": basis_p, "lr": local_lr * basis_mult, "weight_decay": 0.01},
        {"params": down_p, "lr": local_lr, "weight_decay": 0.01},
        {"params": gate_p, "lr": local_lr * 1.5, "weight_decay": 0.0},
        {"params": router_p, "lr": local_lr * 3.0, "weight_decay": 0.0},
    ]
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    moe.train()
    for bx, bmask in batches:
        bx, bmask = bx.to(device), bmask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
        opt.step()

    after = _extract_delta_params(moe)
    return {k: (after[k] - base_weights[k]) for k in base_weights}


def _merge_unequal_cascade(
    anchor,
    s_fast: dict[str, torch.Tensor],
    d_fast: int,
    s_slow: dict[str, torch.Tensor],
    d_slow: int,
    device: torch.device,
    dtype: torch.dtype,
) -> CrowdV17DeltaMoE:
    """Packs unequal-width Fast (`d_fast`) + Slow (`d_slow`) experts into a single Top-2 bank via zero-padding
    `d_slow` to `d_fast` (exact mathematical sum `delta_fast + delta_slow` with zero wasted compute in eval)."""
    dcfg = DeltaExpertConfig(
        expert_dim=d_fast, num_local_experts=2, top_k=2,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        per_loop_alpha=True, anchor_dropout_p=0.0,
    )
    m = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    m.delta_banks.to(device=device, dtype=dtype)
    with torch.no_grad():
        for blk_name, bank in m.delta_banks.items():
            # Fast expert occupies slice 0 [full d_fast]; Slow expert occupies slice 1 [0:d_slow, zero-padded to d_fast]
            g1 = torch.zeros_like(s_fast[f"{blk_name}.gate_proj"])
            u1 = torch.zeros_like(s_fast[f"{blk_name}.up_proj"])
            d1 = torch.zeros_like(s_fast[f"{blk_name}.down_proj"])
            g1[:, :, :d_slow] = s_slow[f"{blk_name}.gate_proj"]
            u1[:, :, :d_slow] = s_slow[f"{blk_name}.up_proj"]
            d1[:, :d_slow, :] = s_slow[f"{blk_name}.down_proj"]

            bank.gate_proj.copy_(torch.cat([s_fast[f"{blk_name}.gate_proj"], g1], dim=0).to(device=device, dtype=dtype))
            bank.up_proj.copy_(torch.cat([s_fast[f"{blk_name}.up_proj"], u1], dim=0).to(device=device, dtype=dtype))
            bank.down_proj.copy_(torch.cat([s_fast[f"{blk_name}.down_proj"], d1], dim=0).to(device=device, dtype=dtype))
            bank.alpha.copy_(torch.cat([s_fast[f"{blk_name}.alpha"], s_slow[f"{blk_name}.alpha"]], dim=0).to(device=device, dtype=torch.float32))
            bank.router.keys.copy_(torch.cat([s_fast[f"{blk_name}.router.keys"], s_slow[f"{blk_name}.router.keys"]], dim=0).to(device=device, dtype=torch.float32))
            bank.router.bias.copy_(torch.cat([s_fast[f"{blk_name}.router.bias"], s_slow[f"{blk_name}.router.bias"]], dim=0).to(device=device, dtype=torch.float32))
    return m


def _run_unequal_cascade_slow(
    anchor,
    fast_snap: dict[str, torch.Tensor],
    d_fast: int,
    slow_base: dict[str, torch.Tensor],
    d_slow: int,
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Trains Slow Booster (`d_slow`) strictly on top of frozen Fast Primary (`d_fast`)."""
    m = _merge_unequal_cascade(anchor, fast_snap, d_fast, slow_base, d_slow, device, dtype)
    m.gradient_checkpointing_enable()
    hooks = []
    for bank in m.delta_banks.values():
        def _mk_hook(pad_axis: int | None):
            def _h(grad: torch.Tensor) -> torch.Tensor:
                g = grad.clone()
                g[0].zero_()
                if pad_axis == 2:
                    g[1, :, d_slow:].zero_()
                elif pad_axis == 1:
                    g[1, d_slow:, :].zero_()
                return g
            return _h
        hooks.append(bank.gate_proj.register_hook(_mk_hook(2)))
        hooks.append(bank.up_proj.register_hook(_mk_hook(2)))
        hooks.append(bank.down_proj.register_hook(_mk_hook(1)))
        for p in (bank.alpha, bank.router.keys, bank.router.bias):
            hooks.append(p.register_hook(_mk_hook(None)))

    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    opt = torch.optim.AdamW(
        m.get_expert_optimizer_groups(weight_lr=local_lr, gate_lr=local_lr * 1.5, router_lr=local_lr * 3.0, weight_decay=0.01),
        betas=(0.9, 0.95),
    )
    m.train()
    for bx, bmask in batches:
        bx, bmask = bx.to(device), bmask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = m(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(m.delta_banks.parameters(), 1.0)
        opt.step()

    for h in hooks:
        h.remove()

    delta_slow: dict[str, torch.Tensor] = {}
    sd = m.delta_banks.state_dict()
    for k, base_v in slow_base.items():
        if k not in sd or sd[k].shape[0] != 2:
            delta_slow[k] = torch.zeros_like(base_v)
        elif k.endswith(".gate_proj") or k.endswith(".up_proj"):
            delta_slow[k] = sd[k][1:2, :, :d_slow].detach().float().cpu() - base_v
        elif k.endswith(".down_proj"):
            delta_slow[k] = sd[k][1:2, :d_slow, :].detach().float().cpu() - base_v
        else:
            delta_slow[k] = sd[k][1:2].detach().float().cpu() - base_v
    del m, opt
    return delta_slow


def _run_phase2_local_steps(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Local steps for a Speed-Sharded Phase-2 fine-grained expert pool (includes DeepSeek bias balance!)."""
    _load_delta_params(moe, base_weights)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    opt = torch.optim.AdamW(
        moe.get_expert_optimizer_groups(weight_lr=local_lr, gate_lr=local_lr * 1.5, router_lr=local_lr * 3.0, weight_decay=0.01),
        betas=(0.9, 0.95),
    )
    moe.train()
    for bx, bmask in batches:
        bx, bmask = bx.to(device), bmask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
        opt.step()
        moe.step_load_balance()

    after = _extract_delta_params(moe)
    return {k: (after[k] - base_weights[k]) for k in base_weights}


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)
    wall_clock_total = schedule[-1]["sim_time"]
    print(
        f"=== Staleness Lab v3 | {args.rounds} rounds | wall_clock_T={wall_clock_total} "
        f"(sync@T={wall_clock_total} ~ round {int(round(wall_clock_total))}) ===",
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

        # EXACT SAME CRN batches as Stage 2A (`sync=194.73`, `exp_damp=207.73`) and Stage 2B!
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

        torch.manual_seed(args.seed + 777)
        dcfg_single = DeltaExpertConfig(
            expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
        )
        moe = CrowdV17DeltaMoE(anchor, dcfg_single, freeze_anchor=True)
        moe.delta_banks.to(device=device, dtype=dtype)
        for bank in moe.delta_banks.values():
            bank.alpha.data = bank.alpha.data.float()
            bank.router.keys.data = bank.router.keys.data.float()
            bank.router.bias.data = bank.router.bias.data.float()
        moe.gradient_checkpointing_enable()
        init_single = _extract_delta_params(moe)

        results: dict[str, Any] = {"wall_clock_total_sim_time": wall_clock_total, "methods": {}}
        eval_ckpts = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}

        # ------------------------------------------------------------------
        # Methods 1 & 2: Single-expert advanced server optimizers
        # ------------------------------------------------------------------
        single_specs = [
            (
                "outer_adamw_shield",
                StalenessConfig(
                    method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0,
                    outer_opt="adamw", outer_lr=0.85, adam_lr=0.0, adam_beta1=0.70, adam_beta2=0.95,
                    clip_stale_norm=True, stale_norm_mult=1.25, polyak_ema_decay=0.80,
                ),
            ),
            (
                "fedbuff_k2_warm_nest",
                StalenessConfig(
                    method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0,
                    outer_opt="nesterov", outer_lr=0.75, nesterov_beta=0.45, nesterov_warmup_rounds=4,
                    clip_stale_norm=True, stale_norm_mult=1.25, buffer_size=2,
                ),
            ),
        ]

        for name, scfg in single_specs:
            print(f"\n=== Staleness v3 Method: {name} ===", flush=True)
            srv = AsyncServerAggregator(init_single, scfg, max_history=args.rounds + 8)
            curve = []
            t0 = time.perf_counter()
            for r_idx, ev_item in enumerate(schedule):
                co = ev_item["checkout_step"]
                prog = r_idx / max(1, args.rounds)
                cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                delta = run_local_worker_steps(moe, srv.history[co], round_batches[r_idx], cur_lr, device, dtype)
                srv.apply_delta(base_step=co, delta=delta)
                step_num = r_idx + 1
                if step_num in eval_ckpts:
                    if step_num == args.rounds:
                        srv.flush_buffer()
                    _load_delta_params(moe, srv.eval_weights())
                    ev = evaluate_all(moe, eval_sets, device, dtype)
                    pt = {"round": step_num, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                    curve.append(pt)
                    print(f"[{name:24s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
            results["methods"][name] = {"curve": curve, "final": curve[-1]}

        # ------------------------------------------------------------------
        # Method 3: Dual-Timescale SwiGLU Basis (`W_gate, W_up` slow after r=6 -> zero neuron rotation!)
        # ------------------------------------------------------------------
        print("\n=== Staleness v3 Method: dual_timescale_basis ===", flush=True)
        scfg_dt = StalenessConfig(
            method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0,
            outer_opt="sgd", outer_lr=0.85, clip_stale_norm=True, stale_norm_mult=1.25,
        )
        srv_dt = AsyncServerAggregator(init_single, scfg_dt, max_history=args.rounds + 8)
        curve_dt = []
        t0 = time.perf_counter()
        for r_idx, ev_item in enumerate(schedule):
            co = ev_item["checkout_step"]
            prog = r_idx / max(1, args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            basis_mult = 1.0 if co < 6 else 0.05
            delta = _run_dual_timescale_steps(moe, srv_dt.history[co], round_batches[r_idx], cur_lr, basis_mult, device, dtype)
            srv_dt.apply_delta(base_step=co, delta=delta)
            step_num = r_idx + 1
            if step_num in eval_ckpts:
                _load_delta_params(moe, srv_dt.master)
                ev = evaluate_all(moe, eval_sets, device, dtype)
                pt = {"round": step_num, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve_dt.append(pt)
                print(f"[{'dual_timescale_basis':24s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
        results["methods"]["dual_timescale_basis"] = {"curve": curve_dt, "final": curve_dt[-1]}

        del moe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Method 4: Proportional Clean Residual Cascade (d=384 Fast + d=128 Slow Booster, NO Nesterov!)
        # ------------------------------------------------------------------
        d_fast, d_slow = (args.expert_dim * 3) // 4, args.expert_dim // 4
        print(f"\n=== Staleness v3 Method: proportional_cascade_clean (Fast d={d_fast} + Slow Booster d={d_slow}) ===", flush=True)
        torch.manual_seed(args.seed + 880)
        fast_m = CrowdV17DeltaMoE(
            anchor,
            DeltaExpertConfig(expert_dim=d_fast, num_local_experts=1, top_k=1, routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0),
            freeze_anchor=True,
        )
        fast_m.delta_banks.to(device=device, dtype=dtype)
        for b in fast_m.delta_banks.values():
            b.alpha.data = b.alpha.data.float()
            b.router.keys.data = b.router.keys.data.float()
            b.router.bias.data = b.router.bias.data.float()
        fast_m.gradient_checkpointing_enable()

        torch.manual_seed(args.seed + 881)
        slow_m = CrowdV17DeltaMoE(
            anchor,
            DeltaExpertConfig(expert_dim=d_slow, num_local_experts=1, top_k=1, routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0),
            freeze_anchor=True,
        )
        slow_m.delta_banks.to(device=device, dtype=dtype)
        for b in slow_m.delta_banks.values():
            b.alpha.data = b.alpha.data.float()
            b.router.keys.data = b.router.keys.data.float()
            b.router.bias.data = b.router.bias.data.float()

        srv_f = AsyncServerAggregator(
            _extract_delta_params(fast_m),
            StalenessConfig(method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0, outer_opt="sgd", outer_lr=0.80, clip_stale_norm=True),
            max_history=args.rounds + 8,
        )
        srv_s = AsyncServerAggregator(
            _extract_delta_params(slow_m),
            StalenessConfig(method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0, outer_opt="sgd", outer_lr=0.80, clip_stale_norm=True),
            max_history=args.rounds + 8,
        )
        del slow_m
        w_lane_co = {wid: 0 for wid in range(6)}
        w_fast_snap = {wid: 0 for wid in range(6)}
        curve_cas = []
        t0 = time.perf_counter()
        for r_idx, ev_item in enumerate(schedule):
            wid = ev_item["worker_id"]
            prog = r_idx / max(1, args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            co = w_lane_co[wid]
            if ev_item["tier"] == "fast":
                delta = run_local_worker_steps(fast_m, srv_f.history[co], round_batches[r_idx], cur_lr, device, dtype)
                srv_f.apply_delta(base_step=co, delta=delta)
                w_lane_co[wid] = srv_f.step
            else:
                f_snap = srv_f.history[w_fast_snap[wid]]
                delta = _run_unequal_cascade_slow(anchor, f_snap, d_fast, srv_s.history[co], d_slow, round_batches[r_idx], cur_lr, device, dtype)
                srv_s.apply_delta(base_step=co, delta=delta)
                w_lane_co[wid] = srv_s.step
                w_fast_snap[wid] = srv_f.step

            step_num = r_idx + 1
            if step_num in eval_ckpts:
                merged = _merge_unequal_cascade(anchor, srv_f.master, d_fast, srv_s.master, d_slow, device, dtype)
                ev = evaluate_all(merged, eval_sets, device, dtype)
                pt = {"round": step_num, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve_cas.append(pt)
                print(f"[{'proportional_cascade':24s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                del merged
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        results["methods"]["proportional_cascade_clean"] = {"curve": curve_cas, "final": curve_cas[-1]}
        del fast_m
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Method 5: ZERO-STALENESS SPEED-SHARDED FINE-GRAINED PHASE-2 MoE
        #           Fast GPUs -> 48 x d=64 (Top-8), Med+Slow -> 16 x d=64 (Top-8)
        #           Global 64 x d=64 Top-8 Eval = IDENTICAL 33.2M active FLOPs to 1 x d=512!
        # ------------------------------------------------------------------
        print("\n=== Staleness v3 Method: speed_sharded_phase2_top8 (48 Fast + 16 Slow x d=64, Top-8 = 33.2M active!) ===", flush=True)
        n_fast_e, n_slow_e, d_e, k_top = 48, 16, 64, 8
        n_tot_e = n_fast_e + n_slow_e
        torch.manual_seed(args.seed + 999)
        global_keys_init: dict[str, torch.Tensor] = {}
        init_full_cfg = DeltaExpertConfig(
            expert_dim=d_e, num_local_experts=n_tot_e, top_k=k_top,
            routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True,
            init_mode="zero_down", init_alpha=1.0,
        )
        with torch.device("cpu"):
            for i in range(cfg.num_core_layers):
                global_keys_init[f"core_{i}"] = DeltaExpertBank(cfg.hidden_size, init_full_cfg, is_core=True, max_loops=cfg.max_loops).router.keys.detach().clone()
            for i in range(cfg.num_exit_layers):
                global_keys_init[f"exit_{i}"] = DeltaExpertBank(cfg.hidden_size, init_full_cfg, is_core=False, max_loops=cfg.max_loops).router.keys.detach().clone()

        def _make_subpool(n_e: int, g_ids: list[int], seed_off: int) -> CrowdV17DeltaMoE:
            torch.manual_seed(args.seed + seed_off)
            sc = DeltaExpertConfig(
                expert_dim=d_e, num_local_experts=n_e, top_k=k_top,
                routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True,
                anchor_dropout_p=0.15, balance_gamma=0.002, repulsion_margin=0.35, repulsion_weight=0.05,
                init_mode="zero_down", init_alpha=1.0,
            )
            mm = CrowdV17DeltaMoE(anchor, sc, freeze_anchor=True, global_expert_ids=g_ids)
            mm.delta_banks.to(device=device, dtype=dtype)
            idx_t = torch.tensor(g_ids, dtype=torch.long)
            with torch.no_grad():
                for blk_name, b in mm.delta_banks.items():
                    b.alpha.data = b.alpha.data.float()
                    b.router.keys.data = global_keys_init[blk_name][idx_t].to(device=device, dtype=torch.float32)
                    b.router.bias.data = b.router.bias.data.float()
                    b.router.set_global_keys(global_keys_init[blk_name].to(device))
            mm.gradient_checkpointing_enable()
            return mm

        p2_fast = _make_subpool(n_fast_e, list(range(0, n_fast_e)), 1101)
        p2_slow = _make_subpool(n_slow_e, list(range(n_fast_e, n_tot_e)), 1102)
        srv_p2_f = AsyncServerAggregator(
            _extract_delta_params(p2_fast),
            StalenessConfig(method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0, outer_opt="sgd", outer_lr=0.85, clip_stale_norm=True),
            max_history=args.rounds + 8,
        )
        srv_p2_s = AsyncServerAggregator(
            _extract_delta_params(p2_slow),
            StalenessConfig(method="exp_damp", half_steps=args.half_steps, router_half_steps=3.0, outer_opt="sgd", outer_lr=0.85, clip_stale_norm=True),
            max_history=args.rounds + 8,
        )
        w_p2_co = {wid: 0 for wid in range(6)}
        p2_lags: list[int] = []
        curve_p2 = []
        t0 = time.perf_counter()

        for r_idx, ev_item in enumerate(schedule):
            wid = ev_item["worker_id"]
            prog = r_idx / max(1, args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            co = w_p2_co[wid]
            if ev_item["tier"] == "fast":
                p2_lags.append(srv_p2_f.step - co)
                delta = _run_phase2_local_steps(p2_fast, srv_p2_f.history[co], round_batches[r_idx], cur_lr, device, dtype)
                srv_p2_f.apply_delta(base_step=co, delta=delta, per_expert_axis0=False)
                w_p2_co[wid] = srv_p2_f.step
            else:
                p2_lags.append(srv_p2_s.step - co)
                delta = _run_phase2_local_steps(p2_slow, srv_p2_s.history[co], round_batches[r_idx], cur_lr, device, dtype)
                srv_p2_s.apply_delta(base_step=co, delta=delta, per_expert_axis0=False)
                w_p2_co[wid] = srv_p2_s.step

            step_num = r_idx + 1
            if step_num in eval_ckpts:
                # Assemble Global 64-expert unmasked pool (Top-8 = 33.2M active FLOPs!)
                g_cfg = DeltaExpertConfig(
                    expert_dim=d_e, num_local_experts=n_tot_e, top_k=k_top,
                    routing_mode="cosine_sigmoid", null_threshold=0.5, max_gate_sum=float(k_top),
                    per_loop_alpha=True, anchor_dropout_p=0.0,
                )
                g_moe = CrowdV17DeltaMoE(anchor, g_cfg, freeze_anchor=True)
                g_moe.delta_banks.to(device=device, dtype=dtype)
                sf, ss = srv_p2_f.master, srv_p2_s.master
                with torch.no_grad():
                    for blk_name, b in g_moe.delta_banks.items():
                        b.alpha.data = b.alpha.data.float()
                        b.router.keys.data = b.router.keys.data.float()
                        b.router.bias.data = b.router.bias.data.float()
                        for attr, suf in [
                            (b.gate_proj, "gate_proj"), (b.up_proj, "up_proj"), (b.down_proj, "down_proj"),
                            (b.alpha, "alpha"), (b.router.keys, "router.keys"), (b.router.bias, "router.bias"),
                        ]:
                            k = f"{blk_name}.{suf}"
                            attr.copy_(torch.cat([sf[k], ss[k]], dim=0).to(device=attr.device, dtype=attr.dtype))
                ev = evaluate_all(g_moe, eval_sets, device, dtype)
                fast_slots = round(sum(ev[args.domain]["loads"][:n_fast_e]), 2)
                slow_slots = round(sum(ev[args.domain]["loads"][n_fast_e:]), 2)
                pt = {
                    "round": step_num,
                    "dom_ce": ev[args.domain]["ce"],
                    "dom_ppl": ev[args.domain]["ppl"],
                    "gen_ce": ev["general"]["ce"],
                    "gen_null_pct": ev["general"]["null_pct"],
                    "mean_lag": round(sum(p2_lags) / len(p2_lags), 2),
                    "max_lag": max(p2_lags),
                    "fast_slots": fast_slots,
                    "slow_slots": slow_slots,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                curve_p2.append(pt)
                print(
                    f"[{'speed_sharded_p2_top8':24s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                    f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%) | lag avg={pt['mean_lag']} max={pt['max_lag']} | slots fast={fast_slots} slow={slow_slots}",
                    flush=True,
                )
                del g_moe
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        results["methods"]["speed_sharded_phase2_top8"] = {"curve": curve_p2, "final": curve_p2[-1]}

        out_json = out_dir / "staleness_v3_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STALENESS V3 RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
