"""Stage 2B: Staleness Lab v2 — Testing the Real Solutions to Async Staleness on 1B Crowd-v1.7!

Builds directly on our Stage 2A diagnosis (where `sync=194.7`, `exp_damp=207.7`, `naive=209.9`,
and naive additive `speed_tiered=227.7` suffered 2x double-counting):
  1. `exp_damp_nesterov`    — CrowdGPT `exp_damp` + DiLoCo Outer Nesterov Momentum (tests outer momentum!)
  2. `dc_asgd`              — Delay-Compensated Async SGD (diagonal Hessian Taylor correction + gentle sqrt damp)
  3. `neuron_cos_gate`      — SwiGLU Per-Neuron Basis-Alignment Cosine Gating
  4. `speed_tiered_convex`  — Fixed Speed-Tiered Lanes with `renormalize_topk=True` (0.5/0.5 convex blend -> ZERO 2x overshoot!)
  5. `speed_tiered_cascade` — **NOVEL RESIDUAL CASCADE**: Fast GPUs train Primary Expert `E_fast (d=256, lag~0.9)`,
                              while Slow/Med GPUs load `Anchor + frozen E_fast_snapshot` and train Residual Booster
                              `E_slow (d=256, lag~1.2)` on the remaining errors -> FULL `d=512` additive capacity,
                              ZERO 2x double-counting, ZERO cross-tier staleness!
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
    run_local_worker_steps,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Staleness Lab v2 on real 1B Crowd-v1.7.")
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
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_staleness_v2")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _merge_two_lanes(
    anchor,
    s0: dict[str, torch.Tensor],
    s1: dict[str, torch.Tensor],
    half_dim: int,
    renormalize_topk: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> CrowdV17DeltaMoE:
    dcfg = DeltaExpertConfig(
        expert_dim=half_dim, num_local_experts=2, top_k=2,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        renormalize_topk=renormalize_topk,
        per_loop_alpha=True, anchor_dropout_p=0.0,
    )
    m = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    m.delta_banks.to(device=device, dtype=dtype)
    with torch.no_grad():
        for blk_name, bank in m.delta_banks.items():
            for attr, suf in [
                (bank.gate_proj, "gate_proj"),
                (bank.up_proj, "up_proj"),
                (bank.down_proj, "down_proj"),
                (bank.alpha, "alpha"),
                (bank.router.keys, "router.keys"),
                (bank.router.bias, "router.bias"),
            ]:
                k = f"{blk_name}.{suf}"
                attr.copy_(torch.cat([s0[k], s1[k]], dim=0).to(device=attr.device, dtype=attr.dtype))
    return m


def _run_cascade_slow_worker(
    anchor,
    fast_snap: dict[str, torch.Tensor],
    slow_base: dict[str, torch.Tensor],
    half_dim: int,
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Residual Cascade Slow Worker:
    Loads a 2-expert Top-2 MoE where Expert 0 = FROZEN Fast-Lane snapshot and Expert 1 = TRAINABLE Slow-Lane Booster!
    Trains ONLY Expert 1 on the residual errors left unsolved by Expert 0, then returns `delta_slow`!
    """
    m = _merge_two_lanes(anchor, fast_snap, slow_base, half_dim, renormalize_topk=False, device=device, dtype=dtype)
    m.gradient_checkpointing_enable()
    # Keep ONLY Expert 1 gradients via gradient hooks (zeros slice 0 grad!)
    hooks = []
    for bank in m.delta_banks.values():
        for p in (bank.gate_proj, bank.up_proj, bank.down_proj, bank.alpha, bank.router.keys, bank.router.bias):
            def _mask_slice0(grad: torch.Tensor) -> torch.Tensor:
                g = grad.clone()
                g[0].zero_()
                return g
            hooks.append(p.register_hook(_mask_slice0))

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
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(m.delta_banks.parameters(), 1.0)
        opt.step()

    for h in hooks:
        h.remove()

    # Extract slice [1:2] delta only!
    delta_slow: dict[str, torch.Tensor] = {}
    sd = m.delta_banks.state_dict()
    for k, base_v in slow_base.items():
        if k in sd and sd[k].shape[0] == 2:
            delta_slow[k] = sd[k][1:2].detach().float().cpu() - base_v
        else:
            delta_slow[k] = torch.zeros_like(base_v)
    del m, opt
    return delta_slow


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        # EXACT SAME batches as Stage 2A (paired CRN comparison against sync=194.73, exp_damp=207.73!)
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

        results: dict[str, Any] = {"methods": {}}
        eval_ckpts = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}

        single_specs = [
            ("exp_damp_nesterov", StalenessConfig(method="exp_damp", half_steps=args.half_steps, outer_lr=0.55, nesterov_beta=0.60, use_outer_nesterov=True)),
            ("dc_asgd", StalenessConfig(method="dc_asgd", half_steps=args.half_steps, outer_lr=args.outer_lr, dc_lambda=1.5)),
            ("dc_asgd_nesterov", StalenessConfig(method="dc_asgd", half_steps=args.half_steps, outer_lr=0.55, dc_lambda=1.5, nesterov_beta=0.60, use_outer_nesterov=True)),
            ("neuron_cos_gate", StalenessConfig(method="neuron_cos_gate", half_steps=args.half_steps, outer_lr=args.outer_lr, neuron_cos_power=2.0)),
        ]

        for name, scfg in single_specs:
            print(f"\n=== Staleness v2 Method: {name} ===", flush=True)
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
                    _load_delta_params(moe, srv.master)
                    ev = evaluate_all(moe, eval_sets, device, dtype)
                    pt = {"round": step_num, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                    curve.append(pt)
                    print(f"[{name:18s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
            results["methods"][name] = {"curve": curve, "final": curve[-1]}

        del moe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Method 5 & 6: Speed-Tiered Convex Blend (0.5/0.5) AND Speed-Tiered Residual Cascade!
        half_dim = args.expert_dim // 2
        dcfg_lane = DeltaExpertConfig(
            expert_dim=half_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
        )

        for lane_mode in ("speed_tiered_convex", "speed_tiered_cascade"):
            print(f"\n=== Staleness v2 Method: {lane_mode} (2 x d={half_dim}, Top-2) ===", flush=True)
            fast_m = CrowdV17DeltaMoE(anchor, dcfg_lane, freeze_anchor=True)
            fast_m.delta_banks.to(device=device, dtype=dtype)
            for b in fast_m.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            fast_m.gradient_checkpointing_enable()

            torch.manual_seed(args.seed + 901)
            slow_m = CrowdV17DeltaMoE(anchor, dcfg_lane, freeze_anchor=True)
            slow_m.delta_banks.to(device=device, dtype=dtype)
            for b in slow_m.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            slow_m.gradient_checkpointing_enable()

            srv_fast = AsyncServerAggregator(
                _extract_delta_params(fast_m),
                StalenessConfig(method="exp_damp", half_steps=args.half_steps, outer_lr=0.55, nesterov_beta=0.60, use_outer_nesterov=True),
                max_history=args.rounds + 8,
            )
            srv_slow = AsyncServerAggregator(
                _extract_delta_params(slow_m),
                StalenessConfig(method="exp_damp", half_steps=args.half_steps, outer_lr=0.65, nesterov_beta=0.50, use_outer_nesterov=True),
                max_history=args.rounds + 8,
            )
            worker_lane_co = {wid: 0 for wid in range(6)}
            worker_fast_snap_step = {wid: 0 for wid in range(6)}
            curve = []
            t0 = time.perf_counter()

            for r_idx, ev_item in enumerate(schedule):
                wid = ev_item["worker_id"]
                prog = r_idx / max(1, args.rounds)
                cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))

                if ev_item["tier"] == "fast":
                    co = worker_lane_co[wid]
                    delta = run_local_worker_steps(fast_m, srv_fast.history[co], round_batches[r_idx], cur_lr, device, dtype)
                    srv_fast.apply_delta(base_step=co, delta=delta)
                    worker_lane_co[wid] = srv_fast.step
                else:
                    co = worker_lane_co[wid]
                    if lane_mode == "speed_tiered_convex":
                        delta = run_local_worker_steps(slow_m, srv_slow.history[co], round_batches[r_idx], cur_lr, device, dtype)
                    else:
                        # Residual Cascade: slow worker trains on top of the frozen Fast-Lane snapshot from checkout!
                        f_snap = srv_fast.history[worker_fast_snap_step[wid]]
                        delta = _run_cascade_slow_worker(anchor, f_snap, srv_slow.history[co], half_dim, round_batches[r_idx], cur_lr, device, dtype)
                    srv_slow.apply_delta(base_step=co, delta=delta)
                    worker_lane_co[wid] = srv_slow.step
                    worker_fast_snap_step[wid] = srv_fast.step

                step_num = r_idx + 1
                if step_num in eval_ckpts:
                    renorm = (lane_mode == "speed_tiered_convex")
                    merged = _merge_two_lanes(anchor, srv_fast.master, srv_slow.master, half_dim, renormalize_topk=renorm, device=device, dtype=dtype)
                    ev = evaluate_all(merged, eval_sets, device, dtype)
                    pt = {"round": step_num, "dom_ce": ev[args.domain]["ce"], "dom_ppl": ev[args.domain]["ppl"], "gen_ce": ev["general"]["ce"], "gen_null_pct": ev["general"]["null_pct"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                    curve.append(pt)
                    print(f"[{lane_mode:20s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)", flush=True)
                    del merged
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            results["methods"][lane_mode] = {"curve": curve, "final": curve[-1]}
            del fast_m, slow_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_json = out_dir / "staleness_v2_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STALENESS V2 RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
