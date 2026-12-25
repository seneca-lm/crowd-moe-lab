"""Stage 2: Decentralized Staleness Breakthrough Lab on Real 1B Crowd-v1.7.

Simulates a heterogeneous CrowdGPT volunteer network (fast 1x, medium 4x slower, slow 12x slower
GPUs producing realistic async staleness lags tau in [0..24]) and compares 6 strategies head-to-head
at identical total compute, identical data stream, and identical 33M active parameter budget:

  1. `sync`              — Synchronous oracle (tau = 0)
  2. `naive_async`       — Undamped async DiLoCo (heterogeneous lag)
  3. `exp_damp`          — CrowdGPT production baseline: w(tau) = 0.5^(tau / half_steps)
  4. `ortho_stale`       — Negative-Drift Orthogonal Projection (strips undo, keeps 100% fresh ortho!)
  5. `ortho_nesterov`    — OrthoStale + outer Nesterov momentum + orthogonal-energy trust
  6. `speed_tiered_lanes`— Architectural Staleness Elimination: splits the same 33M budget into
                           Fast-Lane (d=256) + Slow-Lane (d=256) routed Top-2 on the Frozen Anchor
                           so fast GPUs never create lag for slow GPUs!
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Decentralized Staleness Breakthrough Lab on 1B Crowd-v1.7.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domain", type=str, default="german", help="Target domain (german gives huge clean signal!)")
    p.add_argument("--rounds", type=int, default=48, help="Total global server update rounds per strategy")
    p.add_argument("--local-steps", type=int, default=8, help="Local SGD/AdamW steps per volunteer round (H)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--half-steps", type=float, default=12.0)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_staleness_lab")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_heterogeneous_schedule(total_rounds: int, seed: int = 42) -> list[dict[str, Any]]:
    """Discrete-event simulation of 6 heterogeneous community GPUs:
      - Workers 0, 1: Fast GPUs (R9700 / RTX 4090) -> duration ~ 1.0 time unit
      - Workers 2, 3: Medium GPUs (RTX 3070 / 4060) -> duration ~ 4.0 time units
      - Workers 4, 5: Slow GPUs (RTX 3060 / laptop) -> duration ~ 12.0 time units
    Returns exact `(submit_idx, worker_id, tier, checkout_server_step, actual_lag)` events!
    """
    g = torch.Generator().manual_seed(seed)
    workers = [
        (0, "fast", 1.0),
        (1, "fast", 1.1),
        (2, "med", 4.0),
        (3, "med", 4.4),
        (4, "slow", 12.0),
        (5, "slow", 13.0),
    ]
    # Priority queue of (finish_time, worker_id, tier, base_dur, checkout_step)
    pq: list[tuple[float, int, str, float, int]] = []
    for wid, tier, dur in workers:
        jitter = 0.85 + 0.30 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (dur * jitter, wid, tier, dur, 0))

    events: list[dict[str, Any]] = []
    server_step = 0
    while len(events) < total_rounds:
        fin_t, wid, tier, base_dur, co_step = heapq.heappop(pq)
        lag = server_step - co_step
        events.append({
            "round": server_step,
            "worker_id": wid,
            "tier": tier,
            "checkout_step": co_step,
            "lag": lag,
            "sim_time": round(fin_t, 2),
        })
        server_step += 1
        jitter = 0.85 + 0.30 * float(torch.rand((), generator=g).item())
        heapq.heappush(pq, (fin_t + base_dur * jitter, wid, tier, base_dur, server_step))
    return events


def _extract_delta_params(moe: CrowdV17DeltaMoE) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in moe.delta_banks.state_dict().items() if "global_" not in k}


def _load_delta_params(moe: CrowdV17DeltaMoE, state_fp32: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        sd = moe.delta_banks.state_dict()
        for k, v in state_fp32.items():
            if k in sd:
                sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))


def run_local_worker_steps(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    local_lr: float,
    device: torch.device,
    dtype: torch.dtype,
    router_lr_mult: float = 3.0,
) -> dict[str, torch.Tensor]:
    """Loads `base_weights`, runs `H` local AdamW steps, returns `delta = theta_local - theta_base`."""
    _load_delta_params(moe, base_weights)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    opt = torch.optim.AdamW(
        moe.get_expert_optimizer_groups(
            weight_lr=local_lr, gate_lr=local_lr * 1.5, router_lr=local_lr * router_lr_mult, weight_decay=0.01
        ),
        betas=(0.9, 0.95),
    )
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

    after = _extract_delta_params(moe)
    delta = {k: (after[k] - base_weights[k]) for k in base_weights}
    return delta


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)
    lags = [e["lag"] for e in schedule]
    tier_counts = {t: sum(1 for e in schedule if e["tier"] == t) for t in ("fast", "med", "slow")}
    print(
        f"=== Staleness Schedule ({args.rounds} rounds) | tiers={tier_counts} | "
        f"mean_lag={sum(lags)/len(lags):.2f}, max_lag={max(lags)} ===",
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

        # Pre-generate IDENTICAL batches for all 48 rounds across all 6 strategies (Paired Common Random Numbers!)
        dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
        round_batches: list[list[tuple[torch.LongTensor, torch.Tensor]]] = [
            [sample_mixed_batch(dom_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)]
            for _ in range(args.rounds)
        ]

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in (args.domain, "general"):
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.batch_size, max_batches=args.eval_batches)

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print(
            "[Step 0: 1B Anchor]",
            json.dumps({k: f"CE={v['ce']} (PPL {v['ppl']})" for k, v in base_ev.items()}),
            flush=True,
        )

        # Build shared initial single-expert state for strategies 1..5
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
        init_single_state = _extract_delta_params(moe)

        all_results: dict[str, Any] = {
            "config": vars(args),
            "schedule_summary": {"tier_counts": tier_counts, "mean_lag": round(sum(lags) / len(lags), 2), "max_lag": max(lags)},
            "baseline_1b_anchor": base_ev,
            "methods": {},
        }

        methods_single = [
            ("sync", StalenessConfig(method="naive_async", outer_lr=args.outer_lr), True),
            ("naive_async", StalenessConfig(method="naive_async", outer_lr=args.outer_lr), False),
            ("exp_damp", StalenessConfig(method="exp_damp", half_steps=args.half_steps, outer_lr=args.outer_lr), False),
            ("ortho_stale", StalenessConfig(method="ortho_stale", half_steps=args.half_steps, outer_lr=args.outer_lr), False),
            ("ortho_nesterov", StalenessConfig(method="ortho_nesterov", half_steps=args.half_steps, outer_lr=args.outer_lr * 0.65, nesterov_beta=0.55), False),
        ]

        eval_checkpoints = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}
        for name, scfg, is_sync in methods_single:
            print(f"\n=== Staleness Method: {name} ===", flush=True)
            server = AsyncServerAggregator(init_single_state, scfg, max_history=args.rounds + 8)
            curve: list[dict[str, Any]] = []
            t0 = time.perf_counter()

            for r_idx, ev_item in enumerate(schedule):
                co_step = r_idx if is_sync else ev_item["checkout_step"]
                base_w = server.history[co_step]
                # Mild cosine decay on local LR over rounds
                prog = r_idx / max(1, args.rounds)
                cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                delta = run_local_worker_steps(moe, base_w, round_batches[r_idx], cur_lr, device, dtype)
                diag = server.apply_delta(base_step=co_step, delta=delta)

                step_num = r_idx + 1
                if step_num in eval_checkpoints:
                    _load_delta_params(moe, server.master)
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
                        f"[{name:14s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                        f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%) | last_lag={int(diag['lag'])} cos={diag['mean_cos']:+.3f}",
                        flush=True,
                    )

            all_results["methods"][name] = {
                "curve": curve,
                "final": curve[-1],
                "mean_cos": round(sum(s["mean_cos"] for s in server.stats_log) / len(server.stats_log), 4),
                "mean_eff_scale": round(sum(s["mean_eff_scale"] for s in server.stats_log) / len(server.stats_log), 4),
            }

        del moe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Strategy 6: SPEED-TIERED MoE LANES (Architectural Staleness Elimination!)
        # Same total budget (2 x d=256 = 33.1M params, Top-2 active = 33.1M active!),
        # Fast workers (tier=='fast') ONLY update Lane 0 (effective lag ~0-1!),
        # Medium & Slow workers (tier in ('med','slow')) ONLY update Lane 1 (effective lag ~0-2!).
        print("\n=== Staleness Method 6: speed_tiered_lanes (2 x d=256 Fast/Slow Lanes, Top-2) ===", flush=True)
        half_dim = args.expert_dim // 2
        dcfg_lane = DeltaExpertConfig(
            expert_dim=half_dim, num_local_experts=1, top_k=1,
            routing_mode="cosine_sigmoid", null_threshold=0.5,
            per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
        )
        lane_models = []
        lane_servers = []
        lane_worker_checkout: dict[int, int] = {}
        for l_idx in range(2):
            torch.manual_seed(args.seed + 900 + l_idx)
            lm = CrowdV17DeltaMoE(anchor, dcfg_lane, freeze_anchor=True)
            lm.delta_banks.to(device=device, dtype=dtype)
            for bank in lm.delta_banks.values():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()
            lm.gradient_checkpointing_enable()
            lane_models.append(lm)
            lane_servers.append(
                AsyncServerAggregator(
                    _extract_delta_params(lm),
                    StalenessConfig(method="ortho_stale", half_steps=args.half_steps, outer_lr=args.outer_lr),
                    max_history=args.rounds + 8,
                )
            )

        # Build exact per-lane checkout steps from the same worker simulation!
        lane_lags: list[int] = []
        curve_lanes: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        # Reconstruct per-worker last lane step at checkout
        worker_lane_step = {wid: 0 for wid in range(6)}
        # Track when each worker checked out relative to its OWN lane's clock
        # (fast workers 0,1 share lane 0 -> lag is at most 1; med/slow workers 2..5 share lane 1 -> lag ~1-3!)
        for r_idx, ev_item in enumerate(schedule):
            wid = ev_item["worker_id"]
            l_idx = 0 if ev_item["tier"] == "fast" else 1
            srv = lane_servers[l_idx]
            co_lane = worker_lane_step[wid]
            base_w = srv.history[co_lane]
            lane_lags.append(srv.step - co_lane)

            prog = r_idx / max(1, args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            delta = run_local_worker_steps(lane_models[l_idx], base_w, round_batches[r_idx], cur_lr, device, dtype)
            srv.apply_delta(base_step=co_lane, delta=delta)
            # Worker checks out new head of its OWN lane immediately for its next job
            worker_lane_step[wid] = srv.step

            step_num = r_idx + 1
            if step_num in eval_checkpoints:
                # Merge Lane 0 (Fast) + Lane 1 (Slow) into a single Top-2 MoE on the Frozen Anchor!
                dcfg_merged = DeltaExpertConfig(
                    expert_dim=half_dim, num_local_experts=2, top_k=2,
                    routing_mode="cosine_sigmoid", null_threshold=0.5,
                    per_loop_alpha=True, anchor_dropout_p=0.0,
                )
                merged_lanes = CrowdV17DeltaMoE(anchor, dcfg_merged, freeze_anchor=True)
                merged_lanes.delta_banks.to(device=device, dtype=dtype)
                with torch.no_grad():
                    s0, s1 = lane_servers[0].master, lane_servers[1].master
                    for blk_name, bank in merged_lanes.delta_banks.items():
                        for attr, key_suf in [
                            (bank.gate_proj, "gate_proj"),
                            (bank.up_proj, "up_proj"),
                            (bank.down_proj, "down_proj"),
                            (bank.alpha, "alpha"),
                            (bank.router.keys, "router.keys"),
                            (bank.router.bias, "router.bias"),
                        ]:
                            k = f"{blk_name}.{key_suf}"
                            cat = torch.cat([s0[k], s1[k]], dim=0).to(device=attr.device, dtype=attr.dtype)
                            attr.copy_(cat)
                ev = evaluate_all(merged_lanes, eval_sets, device, dtype)
                pt = {
                    "round": step_num,
                    "dom_ce": ev[args.domain]["ce"],
                    "dom_ppl": ev[args.domain]["ppl"],
                    "gen_ce": ev["general"]["ce"],
                    "gen_null_pct": ev["general"]["null_pct"],
                    "mean_lane_lag": round(sum(lane_lags) / len(lane_lags), 2),
                    "max_lane_lag": max(lane_lags),
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                curve_lanes.append(pt)
                print(
                    f"[speed_tiered   r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                    f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%) | lane_lag avg={pt['mean_lane_lag']} max={pt['max_lane_lag']}",
                    flush=True,
                )
                del merged_lanes
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        all_results["methods"]["speed_tiered_lanes"] = {
            "curve": curve_lanes,
            "final": curve_lanes[-1],
            "mean_lane_lag": round(sum(lane_lags) / len(lane_lags), 2),
            "max_lane_lag": max(lane_lags),
            "lane_round_counts": [lane_servers[0].step, lane_servers[1].step],
        }

        out_json = out_dir / "staleness_lab_results.json"
        out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STALENESS LAB RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
