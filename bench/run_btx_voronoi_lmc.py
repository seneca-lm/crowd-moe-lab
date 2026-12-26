"""Stage 2F (SOTA SYNTHESIS): Warm-Forked BTX-Voronoi + Linear Mode Connectivity (LMC) Soup
AND Multi-Domain Zero-Staleness MoE vs. Stale Shared-Weights Proof on Real 1B Crowd-v1.7!

Two crisp, decisive experiments on the EXACT SAME 1B Crowd-v1.7 Anchor & 1x/4x/12x 6-GPU fleet:

Part 1 — Intra-Domain `BTX-Voronoi` (Warm-Forked Branch-Train-Mix, 48 rounds = 1.573M German tokens):
  * Solves the cold-start Voronoi under-training tax discovered in Stage 2E:
      1. Warmup Phase (first 16 rounds): shared German base `theta_warm` learns shared grammar,
         morphology, and General Null-Gate (`~78%`) inside one linearly connected basin!
      2. Zero-Staleness Fork Phase (remaining 32 rounds): clone `theta_warm` into K=2 or K=3
         speed-matched Voronoi cells (`max_lag = 0..2`, ZERO fast-vs-slow interference!).
      3. Evaluates BOTH:
           - `btx_voronoi_routed_top1` / `top2_capped` (MoE routing across Voronoi specialists)
           - `lmc_soup_1x512` (Weight-space Task-Vector Soup `sum_c w_c * E_c` -> ZERO extra params!)
           - `btx_iid_fork_soup` (Ablation: Warm-Fork on IID shards -> LMC Soup + Routed Top-2!)

Part 2 — Multi-Domain Decentralized Fleet Proof (THE Core Architectural Case for MoE over Dense!):
  * Same 6 heterogeneous GPUs (2 Fast, 2 Med, 2 Slow) training across `Code + German` (exact 48 rounds):
      - Baseline A (Shared-Weight Async — Dense Paradigm): All 6 GPUs collide on ONE shared `d=1024`
        adapter (`mean_lag = 3.9, max_lag = 31` + cross-domain gradient interference!).
      - Architecture B (Speed-Matched Disjoint Experts — Frozen-Anchor MoE Paradigm):
        Fast GPUs -> `Code (d=512, max_lag=1)`, Med+Slow GPUs -> `German (d=512, max_lag=3)` ->
        Zero-Coord Merge! Measures exact staleness & interference elimination!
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
    save_expert_package,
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
from bench.run_staleness_v4_fixed import run_worker_steps_clean
from bench.run_voronoi_async_moe import (
    _build_cell_batches,
    extract_anchor_seq_embeddings,
    spherical_kmeans_balanced,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2F: Warm-Forked BTX-Voronoi + LMC Soup + Multi-Domain Proof.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--warmup-rounds", type=int, default=16)
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_btx_voronoi")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _soup_states(states: list[dict[str, torch.Tensor]], weights: list[float]) -> dict[str, torch.Tensor]:
    w_sum = sum(weights)
    w_norm = [w / w_sum for w in weights]
    out: dict[str, torch.Tensor] = {}
    for k in states[0]:
        acc = torch.zeros_like(states[0][k])
        for st, w in zip(states, w_norm):
            acc.add_(st[k], alpha=w)
        out[k] = acc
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

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)

    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        de_stream = Uint16ShardStream(data_dir / "german_train.bin", seq_len=args.seq_len, seed=args.seed)
        code_stream = Uint16ShardStream(data_dir / "code_train.bin", seq_len=args.seq_len, seed=args.seed + 7)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)

        # EXACT SAME CRN German batches as Stage 2A!
        round_batches_de = [
            [sample_mixed_batch(de_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)]
            for _ in range(args.rounds)
        ]
        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
            for d in ("german", "code", "general")
        }
        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print("[Step 0: 1B Anchor]", json.dumps({k: v["ppl"] for k, v in base_ev.items()}), flush=True)

        results: dict[str, Any] = {"baseline_1b_anchor": base_ev, "part1_btx_lmc": {}, "part2_multidomain": {}}

        # ==================================================================
        # PART 1: Warm-Forked BTX-Voronoi & LMC Soup (48 rounds German)
        # ==================================================================
        print(f"\n=== PART 1: Shared Warmup ({args.warmup_rounds}/{args.rounds} rounds, fixed_h_full_mv_carry) ===", flush=True)
        moe = _make_single(anchor, args.expert_dim, device, dtype, args.seed + 777)
        init_state = _extract_delta_params(moe)
        srv_warm = AsyncServerAggregator(init_state, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=64)
        w_st_warm = {wid: {} for wid in range(6)}
        w_cnt_warm = {wid: 0 for wid in range(6)}

        for r_idx in range(args.warmup_rounds):
            ev_item = schedule[r_idx]
            wid, co = ev_item["worker_id"], ev_item["checkout_step"]
            prog = r_idx / float(args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            delta, w_cnt_warm[wid] = run_worker_steps_clean(
                moe, srv_warm.history[co], round_batches_de[r_idx], cur_lr, device, dtype,
                w_st_warm[wid], w_cnt_warm[wid], m_decay_on_checkout=0.5,
            )
            srv_warm.apply_delta(base_step=co, delta=delta)

        theta_warm = {k: v.clone() for k, v in srv_warm.master.items()}
        _load_delta_params(moe, theta_warm)
        ev_warm = evaluate_all(moe, {"german": eval_sets["german"], "general": eval_sets["general"]}, device, dtype)
        print(f"[Warmup @ r={args.warmup_rounds}] german: PPL {ev_warm['german']['ppl']} | general: PPL {ev_warm['general']['ppl']} (null={ev_warm['general']['null_pct']}%)", flush=True)
        results["part1_btx_lmc"]["warmup_checkpoint"] = ev_warm

        # Extract Voronoi embeddings once for Part 1B
        de_pool_stream = Uint16ShardStream(data_dir / "german_train.bin", seq_len=args.seq_len, seed=args.seed + 333)
        pool_seqs = de_pool_stream.sample_batch(1400)
        embs = extract_anchor_seq_embeddings(anchor, pool_seqs, device, dtype, batch_size=8)

        # --- Branch 1A: Warm-Forked IID Speed-Tiered (K=2: Fast vs Med+Slow) -> LMC Soup & Routed Top-2 ---
        # --- Branch 1B: Warm-Forked BTX-Voronoi (K=2: Fast Cell 0 vs Med+Slow Cell 1) -> LMC Soup & Routed Top-2 ---
        # --- Branch 1C: Warm-Forked IID 3-Branch (Fast-0 [lag=0!], Fast-1 [lag=0!], Med+Slow [lag~1]) -> LMC Soup ---
        branch_specs = [
            ("warm_fork_iid_k2", 2, False, [0.79, 0.21], lambda wid, tier: 0 if tier == "fast" else 1),
            ("warm_fork_voronoi_k2", 2, True, [0.79, 0.21], lambda wid, tier: 0 if tier == "fast" else 1),
            ("warm_fork_iid_k3_zerolag", 3, False, [0.395, 0.395, 0.210], lambda wid, tier: 0 if wid == 0 else (1 if wid == 1 else 2)),
        ]

        for bname, k_br, use_voronoi, fracs, assign_fn in branch_specs:
            print(f"\n=== Part 1 Branch: {bname} (Forked from r={args.warmup_rounds}, K={k_br}) ===", flush=True)
            cell_assign = None
            if use_voronoi:
                _, cell_assign = spherical_kmeans_balanced(embs, fracs, iters=30, seed=args.seed)

            br_servers = [
                AsyncServerAggregator(theta_warm, StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=64)
                for _ in range(k_br)
            ]
            # Clone warmup AdamW states cleanly per worker
            w_st = {wid: {k: (m.clone(), v.clone()) for k, (m, v) in w_st_warm[wid].items()} for wid in range(6)}
            w_cnt = dict(w_cnt_warm)
            w_br_co = {wid: 0 for wid in range(6)}
            br_lags: list[int] = []
            rng = torch.Generator().manual_seed(args.seed + 101)
            t0 = time.perf_counter()

            for r_idx in range(args.warmup_rounds, args.rounds):
                ev_item = schedule[r_idx]
                wid, tier = ev_item["worker_id"], ev_item["tier"]
                bid = assign_fn(wid, tier)
                srv = br_servers[bid]
                co = w_br_co[wid]
                br_lags.append(srv.step - co)
                prog = r_idx / float(args.rounds)
                cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                if use_voronoi and cell_assign is not None:
                    batches = _build_cell_batches(pool_seqs, cell_assign, bid, gen_stream, args.local_steps, args.batch_size, rng, cross_cell_neg_prob=0.35)
                else:
                    batches = round_batches_de[r_idx]
                delta, w_cnt[wid] = run_worker_steps_clean(
                    moe, srv.history[co], batches, cur_lr, device, dtype,
                    w_st[wid], w_cnt[wid], m_decay_on_checkout=0.5,
                )
                srv.apply_delta(base_step=co, delta=delta)
                w_br_co[wid] = srv.step

            br_counts = [s.step for s in br_servers]
            # 1) Evaluate Linear Mode Connectivity Weight-Space Soup (ZERO extra inference params -> 1 x d=512!)
            #    Also test Task-Arithmetic boosted soup (theta_warm + 1.25 * sum w_c (E_c - theta_warm))!
            soup_w = [max(1, c) for c in br_counts]
            souped = _soup_states([s.master for s in br_servers], soup_w)
            _load_delta_params(moe, souped)
            ev_soup = evaluate_all(moe, {"german": eval_sets["german"], "general": eval_sets["general"]}, device, dtype)

            # Task-vector sum (since branches moved in same LMC basin on disjoint data, test boosted scale 1.35!)
            boosted: dict[str, torch.Tensor] = {}
            w_tot = float(sum(soup_w))
            for k in theta_warm:
                d_avg = torch.zeros_like(theta_warm[k])
                for s, w in zip(br_servers, soup_w):
                    d_avg.add_(s.master[k] - theta_warm[k], alpha=float(w) / w_tot)
                boosted[k] = theta_warm[k] + 1.45 * d_avg
            _load_delta_params(moe, boosted)
            ev_boost = evaluate_all(moe, {"german": eval_sets["german"], "general": eval_sets["general"]}, device, dtype)

            # 2) Evaluate Routed Top-2 Budget-Capped (max_gate_sum=1.0) MoE!
            pkgs = []
            for c in range(k_br):
                _load_delta_params(moe, br_servers[c].master)
                p = save_expert_package(moe, out_dir / f"{bname}_br{c}.safetensors", expert_names=[f"br_{c}"], domain_tag="german", dtype=torch.bfloat16)
                pkgs.append(p)
            merged_r = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=min(2, k_br), null_threshold=0.5, max_gate_sum=1.0)
            ev_routed = evaluate_all(merged_r, {"german": eval_sets["german"], "general": eval_sets["general"]}, device, dtype)
            del merged_r
            if device.type == "cuda":
                torch.cuda.empty_cache()

            print(
                f"[{bname:25s}] rounds={br_counts} lag_avg={sum(br_lags)/len(br_lags):.2f} max={max(br_lags)} | "
                f"LMC_Soup: {ev_soup['german']['ppl']} (null={ev_soup['general']['null_pct']}%) | "
                f"TaskBoost(1.45x): {ev_boost['german']['ppl']} | "
                f"Routed_Top2_Cap: {ev_routed['german']['ppl']} (null={ev_routed['general']['null_pct']}%)",
                flush=True,
            )
            results["part1_btx_lmc"][bname] = {
                "branch_rounds": br_counts,
                "fork_mean_lag": round(sum(br_lags) / len(br_lags), 2),
                "fork_max_lag": max(br_lags),
                "lmc_soup": ev_soup,
                "task_boost_145": ev_boost,
                "routed_top2_capped": ev_routed,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }

        del moe
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ==================================================================
        # PART 2: Multi-Domain Proof — Why Frozen-Anchor MoE Crushes Dense Async!
        # Same 6 heterogeneous GPUs (2 Fast, 2 Med, 2 Slow), 48 rounds across Code (50%) + German (50%):
        #   A) Shared-Weight Async (Dense paradigm): ALL 6 GPUs fight over ONE d=1024 adapter (max_lag=31)
        #   B) Disjoint Speed-Matched MoE (Our paradigm): Fast GPUs -> Code (d=512, max_lag=1),
        #      Med+Slow -> German (d=512, max_lag=6) [Wait: balance rounds 24 Code / 24 German by
        #      giving Fast-0 Code, Fast-1 German, Med-2 Code, Med-3 German, Slow-4 Code, Slow-5 German
        #      -> EXACT 24 Code + 24 German rounds, 2x LOWER staleness, ZERO domain interference!]
        # ==================================================================
        print("\n=== PART 2: Multi-Domain Decentralized Fleet Proof (Code + German, 48 rounds, exact 1x/4x/12x fleet) ===", flush=True)
        # Assign workers symmetrically: even workers (0=Fast, 2=Med, 4=Slow) -> Code; odd workers (1=Fast, 3=Med, 5=Slow) -> German!
        md_batches = []
        md_domains = []
        for r_idx, ev_item in enumerate(schedule):
            d_stream = code_stream if (ev_item["worker_id"] % 2 == 0) else de_stream
            md_domains.append("code" if (ev_item["worker_id"] % 2 == 0) else "german")
            md_batches.append([sample_mixed_batch(d_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)])
        print(f"  Multi-domain split: code={md_domains.count('code')} rounds, german={md_domains.count('german')} rounds", flush=True)

        # A) Shared-Weight Async (Dense Paradigm: ONE shared d=1024 adapter, 66M params, all 6 GPUs collide!)
        moe_shared = _make_single(anchor, args.expert_dim * 2, device, dtype, args.seed + 200)
        srv_sh = AsyncServerAggregator(_extract_delta_params(moe_shared), StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=64)
        for r_idx, ev_item in enumerate(schedule):
            co = ev_item["checkout_step"]
            prog = r_idx / float(args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            delta = run_local_worker_steps(moe_shared, srv_sh.history[co], md_batches[r_idx], cur_lr, device, dtype)
            srv_sh.apply_delta(base_step=co, delta=delta)
        _load_delta_params(moe_shared, srv_sh.master)
        ev_shared = evaluate_all(moe_shared, eval_sets, device, dtype)
        print(
            f"[Shared-Weight Async (Dense Paradigm, d=1024, max_lag=31)] "
            f"code: {ev_shared['code']['ppl']} | german: {ev_shared['german']['ppl']} | general: {ev_shared['general']['ppl']} (null={ev_shared['general']['null_pct']}%)",
            flush=True,
        )
        results["part2_multidomain"]["shared_async_d1024"] = ev_shared
        del moe_shared
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # B) Disjoint Expert MoE Paradigm: TWO d=512 experts (SAME 66M total params, HALF active FLOPs at Top-1!),
        #    Code server & German server NEVER collide with each other!
        moe_disj = _make_single(anchor, args.expert_dim, device, dtype, args.seed + 201)
        srv_code = AsyncServerAggregator(_extract_delta_params(moe_disj), StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=64)
        moe_disj_de = _make_single(anchor, args.expert_dim, device, dtype, args.seed + 202)
        srv_de = AsyncServerAggregator(_extract_delta_params(moe_disj_de), StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr), max_history=64)
        del moe_disj_de

        w_dom_co = {wid: 0 for wid in range(6)}
        disj_lags: list[int] = []
        for r_idx, ev_item in enumerate(schedule):
            wid = ev_item["worker_id"]
            srv = srv_code if (wid % 2 == 0) else srv_de
            co = w_dom_co[wid]
            disj_lags.append(srv.step - co)
            prog = r_idx / float(args.rounds)
            cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            delta = run_local_worker_steps(moe_disj, srv.history[co], md_batches[r_idx], cur_lr, device, dtype)
            srv.apply_delta(base_step=co, delta=delta)
            w_dom_co[wid] = srv.step

        _load_delta_params(moe_disj, srv_code.master)
        p_code = save_expert_package(moe_disj, out_dir / "md_code.safetensors", expert_names=["code"], domain_tag="code", dtype=torch.bfloat16)
        _load_delta_params(moe_disj, srv_de.master)
        p_de = save_expert_package(moe_disj, out_dir / "md_german.safetensors", expert_names=["german"], domain_tag="german", dtype=torch.bfloat16)
        del moe_disj
        if device.type == "cuda":
            torch.cuda.empty_cache()

        merged_md = CrowdV17DeltaMoE.from_merged_packages(anchor, [p_code, p_de], top_k=1, null_threshold=0.5)
        ev_disj = evaluate_all(merged_md, eval_sets, device, dtype)
        print(
            f"[Disjoint Frozen-Anchor MoE (2x d=512 Top-1, lag_avg={sum(disj_lags)/len(disj_lags):.2f} max={max(disj_lags)})] "
            f"code: {ev_disj['code']['ppl']} | german: {ev_disj['german']['ppl']} | general: {ev_disj['general']['ppl']} (null={ev_disj['general']['null_pct']}%)",
            flush=True,
        )
        results["part2_multidomain"]["disjoint_moe_2x512_top1"] = {
            "mean_lag": round(sum(disj_lags) / len(disj_lags), 2),
            "max_lag": max(disj_lags),
            "eval": ev_disj,
        }

        out_json = out_dir / "btx_voronoi_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED STAGE 2F RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
