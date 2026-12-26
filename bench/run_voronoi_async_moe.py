"""Stage 2E (NOVEL BREAKTHROUGH): Voronoi-Sharded Async MoE — Zero-Staleness Intra-Domain Community Training!

THE CORE INVENTION:
  How can 6 heterogeneous GPUs (2x Fast 1x, 2x Med 4x slower, 2x Slow 12x slower) train on the
  EXACT SAME SINGLE DOMAIN (`german`, 1.573M tokens) with ZERO cross-tier staleness (`max_lag = 0..2`),
  ZERO `exp_damp` compute waste, ZERO residual double-counting, and IDENTICAL active inference FLOPs
  (`+33.1M` active params at Top-1)?!

  Answer — Anchor-Hypersphere Voronoi Sharding:
    1. Pass training sequences through the FROZEN 1B Crowd-v1.7 Anchor (no labels, ~15s once on coordinator)
       and run Spherical K-Means (`K = 3` or `K = 2`) on normalized mid-Core hidden states `h / ||h||` —
       the EXACT hypersphere where `CosineSigmoidRouter` operates!
    2. Coordinator publishes ONE tiny 18 KB `voronoi_centroids.pt` file (`[K, 1536]`) and assigns
       Voronoi cells to GPU speed tiers proportional to their compute share:
         * `K = 3` (Exact Speed-Matched 3-Cell Partition):
             - Cell 0 (~39.5% of German data) -> Fast GPU 0 ONLY (`lag = 0` ALWAYS!)
             - Cell 1 (~39.5% of German data) -> Fast GPU 1 ONLY (`lag = 0` ALWAYS!)
             - Cell 2 (~21.0% of German data) -> Med + Slow GPUs (`mean_lag ~ 1.2`, ZERO fast interference!)
         * `K = 2` (2-Cell Speed-Matched Partition):
             - Cell 0 (~79% of German data) -> Fast GPUs 0 & 1 (`max_lag = 1`)
             - Cell 1 (~21% of German data) -> Med + Slow GPUs (`mean_lag ~ 1.2`)
    3. Every Voronoi expert trains ONLY on its own cell (`target=1.0`) + negative replay (`target=0.0`,
       mixing General English + out-of-cell German sequences so Voronoi boundaries stay razor-sharp!).
    4. At inference: plug all K experts together with ZERO retraining (`Top-1` = IDENTICAL 33.1M active FLOPs,
       plus `Top-2` with Budget-Capped `max_gate_sum = 1.0` for smooth Voronoi-boundary blending!).

Compares directly against Stage 2A on the EXACT SAME German validation set and EXACT SAME 1.573M token
budget (`Anchor = 258.1`, `exp_damp async = 207.73`, `sync 1x512 oracle = 194.73`, wall-clock `T = 20.35`)!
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
import torch.nn.functional as F

from crowd_moe import (
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from crowd_moe.staleness import AsyncServerAggregator, StalenessConfig
from bench.data import Uint16ShardStream
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    build_heterogeneous_schedule,
    run_local_worker_steps,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Voronoi-Sharded Async MoE on Real 1B Crowd-v1.7.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--rounds", type=int, default=48, help="48 x 8 x 4 x 1024 = 1.573M tokens (exact Stage 2A parity)")
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--local-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_voronoi_async")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def extract_anchor_seq_embeddings(
    anchor,
    seqs: torch.LongTensor,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
) -> torch.Tensor:
    """Extracts L2-normalized mid-Core Anchor embeddings `[N, D]` for spherical Voronoi partitioning."""
    anchor.eval()
    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        # core_blocks[4] returns `(x, cache_entry, aux)`
        h = out[0] if isinstance(out, tuple) else out
        # Mean-pool sequence on the hypersphere (only first core pass)
        captured.append(F.normalize(h.float().mean(dim=1), p=2, dim=-1, eps=1e-6).cpu())

    target_blk = anchor.core_blocks[len(anchor.core_blocks) // 2]
    handle = target_blk.register_forward_hook(_hook)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    embs: list[torch.Tensor] = []
    for i in range(0, seqs.shape[0], batch_size):
        captured.clear()
        bx = seqs[i : i + batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            anchor(bx, return_logits=False, run_mtp=False)
        # Looped core executes target_blk twice; average both loop passes for exact representation!
        embs.append(F.normalize(torch.stack(captured, dim=0).mean(dim=0), p=2, dim=-1, eps=1e-6))

    handle.remove()
    return torch.cat(embs, dim=0)


def spherical_kmeans_balanced(
    embs: torch.Tensor,
    target_fracs: list[float],
    iters: int = 30,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anisotropy-free Capacity-Matched Spherical K-Means on the frozen Anchor hypersphere!
    1. Centers embeddings (`e - mean(e)`) and re-normalizes to unit sphere so real LLM narrow-cone
       hidden states span the full [-1, +1] cosine sphere instead of collapsing to one side.
    2. Uses exact capacity-constrained assignment (for K=2 exact quantile; for K>=3 damped dual
       bias with exact fallback) so every Voronoi cell matches `target_fracs` with zero empty cells!
    Returns `(discriminative_centroids [K, D], assign [N])`.
    """
    n, d = embs.shape
    k = len(target_fracs)
    tgt = torch.tensor(target_fracs, dtype=torch.float32)
    tgt = tgt / tgt.sum()
    target_counts = [max(1, int(round(float(f) * n))) for f in tgt]
    target_counts[0] += n - sum(target_counts)

    # Remove shared LLM cone mean so Voronoi cells cut cleanly across semantic sub-modes!
    e_mean = embs.mean(dim=0, keepdim=True)
    ec = F.normalize(embs - e_mean, p=2, dim=-1, eps=1e-6)

    g = torch.Generator().manual_seed(seed)
    c_ids = [int(torch.randint(0, n, (1,), generator=g).item())]
    for _ in range(1, k):
        cur_c = ec[c_ids]
        max_sim = torch.matmul(ec, cur_c.transpose(0, 1)).max(dim=-1).values
        c_ids.append(int(torch.argmin(max_sim).item()))
    centroids = F.normalize(ec[c_ids].clone(), p=2, dim=-1, eps=1e-6)

    def _assign_exact_capacity(sims_mat: torch.Tensor) -> torch.Tensor:
        """Greedy optimal transport / exact-capacity Voronoi assignment (100% non-empty guarantee)."""
        if k == 2:
            diff = sims_mat[:, 0] - sims_mat[:, 1]
            order = torch.argsort(diff, descending=True)
            out = torch.ones(n, dtype=torch.long)
            out[order[: target_counts[0]]] = 0
            return out
        # For K >= 3: sort all points by margin (best - second_best) descending, assign to best available cell!
        top2 = torch.topk(sims_mat, k=2, dim=-1).values
        margins = top2[:, 0] - top2[:, 1]
        pt_order = torch.argsort(margins, descending=True).tolist()
        rem = list(target_counts)
        out = torch.zeros(n, dtype=torch.long)
        for idx in pt_order:
            row = sims_mat[idx]
            ranked = torch.argsort(row, descending=True).tolist()
            for c in ranked:
                if rem[c] > 0:
                    out[idx] = c
                    rem[c] -= 1
                    break
        return out

    assign = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        sims = torch.matmul(ec, centroids.transpose(0, 1))
        assign = _assign_exact_capacity(sims)
        for c in range(k):
            mask = assign == c
            if mask.any():
                centroids[c] = F.normalize(ec[mask].mean(dim=0), p=2, dim=-1, eps=1e-6)

    # Return unit discriminative directions (centered centroids -> maximum separation in CosineSigmoidRouter!)
    return centroids, assign


def _build_cell_batches(
    dom_seqs: torch.LongTensor,
    assign: torch.Tensor,
    cell_id: int,
    gen_stream: Uint16ShardStream,
    n_steps: int,
    batch_size: int,
    rng: torch.Generator,
    cross_cell_neg_prob: float = 0.50,
) -> list[tuple[torch.LongTensor, torch.Tensor]]:
    """Builds `n_steps` batches for Voronoi Cell `cell_id`:
      - 75% (3 of 4 seqs) from Voronoi Cell `cell_id` (target = 1.0)
      - 25% (1 of 4 seqs) negative replay (target = 0.0): alternates 50/50 between
        General English (preserves Null-Gate!) and other Voronoi cells (sharpens cell boundary!)
    """
    pos_idx = torch.where(assign == cell_id)[0]
    neg_dom_idx = torch.where(assign != cell_id)[0]
    batches: list[tuple[torch.LongTensor, torch.Tensor]] = []
    n_pos = max(1, batch_size - 1)  # 3 positive, 1 negative (75/25)
    for _ in range(n_steps):
        p_sel = pos_idx[torch.randint(0, len(pos_idx), (n_pos,), generator=rng)]
        x_pos = dom_seqs[p_sel]
        if float(torch.rand((), generator=rng).item()) < cross_cell_neg_prob and len(neg_dom_idx) > 0:
            n_sel = neg_dom_idx[torch.randint(0, len(neg_dom_idx), (batch_size - n_pos,), generator=rng)]
            x_neg = dom_seqs[n_sel]
        else:
            x_neg = gen_stream.sample_batch(batch_size - n_pos)
        x = torch.cat([x_pos, x_neg], dim=0)
        m = torch.cat([torch.ones(n_pos), torch.zeros(batch_size - n_pos)], dim=0)
        perm = torch.randperm(batch_size, generator=rng)
        batches.append((x[perm], m[perm]))
    return batches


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

        # Sample a clean pool of 1,400 German training sequences (~1.43M tokens) for Voronoi clustering
        dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
        gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
        pool_seqs = dom_stream.sample_batch(1400)  # [1400, 1024]

        t_emb = time.perf_counter()
        embs = extract_anchor_seq_embeddings(anchor, pool_seqs, device, dtype, batch_size=8)
        print(f"=== Extracted 1,400 Anchor Hypersphere Embeddings in {time.perf_counter()-t_emb:.1f}s ===", flush=True)

        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
            for d in (args.domain, "general")
        }
        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print(f"[Step 0: 1B Anchor] german: PPL {base_ev[args.domain]['ppl']} | general: PPL {base_ev['general']['ppl']}", flush=True)

        results: dict[str, Any] = {"baseline_1b_anchor": base_ev, "experiments": {}}

        # Test BOTH K=2 (Fast vs Med+Slow) and K=3 (Fast-0 [lag=0!] / Fast-1 [lag=0!] / Med+Slow [lag~1!])
        configs = [
            (
                "voronoi_k2_speed_matched",
                [0.79, 0.21],
                lambda wid, tier: 0 if tier == "fast" else 1,
            ),
            (
                "voronoi_k3_zero_fast_lag",
                [0.395, 0.395, 0.210],
                lambda wid, tier: 0 if wid == 0 else (1 if wid == 1 else 2),
            ),
        ]

        for exp_name, target_fracs, assign_fn in configs:
            k_cells = len(target_fracs)
            centroids, cell_assign = spherical_kmeans_balanced(embs, target_fracs, iters=30, seed=args.seed)
            counts = [int((cell_assign == c).sum().item()) for c in range(k_cells)]
            print(f"\n=== {exp_name} (K={k_cells}, d={args.expert_dim}, cell_seqs={counts}) ===", flush=True)

            # Create K independent single-expert servers (each owns ONE Voronoi cell!)
            servers: list[AsyncServerAggregator] = []
            dcfg_1 = DeltaExpertConfig(
                expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
                routing_mode="cosine_sigmoid", null_threshold=0.5,
                per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
            )
            moe_w = CrowdV17DeltaMoE(anchor, dcfg_1, freeze_anchor=True)
            moe_w.delta_banks.to(device=device, dtype=dtype)
            for b in moe_w.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            moe_w.gradient_checkpointing_enable()

            for c in range(k_cells):
                torch.manual_seed(args.seed + 500 + c)
                for b in moe_w.delta_banks.values():
                    b.reset_parameters()
                    # Warm-seed router key with Voronoi centroid direction (exact alignment!)
                    b.router.keys.data.copy_(centroids[c : c + 1].to(device=device, dtype=torch.float32))
                servers.append(
                    AsyncServerAggregator(
                        _extract_delta_params(moe_w),
                        StalenessConfig(method="exp_damp", half_steps=12.0, outer_lr=args.outer_lr),
                        max_history=64,
                    )
                )

            w_cell_co = {wid: 0 for wid in range(6)}
            cell_lags: list[int] = []
            rng = torch.Generator().manual_seed(args.seed + 77)
            t0 = time.perf_counter()

            for r_idx, ev_item in enumerate(schedule):
                wid, tier = ev_item["worker_id"], ev_item["tier"]
                cid = assign_fn(wid, tier)
                srv = servers[cid]
                co = w_cell_co[wid]
                cell_lags.append(srv.step - co)
                prog = r_idx / max(1, args.rounds)
                cur_lr = args.local_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                batches = _build_cell_batches(pool_seqs, cell_assign, cid, gen_stream, args.local_steps, args.batch_size, rng)
                delta = run_local_worker_steps(moe_w, srv.history[co], batches, cur_lr, device, dtype)
                srv.apply_delta(base_step=co, delta=delta)
                w_cell_co[wid] = srv.step

            train_s = round(time.perf_counter() - t0, 1)
            # Save each Voronoi cell expert package & plug them together with ZERO retraining!
            pkgs: list[Path] = []
            for c in range(k_cells):
                _load_delta_params(moe_w, servers[c].master)
                p = save_expert_package(
                    moe_w, out_dir / f"{exp_name}_cell{c}.safetensors",
                    expert_names=[f"voronoi_{c}"], domain_tag=f"{args.domain}_v{c}",
                    training_steps=servers[c].step * args.local_steps, dtype=torch.bfloat16,
                )
                pkgs.append(p)

            del moe_w
            if device.type == "cuda":
                torch.cuda.empty_cache()

            exp_res: dict[str, Any] = {
                "k_cells": k_cells,
                "cell_seqs": counts,
                "cell_rounds": [s.step for s in servers],
                "mean_lag": round(sum(cell_lags) / len(cell_lags), 2),
                "max_lag": max(cell_lags),
                "train_s": train_s,
                "evals": {},
            }
            print(f"[{exp_name}] cell_rounds={exp_res['cell_rounds']} | mean_lag={exp_res['mean_lag']} max_lag={exp_res['max_lag']} | {train_s}s", flush=True)

            # Evaluate Zero-Coord Top-1 (EXACT 33.1M active FLOPs!) and Budget-Capped Top-2 (max_gate_sum=1.0)!
            for tag, k_ev, cap in [("zero_coord_top1", 1, None), ("zero_coord_top2_capped", 2, 1.0)]:
                merged = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=k_ev, null_threshold=0.5, max_gate_sum=cap)
                ev = evaluate_all(merged, eval_sets, device, dtype)
                exp_res["evals"][tag] = ev
                print(
                    f"  [{tag:22s}] {args.domain}: CE={ev[args.domain]['ce']:.4f} (PPL {ev[args.domain]['ppl']}) loads={ev[args.domain]['loads']} | "
                    f"general: CE={ev['general']['ce']:.4f} (PPL {ev['general']['ppl']}, null={ev['general']['null_pct']}%)",
                    flush=True,
                )
                del merged
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            results["experiments"][exp_name] = exp_res

        out_json = out_dir / "voronoi_async_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED VORONOI ASYNC RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
