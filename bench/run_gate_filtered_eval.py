"""Quick 30-second verification: Gate-Filtered 3-Cluster (176 Global Experts) Phase-2 Merge.

Demonstrates what happens in Stage 5 (`runs/v17_1b_4cluster_208`) when the Holdout Quality Gate
automatically rejects the overfit `science` cluster (80.77 > 72.04 Anchor) and unmasks only
the 3 gate-approved clusters (`code`, `math`, `german`).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from crowd_moe import (
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    average_subset_packages,
)
from bench.data import Uint16ShardStream
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, default="runs/domains_65k_big")
    p.add_argument("--cluster-dir", type=str, default="runs/v17_1b_4cluster_208")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    with lock_ctx:
        anchor = load_1b_anchor(CrowdV17Config(), args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)
        dd = Path(args.data_dir)
        cdir = Path(args.cluster_dir)
        eval_sets = {
            d: Uint16ShardStream(dd / f"{d}_val.bin", seq_len=1024, seed=9999).sequential_batches(4, max_batches=14)
            for d in ["code", "math", "german", "general", "cross"]
        }
        base = evaluate_all(anchor, eval_sets, device, dtype)

        pkgs = [
            cdir / "cluster_0_code.safetensors",
            cdir / "cluster_1_math.safetensors",
            cdir / "cluster_3_german.safetensors",
        ]
        meta, tens = average_subset_packages(pkgs)
        out: dict[str, dict] = {"n_global": len(meta.global_expert_ids)}
        for tag, k_eval, cap in [("top8", 8, None), ("top16_capped", 16, 8.0)]:
            m = CrowdV17DeltaMoE(
                anchor,
                DeltaExpertConfig(
                    expert_dim=64, num_local_experts=len(meta.global_expert_ids), top_k=k_eval,
                    routing_mode="cosine_sigmoid", null_threshold=0.5, max_gate_sum=cap,
                    per_loop_alpha=True, anchor_dropout_p=0.0,
                ),
                freeze_anchor=True,
                global_expert_ids=meta.global_expert_ids,
            )
            m.delta_banks.to(device=device, dtype=dtype)
            for b in m.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            m.load_merged_tensors(tens, global_expert_ids=meta.global_expert_ids)
            ev = evaluate_all(m, eval_sets, device, dtype)
            out[tag] = {}
            print(f"\n=== Gate-Filtered 3-Cluster ({len(meta.global_expert_ids)} Global Experts) {tag} ===", flush=True)
            for d in ["code", "math", "german", "general", "cross"]:
                out[tag][d] = {"anchor": base[d]["ppl"], "merged": ev[d]["ppl"], "null_pct": ev[d]["null_pct"]}
                print(f"  {d:8s}: PPL {base[d]['ppl']:6.2f} -> {ev[d]['ppl']:6.2f} | null={ev[d]['null_pct']:4.1f}%", flush=True)
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_p = cdir / "gate_filtered_3cluster.json"
        out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"=== SAVED TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
