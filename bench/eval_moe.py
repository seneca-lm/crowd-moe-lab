"""Side-by-side Evaluator: Frozen Anchor vs. Single Experts vs. Plug-and-Play Merged MoE.

Measures Perplexity, CE Loss, Expert Activation %, and Null-Gate % across individual domain shards
and mixed Cross-Domain prompts.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from typing import Any

import torch

from crowd_moe import CrowdV17Anchor, CrowdV17Config, CrowdV17DeltaMoE, GpuFileLock
from bench.data import SyntheticDomainStream, Uint16ShardStream


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Frozen Anchor vs Merged Plug-and-Play Crowd-v1.7 MoE.")
    p.add_argument("--preset", choices=["tiny", "mini_85m", "v17_1b", "config"], default="mini_85m")
    p.add_argument("--config-json", type=str, default=None)
    p.add_argument("--anchor-model", type=str, default=None)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--experts", nargs="+", required=True, help="List of .safetensors expert packages to merge")
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--null-threshold", type=float, default=0.5)
    p.add_argument(
        "--eval-shards",
        nargs="*",
        default=None,
        help="Named eval shards in `name=path.bin` format (omit for synthetic domains 0,1,general,cross)",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--engram-cpu-offload", action="store_true")
    p.add_argument("--gpu-lock-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=None)
    return p.parse_args()


@torch.no_grad()
def eval_stream(
    model: CrowdV17DeltaMoE,
    batches: list[torch.LongTensor],
    device: torch.device,
    disable_experts: bool = False,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    null_fracs: list[float] = []
    loads: list[list[float]] = []

    for x in batches:
        x = x.to(device)
        out = model(input_ids=x, labels=x, return_logits=False, disable_experts=disable_experts)
        assert out.loss is not None
        losses.append(float(out.loss.item()))
        if not disable_experts:
            rs = model.routing_stats()
            if rs:
                null_fracs.append(rs["avg_null_fraction"])
                loads.append(rs["avg_per_expert_load"])

    mean_loss = sum(losses) / max(1, len(losses))
    mean_load = (
        [round(sum(row[i] for row in loads) / len(loads), 3) for i in range(len(loads[0]))]
        if loads
        else []
    )
    return {
        "ce_loss": round(mean_loss, 4),
        "ppl": round(math.exp(min(mean_loss, 20.0)), 3),
        "null_frac": round(sum(null_fracs) / len(null_fracs), 3) if null_fracs else 1.0,
        "expert_loads": mean_load,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    gpu_idx = device.index if device.type == "cuda" else None
    if device.type == "cuda" and gpu_idx is None:
        gpu_idx = 0
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir is not None and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        if args.preset == "tiny":
            cfg = CrowdV17Config.tiny_test()
        elif args.preset == "mini_85m":
            cfg = CrowdV17Config.mini_85m()
        elif args.preset == "v17_1b":
            cfg = CrowdV17Config()
        else:
            assert args.config_json is not None
            cfg = CrowdV17Config.from_json(args.config_json)

        anchor = CrowdV17Anchor(cfg)
        if args.anchor_model is not None:
            anchor.load_split_safetensors(args.anchor_model, args.anchor_engram, strict_core=True)
        anchor.to(device=device, dtype=dtype)
        if args.engram_cpu_offload:
            anchor.set_engram_cpu_offload(True)

        moe = CrowdV17DeltaMoE.from_merged_packages(
            anchor,
            args.experts,
            top_k=args.top_k,
            null_threshold=args.null_threshold,
        )

        # Prepare deterministic eval batches
        eval_sets: dict[str, list[torch.LongTensor]] = {}
        if args.eval_shards:
            for spec in args.eval_shards:
                name, path = spec.split("=", 1)
                stream = Uint16ShardStream(path, seq_len=args.seq_len, seed=1234)
                eval_sets[name] = stream.sequential_batches(args.batch_size, max_batches=args.batches)
        else:
            for name, dom_id in [("domain_0", 0), ("domain_1", 1), ("general", -1), ("cross_0_1", -2)]:
                s = SyntheticDomainStream(dom_id, cfg.vocab_size, args.seq_len, seed=1234)
                eval_sets[name] = [s.sample_batch(args.batch_size) for _ in range(args.batches)]

        results: dict[str, Any] = {"summary": moe.param_and_vram_summary(), "domains": {}}
        print(f"\n| Eval Set | Anchor CE | Merged MoE CE | Delta CE | Null-Gate % | Expert Loads |")
        print(f"| :--- | :---: | :---: | :---: | :---: | :--- |")
        for name, batches in eval_sets.items():
            base_res = eval_stream(moe, batches, device, disable_experts=True)
            moe_res = eval_stream(moe, batches, device, disable_experts=False)
            delta_ce = round(moe_res["ce_loss"] - base_res["ce_loss"], 4)
            results["domains"][name] = {"anchor": base_res, "merged_moe": moe_res, "delta_ce": delta_ce}
            print(
                f"| {name} | {base_res['ce_loss']:.4f} | {moe_res['ce_loss']:.4f} | "
                f"{delta_ce:+.4f} | {moe_res['null_frac']*100:.1f}% | {moe_res['expert_loads']} |"
            )

        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
