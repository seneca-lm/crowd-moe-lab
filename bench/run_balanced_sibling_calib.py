"""Stage 4B (60-second follow-up): Class-Balanced Contrastive Router Calibration on Saved 5-Domain Experts.

Loads the 5 already-trained isolated `.safetensors` experts from Stage 4 (`code_python`, `code_other`,
`math`, `science`, `german`) and runs 120 steps (~60s) of class-balanced multi-label contrastive router
calibration (`pos_weight = 5.0` on the active domain column, `0.0` on siblings & general replay) +
Budget-Capped `max_gate_sum = 1.0`! Verifies that we get BOTH:
  - Clean sibling separation (`code_python` vs `code_other`, `math` vs `science`) matching/beating solo PPL
  - Preserved General English Null-Gate (`>80%` Anchor-only, PPL <= Anchor)!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from crowd_moe import CrowdV17Config, CrowdV17DeltaMoE, GpuFileLock
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Class-Balanced Contrastive Router Calibration on Saved 5-Domain Experts.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--pkg-dir", type=str, default="runs/v17_1b_sibling_5domain")
    p.add_argument("--calib-steps", type=int, default=140)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=12)
    p.add_argument("--pos-weight", type=float, default=5.0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-json", type=str, default="runs/v17_1b_sibling_5domain/balanced_calib_results.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    pkg_dir = Path(args.pkg_dir)
    domains = ["code_python", "code_other", "math", "science", "german"]
    pkgs = [pkg_dir / f"exp_{d}.safetensors" for d in domains]

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)
        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=42)
        dom_streams = [Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=42 + 13 * i) for i, d in enumerate(domains)]

        eval_sets = {
            d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.micro_batch, max_batches=args.eval_batches)
            for d in domains + ["general"]
        }
        if (data_dir / "cross_val.bin").exists():
            eval_sets["cross"] = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)

        moe = CrowdV17DeltaMoE.from_merged_packages(
            anchor, pkgs, top_k=2, null_threshold=0.5, anchor_dropout_p=0.0, max_gate_sum=1.0
        )
        moe.set_router_only_mode(True)
        for bank in moe.delta_banks.values():
            bank.router.multi_label_pos_weight = float(args.pos_weight)
        moe.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(moe.get_expert_optimizer_groups(router_lr=2.5e-3))

        t0 = time.perf_counter()
        moe.train()
        for step in range(1, args.calib_steps + 1):
            d_idx = (step - 1) % len(domains)
            x, m = sample_mixed_batch(dom_streams[d_idx], gen_train, args.micro_batch, domain_ratio=0.80)
            x, m = x.to(device), m.to(device)
            b_sz, seq_l = x.shape

            opt.zero_grad(set_to_none=True)
            tgt_5 = torch.zeros((b_sz, seq_l, len(domains)), device=device, dtype=torch.float32)
            tgt_5[m > 0.5, :, d_idx] = 1.0

            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe(x, labels=x, return_logits=False, domain_targets=tgt_5, router_loss_weight=0.35)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
            opt.step()

        elapsed = round(time.perf_counter() - t0, 1)
        ev = evaluate_all(moe, eval_sets, device, dtype)
        print(f"\n=== 5-Expert Class-Balanced Contrastive Calibration (+{args.calib_steps} steps, pos_w={args.pos_weight}, {elapsed}s) ===", flush=True)
        for dn, v in ev.items():
            print(f"  {dn:12s}: PPL {base_ev[dn]['ppl']:6.2f} -> {v['ppl']:6.2f} | null={v['null_pct']:4.1f}% | loads={v['loads']}", flush=True)

        out_p = Path(args.out_json)
        out_p.write_text(json.dumps({"calib_steps": args.calib_steps, "pos_weight": args.pos_weight, "elapsed_s": elapsed, "eval": ev}, indent=2), encoding="utf-8")
        print(f"=== SAVED TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
