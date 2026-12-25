"""Cross-GPU SENECA Lab / CrowdGPT Hardware Probe for Crowd-v1.7 Delta MoE.

Designed to be run directly on volunteer GPUs (AMD ROCm, NVIDIA CUDA, Apple MPS, CPU) to verify:
  - Peak Training & Inference VRAM (with Engram CPU offload & gradient checkpointing)
  - Tokens/second throughput (forward + backward)
  - Step-0 bit-exact identity against Frozen Crowd-v1.7 Anchor
  - Optional Phase-2 Affinity-Subset memory footprint (e.g., 64 local d=64 experts)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import platform
import time

import torch

from crowd_moe import CrowdV17Anchor, CrowdV17Config, CrowdV17DeltaMoE, DeltaExpertConfig, GpuFileLock


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-GPU VRAM, throughput & parity probe for Crowd-v1.7 MoE.")
    p.add_argument("--preset", choices=["tiny", "mini_85m", "v17_1b"], default="v17_1b")
    p.add_argument("--mode", choices=["option_a_single", "phase2_subset64"], default="option_a_single")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--engram-cpu-offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gpu-lock-dir", type=str, default=None)
    p.add_argument("--out-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        "cuda:0" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir is not None and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = (
            CrowdV17Config.tiny_test() if args.preset == "tiny"
            else (CrowdV17Config.mini_85m() if args.preset == "mini_85m" else CrowdV17Config())
        )
        if args.mode == "option_a_single":
            exp_dim = 512 if args.preset == "v17_1b" else (128 if args.preset == "mini_85m" else 32)
            dcfg = DeltaExpertConfig(expert_dim=exp_dim, num_local_experts=1, top_k=1)
        else:
            dcfg = DeltaExpertConfig(expert_dim=64, num_local_experts=64, top_k=16, anchor_dropout_p=0.1)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        anchor = CrowdV17Anchor(cfg).to(device=device, dtype=dtype)
        if args.engram_cpu_offload:
            anchor.set_engram_cpu_offload(True)

        model = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
        model.delta_banks.to(device=device, dtype=dtype)
        for bank in model.delta_banks.values():
            bank.alpha.data = bank.alpha.data.float()
            bank.router.keys.data = bank.router.keys.data.float()
            bank.router.bias.data = bank.router.bias.data.float()

        # Verify Step-0 identity before training
        model.eval()
        probe_x = torch.randint(4, min(cfg.vocab_size, 1024), (1, min(64, args.seq_len)), device=device)
        with torch.no_grad():
            ref_logits = model(probe_x, disable_experts=True).logits
            moe_logits = model(probe_x, disable_experts=False).logits
        step0_diff = float((ref_logits - moe_logits).abs().max().item())

        if args.grad_ckpt:
            model.gradient_checkpointing_enable()
        model.train()
        opt = torch.optim.AdamW(model.get_expert_optimizer_groups())

        step_times: list[float] = []
        for _ in range(args.steps):
            x = torch.randint(4, cfg.vocab_size, (args.batch_size, args.seq_len), device=device)
            dom = torch.ones(args.batch_size, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = model(
                    x,
                    labels=x,
                    return_logits=False,
                    domain_targets=dom if dcfg.num_local_experts == 1 else None,
                )
            assert out.loss is not None
            out.loss.backward()
            opt.step()
            model.step_load_balance()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - t0)

        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
        steady_s = sum(step_times[1:]) / max(1, len(step_times) - 1) if len(step_times) > 1 else step_times[0]
        tok_s = round((args.batch_size * args.seq_len) / max(1e-6, steady_s), 1)

        report = {
            "platform": platform.system(),
            "torch": torch.__version__,
            "backend": "ROCm" if getattr(torch.version, "hip", None) else ("CUDA" if device.type == "cuda" else "CPU"),
            "device_name": gpu_name,
            "preset": args.preset,
            "mode": args.mode,
            "dtype": args.dtype,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "engram_cpu_offload": args.engram_cpu_offload,
            "grad_ckpt": args.grad_ckpt,
            "step0_max_diff": step0_diff,
            "peak_alloc_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
            "steady_step_s": round(steady_s, 3),
            "tok_per_s": tok_s,
            "model_summary": model.param_and_vram_summary(
                total_global_experts=1024 if args.mode == "phase2_subset64" else 1
            ),
        }
        print(json.dumps(report, indent=2), flush=True)
        if args.out_json:
            from pathlib import Path

            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
