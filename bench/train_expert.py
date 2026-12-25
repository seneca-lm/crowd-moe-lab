"""Isolated Async Expert Trainer (Phase 1 Option A & Phase 2 Affinity-Subset MoE).

Features:
  - Freezes the Crowd-v1.7 Anchor 100% (`requires_grad=False`)
  - Trains 1 Delta Expert (Option A) or a local M-expert Affinity Subset (Phase 2)
  - Supports 80% domain + 20% base replay mixing with contrastive Cosine-Sigmoid routing
  - Supports Stochastic Anchor Dropout, per-loop alpha, Engram CPU offload, and grad checkpointing
  - Supports fast Router-Only Calibration mode (`--router-only-calibrate`) on merged packages
  - Respects SENECA `gpu*.lock` POSIX locks (`--gpu-lock-dir`) so live cross-checks never collide
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import torch

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from bench.data import SyntheticDomainStream, Uint16ShardStream, sample_mixed_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an async Crowd-v1.7 Delta Expert or Affinity Subset.")
    p.add_argument("--preset", choices=["tiny", "mini_85m", "v17_1b", "config"], default="mini_85m")
    p.add_argument("--config-json", type=str, default=None, help="Path to Crowd-v1.7 config.json when --preset=config")
    p.add_argument("--anchor-model", type=str, default=None, help="Path to model_bf16.safetensors")
    p.add_argument("--anchor-engram", type=str, default=None, help="Path to engram_bf16.safetensors")

    p.add_argument("--domain-name", type=str, default="code")
    p.add_argument("--domain-shard", type=str, default=None, help="uint16 .bin shard for target domain")
    p.add_argument("--replay-shard", type=str, default=None, help="uint16 .bin shard for general replay (20%)")
    p.add_argument("--synthetic-domain-id", type=int, default=0, help="Used when --domain-shard is omitted")
    p.add_argument("--domain-ratio", type=float, default=0.80)

    # Expert & Router hyperparameters
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--num-local-experts", type=int, default=1)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--global-id-start", type=int, default=0)
    p.add_argument("--routing-mode", choices=["cosine_sigmoid", "masked_softmax"], default="cosine_sigmoid")
    p.add_argument("--null-threshold", type=float, default=0.5)
    p.add_argument("--per-loop-alpha", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--anchor-dropout", type=float, default=0.30)
    p.add_argument("--router-loss-weight", type=float, default=0.25)

    # Optional Router-Only Calibration starting from merged packages
    p.add_argument("--merge-packages", nargs="*", default=None, help="Existing .safetensors packages to load/calibrate")
    p.add_argument("--router-only-calibrate", action="store_true", help="Freeze expert MLPs and calibrate router only")

    # Optimization & runtime
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gate-lr", type=float, default=2e-3)
    p.add_argument("--router-lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="bf16")
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda:0 | cuda:1")
    p.add_argument("--engram-cpu-offload", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # SENECA-safe GPU lock & output
    p.add_argument("--gpu-lock-dir", type=str, default=None, help="e.g. /home/drluc/seneca-v17-falcon")
    p.add_argument("--gpu-lock-wait", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=str, required=True, help="Output .safetensors path for trained expert package")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def _resolve_device(arg: str) -> tuple[torch.device, int | None]:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0"), 0
        return torch.device("cpu"), None
    dev = torch.device(arg)
    idx = dev.index if dev.type == "cuda" else None
    if dev.type == "cuda" and idx is None:
        idx = 0
    return dev, idx


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu" and name == "fp16":
        return torch.float32
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def _build_anchor_config(args: argparse.Namespace) -> CrowdV17Config:
    if args.preset == "tiny":
        return CrowdV17Config.tiny_test()
    if args.preset == "mini_85m":
        return CrowdV17Config.mini_85m()
    if args.preset == "v17_1b":
        return CrowdV17Config()
    if args.config_json is None:
        raise ValueError("--config-json is required when --preset=config")
    return CrowdV17Config.from_json(args.config_json)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device, gpu_idx = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=args.gpu_lock_wait)
        if (args.gpu_lock_dir is not None and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = _build_anchor_config(args)
        anchor = CrowdV17Anchor(cfg)
        if args.anchor_model is not None:
            anchor.load_split_safetensors(args.anchor_model, args.anchor_engram, strict_core=True)

        anchor.to(device=device, dtype=dtype)
        if args.engram_cpu_offload:
            anchor.set_engram_cpu_offload(True)

        if args.merge_packages:
            model = CrowdV17DeltaMoE.from_merged_packages(
                anchor,
                args.merge_packages,
                top_k=args.top_k,
                null_threshold=args.null_threshold,
                anchor_dropout_p=0.0 if args.router_only_calibrate else args.anchor_dropout,
            )
            if args.router_only_calibrate:
                model.set_router_only_mode(True)
        else:
            global_ids = list(range(args.global_id_start, args.global_id_start + args.num_local_experts))
            dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim,
                num_local_experts=args.num_local_experts,
                top_k=min(args.top_k, args.num_local_experts),
                routing_mode=args.routing_mode,
                null_threshold=args.null_threshold,
                per_loop_alpha=args.per_loop_alpha,
                anchor_dropout_p=args.anchor_dropout,
            )
            model = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True, global_expert_ids=global_ids)
            model.delta_banks.to(device=device, dtype=dtype)
            for bank in model.delta_banks.values():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()

        if args.grad_ckpt:
            model.gradient_checkpointing_enable()

        summary = model.param_and_vram_summary()
        print(f"[setup] device={device} dtype={dtype} summary={json.dumps(summary)}", flush=True)

        if args.domain_shard is not None:
            dom_stream = Uint16ShardStream(args.domain_shard, seq_len=args.seq_len, seed=args.seed)
            rep_stream = (
                Uint16ShardStream(args.replay_shard, seq_len=args.seq_len, seed=args.seed + 17)
                if args.replay_shard
                else None
            )
        else:
            dom_stream = SyntheticDomainStream(args.synthetic_domain_id, cfg.vocab_size, args.seq_len, seed=args.seed)
            rep_stream = SyntheticDomainStream(-1, cfg.vocab_size, args.seq_len, seed=args.seed + 17)

        opt = torch.optim.AdamW(
            model.get_expert_optimizer_groups(
                weight_lr=args.lr,
                gate_lr=args.gate_lr,
                router_lr=args.router_lr,
                weight_decay=args.weight_decay,
            )
        )

        model.train()
        t0 = time.perf_counter()
        history: list[dict[str, float]] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for step in range(1, args.steps + 1):
            x, dom_mask = sample_mixed_batch(dom_stream, rep_stream, args.batch_size, args.domain_ratio)
            x = x.to(device)
            dom_mask = dom_mask.to(device)

            opt.zero_grad(set_to_none=True)
            use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = model(
                    input_ids=x,
                    labels=x,
                    return_logits=False,
                    domain_targets=dom_mask if args.num_local_experts == 1 else None,
                    router_loss_weight=args.router_loss_weight,
                )
            assert out.loss is not None
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.delta_banks.parameters() if p.requires_grad], max_norm=1.0
            )
            opt.step()
            model.step_load_balance()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                elapsed = max(1e-6, time.perf_counter() - t0)
                tok_s = (step * args.batch_size * args.seq_len) / elapsed
                rstats = model.routing_stats()
                rec = {
                    "step": step,
                    "loss": float(out.loss.item()),
                    "router_aux": float(out.router_aux_loss.item()) if out.router_aux_loss is not None else 0.0,
                    "tok_s": round(tok_s, 1),
                    "active_frac": round(rstats.get("avg_active_fraction", 0.0), 3),
                    "abs_tanh_alpha": round(rstats.get("avg_abs_tanh_alpha", 0.0), 4),
                }
                history.append(rec)
                print(
                    f"[step {step:4d}/{args.steps}] loss={rec['loss']:.4f} aux={rec['router_aux']:.4f} "
                    f"alpha={rec['abs_tanh_alpha']:.4f} act={rec['active_frac']:.2f} tok/s={rec['tok_s']}",
                    flush=True,
                )

        peak_mib = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            if device.type == "cuda"
            else 0.0
        )
        out_path = save_expert_package(
            model,
            args.out,
            expert_names=[f"{args.domain_name}_{i}" for i in range(model.delta_config.num_local_experts)],
            domain_tag=args.domain_name,
            training_steps=args.steps,
            dtype=torch.bfloat16 if dtype == torch.bfloat16 else torch.float32,
            extra={"final_loss": history[-1]["loss"] if history else None, "peak_vram_mib": peak_mib},
        )
        metrics_path = out_path.with_suffix(".metrics.json")
        metrics_path.write_text(
            json.dumps({"summary": summary, "peak_vram_mib": peak_mib, "history": history}, indent=2),
            encoding="utf-8",
        )
        size_mb = out_path.stat().st_size / 1e6
        print(f"[done] saved {out_path} ({size_mb:.2f} MB), peak_vram={peak_mib} MiB", flush=True)


if __name__ == "__main__":
    main()
