"""Real 1B Crowd-v1.7 Option-A Experiment (LoRA-style Zero-Init `down_proj=0`).

Runs cleanly on 1x GPU (respecting SENECA `gpu*.lock`):
  1. Loads a REAL pre-trained 1B Crowd-v1.7 checkpoint (`model_bf16.safetensors` + `engram_bf16.safetensors`).
  2. Evaluates Baseline 0 (Frozen 1B Crowd-v1.7 Anchor) on held-out 65k BPE Code/Math/German/General/Cross sets.
  3. Independently trains 3 async 66.1 MB (`d=512`) Delta Experts (Code, Math, German) on 80/20 mixes.
  4. Evaluates each single expert solo (capacity check) AND Zero-Coord Plug-and-Play Merged MoE (Top-1 & Top-2).
  5. Evaluates +100-step Router-Only Calibration (experts frozen).
  6. Optionally runs Compute/Token-Matched Dense Continuation on a fresh reload of the exact same 1B checkpoint!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from bench.data import Uint16ShardStream, sample_mixed_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real 1B Crowd-v1.7 Option A async expert benchmark.")
    p.add_argument("--anchor-model", type=str, required=True, help="Path to 1B model_bf16.safetensors")
    p.add_argument("--anchor-engram", type=str, default=None, help="Path to 1B engram_bf16.safetensors")
    p.add_argument("--data-dir", type=str, required=True, help="Directory created by bench.prepare_domains")
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--expert-steps", type=int, default=200)
    p.add_argument("--calib-steps", type=int, default=100)
    p.add_argument("--dense-steps", type=int, default=300, help="0 to skip dense continuation comparison")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--eval-batches", type=int, default=18)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--router-lr", type=float, default=3e-3)
    p.add_argument("--anchor-dropout", type=float, default=0.20)
    p.add_argument("--engram-cpu-offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_option_a")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def evaluate_all(
    model: CrowdV17Anchor | CrowdV17DeltaMoE,
    eval_sets: dict[str, list[torch.LongTensor]],
    device: torch.device,
    dtype: torch.dtype,
    disable_experts: bool = False,
) -> dict[str, dict[str, Any]]:
    model.eval()
    is_moe = isinstance(model, CrowdV17DeltaMoE)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    res: dict[str, dict[str, Any]] = {}
    for name, batches in eval_sets.items():
        losses: list[float] = []
        nulls: list[float] = []
        loads: list[list[float]] = []
        for x in batches:
            x = x.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                if is_moe:
                    out = model(x, labels=x, return_logits=False, disable_experts=disable_experts)
                else:
                    out = model(x, labels=x, return_logits=False, run_mtp=False)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
            if is_moe and not disable_experts:
                rs = model.routing_stats()
                if rs:
                    nulls.append(rs["avg_null_fraction"])
                    loads.append(rs["avg_per_expert_load"])
        mean_ce = sum(losses) / max(1, len(losses))
        mean_load = (
            [round(sum(r[i] for r in loads) / len(loads), 3) for i in range(len(loads[0]))]
            if loads
            else []
        )
        res[name] = {
            "ce": round(mean_ce, 4),
            "ppl": round(math.exp(min(mean_ce, 20.0)), 2),
            "null_pct": round(100.0 * sum(nulls) / len(nulls), 1) if nulls else 100.0,
            "loads": mean_load,
        }
    return res


def load_1b_anchor(
    cfg: CrowdV17Config,
    model_path: str,
    engram_path: str | None,
    device: torch.device,
    dtype: torch.dtype,
    engram_cpu_offload: bool,
) -> CrowdV17Anchor:
    anchor = CrowdV17Anchor(cfg)
    anchor.load_split_safetensors(model_path, engram_path, strict_core=True)
    anchor.to(device=device, dtype=dtype)
    if engram_cpu_offload:
        anchor.set_engram_cpu_offload(True)
    return anchor


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    domains = [
        d for d in ("code", "math", "german")
        if manifest.get("domains", {}).get(d, {}).get("train_tokens", 0) >= 80_000
    ]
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
        print(f"=== Loading real 1B Crowd-v1.7 checkpoint from {args.anchor_model} ===", flush=True)
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, args.engram_cpu_offload)

        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_streams = [
            (d, Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 11 * i))
            for i, d in enumerate(domains)
        ]

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in domains + ["general"]:
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.batch_size, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.batch_size, max_batches=args.eval_batches)

        results: dict[str, Any] = {
            "config": vars(args),
            "domains": domains,
            "eval_batches": {k: len(v) for k, v in eval_sets.items()},
        }

        # 1. Baseline 0: Real 1B Crowd-v1.7 Anchor
        results["baseline_1b_anchor"] = evaluate_all(anchor, eval_sets, device, dtype)
        print(
            "[Baseline 0: Real 1B Crowd-v1.7 Anchor]",
            json.dumps({k: f"{v['ce']} (ppl {v['ppl']})" for k, v in results["baseline_1b_anchor"].items()}),
            flush=True,
        )

        # 2. Independently train 3 async 66 MB experts (LoRA-style zero_down init!)
        pkgs: list[Path] = []
        solo_results: dict[str, Any] = {}
        for i, (dname, dstream) in enumerate(dom_streams):
            print(f"\n=== Training Async Expert: {dname} (d={args.expert_dim}, zero_down init) ===", flush=True)
            torch.manual_seed(args.seed + 100 + i)
            dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim,
                num_local_experts=1,
                top_k=1,
                routing_mode="cosine_sigmoid",
                null_threshold=0.5,
                per_loop_alpha=True,
                anchor_dropout_p=args.anchor_dropout,
                init_mode="zero_down",
                init_alpha=1.0,
            )
            moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
            moe.delta_banks.to(device=device, dtype=dtype)
            for bank in moe.delta_banks.values():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()
            moe.gradient_checkpointing_enable()

            if i == 0:
                results["model_summary"] = moe.param_and_vram_summary(total_global_experts=len(domains))

            opt = torch.optim.AdamW(
                moe.get_expert_optimizer_groups(
                    weight_lr=args.lr, gate_lr=1e-3, router_lr=args.router_lr, weight_decay=0.01
                ),
                betas=(0.9, 0.95),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            moe.train()
            t0 = time.perf_counter()

            for step in range(1, args.expert_steps + 1):
                warmup = max(10, args.expert_steps // 10)
                if step <= warmup:
                    mult = step / warmup
                else:
                    prog = (step - warmup) / max(1, args.expert_steps - warmup)
                    mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = args.lr * mult
                opt.param_groups[1]["lr"] = 1e-3 * mult
                opt.param_groups[2]["lr"] = args.router_lr * mult

                x, dom_mask = sample_mixed_batch(dstream, gen_train, args.batch_size, domain_ratio=0.80)
                x, dom_mask = x.to(device), dom_mask.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = moe(x, labels=x, return_logits=False, domain_targets=dom_mask, router_loss_weight=0.35)
                assert out.loss is not None
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                opt.step()

                if step == 1 or step % 50 == 0 or step == args.expert_steps:
                    rs = moe.routing_stats()
                    tok_s = (step * args.batch_size * args.seq_len) / max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[1B exp:{dname} {step:3d}/{args.expert_steps}] loss={out.loss.item():.4f} "
                        f"aux={out.router_aux_loss.item() if out.router_aux_loss is not None else 0.0:.4f} "
                        f"scale={rs.get('avg_abs_tanh_alpha', 0.0):.3f} tok/s={tok_s:.0f}",
                        flush=True,
                    )

            peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
            pkg_path = save_expert_package(
                moe, out_dir / f"v17_1b_expert_{dname}.safetensors",
                expert_names=[dname], domain_tag=dname, training_steps=args.expert_steps, dtype=torch.bfloat16,
                extra={"peak_vram_mib": peak_mib},
            )
            pkgs.append(pkg_path)

            # Solo eval for this single expert (capacity check before merging!)
            solo_ev = evaluate_all(moe, {dname: eval_sets[dname], "general": eval_sets["general"]}, device, dtype)
            solo_results[dname] = {"peak_vram_mib": peak_mib, "pkg_mb": round(pkg_path.stat().st_size / 1e6, 2), "eval": solo_ev}
            print(
                f"[Solo {dname}] pkg={solo_results[dname]['pkg_mb']} MB peak_vram={peak_mib} MiB | "
                f"{dname}: {solo_ev[dname]['ce']} (ppl {solo_ev[dname]['ppl']}) | "
                f"general: {solo_ev['general']['ce']} (null={solo_ev['general']['null_pct']}%)",
                flush=True,
            )
            del moe, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results["solo_experts"] = solo_results

        # 3. Zero-Coord Plug-and-Play Merge (0 retraining!) — Top-1 & Top-2
        print("\n=== Zero-Coord Plug-and-Play Merge (0 Retraining!) ===", flush=True)
        for k in (1, 2):
            merged = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=k, null_threshold=0.5)
            ev = evaluate_all(merged, eval_sets, device, dtype)
            results[f"option_a_zero_coord_top{k}"] = ev
            print(f"[1B Zero-Coord Top-{k}]", json.dumps({dn: v["ce"] for dn, v in ev.items()}), flush=True)
            del merged
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 4. Fast Router-Only Calibration (+100 steps, experts frozen!)
        print(f"\n=== 1B Router-Only Calibration (+{args.calib_steps} steps, Top-1 & Top-2) ===", flush=True)
        moe_cal = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=2, null_threshold=0.5, anchor_dropout_p=0.0)
        moe_cal.set_router_only_mode(True)
        moe_cal.gradient_checkpointing_enable()
        opt_c = torch.optim.AdamW(moe_cal.get_expert_optimizer_groups(router_lr=args.router_lr))
        moe_cal.train()
        for step in range(1, args.calib_steps + 1):
            _, ds = dom_streams[(step - 1) % len(dom_streams)]
            x, _ = sample_mixed_batch(ds, gen_train, args.batch_size, domain_ratio=0.75)
            x = x.to(device)
            opt_c.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe_cal(x, labels=x, return_logits=False, router_loss_weight=0.0)
            assert out.loss is not None
            out.loss.backward()
            opt_c.step()
        results["option_a_router_calibrated_top2"] = evaluate_all(moe_cal, eval_sets, device, dtype)
        print(
            "[1B Router-Calibrated Top-2]",
            json.dumps({dn: v["ce"] for dn, v in results["option_a_router_calibrated_top2"].items()}),
            flush=True,
        )
        del moe_cal, opt_c, anchor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 5. Optional Dense Continuation Baseline on fresh reload of exact same 1B checkpoint
        if args.dense_steps > 0:
            print(f"\n=== Baseline 1: 1B Dense Continuation ({args.dense_steps} steps on mixed domains) ===", flush=True)
            dense = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, args.engram_cpu_offload)
            dense.gradient_checkpointing_enable()
            # Train core parameters (keep CPU-offloaded engram table frozen to stay fast & within VRAM cleanly)
            if dense.engram is not None and args.engram_cpu_offload:
                dense.engram.table.weight.requires_grad = False
            dense.train()
            opt_d = torch.optim.AdamW([p for p in dense.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.05)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for step in range(1, args.dense_steps + 1):
                _, ds = dom_streams[(step - 1) % len(dom_streams)]
                x, _ = sample_mixed_batch(ds, gen_train, args.batch_size, domain_ratio=0.80)
                x = x.to(device)
                opt_d.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = dense(x, labels=x, return_logits=False, run_mtp=False)
                assert out.loss is not None
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in dense.parameters() if p.requires_grad], 1.0)
                opt_d.step()
                if step == 1 or step % 100 == 0 or step == args.dense_steps:
                    tok_s = (step * args.batch_size * args.seq_len) / max(1e-6, time.perf_counter() - t0)
                    print(f"[1B Dense {step:3d}/{args.dense_steps}] ce={out.loss.item():.4f} tok/s={tok_s:.0f}", flush=True)
            dense_peak = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
            results["baseline_1b_dense_cont"] = evaluate_all(dense, eval_sets, device, dtype)
            results["baseline_1b_dense_peak_vram_mib"] = dense_peak
            print(
                f"[1B Dense Continuation (peak_vram={dense_peak} MiB)]",
                json.dumps({dn: v["ce"] for dn, v in results["baseline_1b_dense_cont"].items()}),
                flush=True,
            )

        res_file = out_dir / "v17_1b_results.json"
        res_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED 1B RESULTS TO {res_file} ===", flush=True)


if __name__ == "__main__":
    main()
