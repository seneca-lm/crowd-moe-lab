"""1B Crowd-v1.7 Specialist Scaling Curve Benchmark (Code & German 66 MB Async Experts + Vectorized Phase-2 Check).

Uses realistic LLM training dynamics (`seq_len=1024`, gradient accumulation to `16,384` tokens/step,
cosine LR schedule, LoRA-style `zero_down` init) and evaluates held-out PPL & Zero-Coord routing
along the token scaling curve.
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
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1B Crowd-v1.7 specialist scaling curve benchmark.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--domains", nargs="+", default=["code", "german"])
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--opt-steps", type=int, default=400, help="Optimizer steps per expert (with grad-accum)")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = micro_batch * grad_accum * seq_len")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--router-lr", type=float, default=2e-3)
    p.add_argument("--anchor-dropout", type=float, default=0.15)
    p.add_argument("--calib-steps", type=int, default=80)
    p.add_argument("--engram-cpu-offload", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_scaling")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    tokens_per_opt_step = args.micro_batch * args.grad_accum * args.seq_len

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        print(
            f"=== 1B Crowd-v1.7 Specialist Scaling | domains={args.domains} | "
            f"opt_steps={args.opt_steps} x {tokens_per_opt_step:,} tok/step = "
            f"{args.opt_steps * tokens_per_opt_step / 1e6:.2f}M tok/expert ===",
            flush=True,
        )
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, args.engram_cpu_offload)

        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_streams = [
            (d, Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 17 * i))
            for i, d in enumerate(args.domains)
        ]

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in list(args.domains) + ["general"]:
            p_val = data_dir / f"{d}_val.bin"
            if p_val.exists():
                st = Uint16ShardStream(p_val, seq_len=args.seq_len, seed=9999)
                eval_sets[d] = st.sequential_batches(args.micro_batch, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        results: dict[str, Any] = {
            "config": vars(args),
            "tokens_per_opt_step": tokens_per_opt_step,
            "total_tokens_per_expert": args.opt_steps * tokens_per_opt_step,
            "eval_batches": {k: len(v) for k, v in eval_sets.items()},
            "curves": {},
        }

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        results["baseline_1b_anchor"] = base_ev
        print(
            "[Step 0: 1B Crowd-v1.7 Anchor]",
            json.dumps({k: f"CE={v['ce']} (PPL {v['ppl']})" for k, v in base_ev.items()}),
            flush=True,
        )

        pkgs: list[Path] = []
        for i, (dname, dstream) in enumerate(dom_streams):
            print(f"\n=== Scaling Async Expert: {dname} (d={args.expert_dim}, 66.1 MB BF16) ===", flush=True)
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

            opt = torch.optim.AdamW(
                moe.get_expert_optimizer_groups(
                    weight_lr=args.lr, gate_lr=8e-4, router_lr=args.router_lr, weight_decay=0.02
                ),
                betas=(0.9, 0.95),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            curve: list[dict[str, Any]] = [
                {
                    "opt_step": 0,
                    "tokens_m": 0.0,
                    "domain_ce": base_ev[dname]["ce"],
                    "domain_ppl": base_ev[dname]["ppl"],
                    "general_ce": base_ev["general"]["ce"],
                    "general_ppl": base_ev["general"]["ppl"],
                    "general_null_pct": 100.0,
                }
            ]
            t0 = time.perf_counter()
            warmup = max(15, args.opt_steps // 10)

            for step in range(1, args.opt_steps + 1):
                moe.train()
                if step <= warmup:
                    mult = step / warmup
                else:
                    prog = (step - warmup) / max(1, args.opt_steps - warmup)
                    mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = args.lr * mult
                opt.param_groups[1]["lr"] = 8e-4 * mult
                opt.param_groups[2]["lr"] = args.router_lr * mult

                opt.zero_grad(set_to_none=True)
                acc_loss = 0.0
                acc_aux = 0.0
                for _ in range(args.grad_accum):
                    x, dom_mask = sample_mixed_batch(dstream, gen_train, args.micro_batch, domain_ratio=0.80)
                    x, dom_mask = x.to(device), dom_mask.to(device)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe(x, labels=x, return_logits=False, domain_targets=dom_mask, router_loss_weight=0.35)
                    assert out.loss is not None
                    (out.loss / args.grad_accum).backward()
                    acc_loss += float(out.loss.item()) / args.grad_accum
                    if out.router_aux_loss is not None:
                        acc_aux += float(out.router_aux_loss.item()) / args.grad_accum

                torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                opt.step()

                if step % args.eval_every == 0 or step == args.opt_steps:
                    tok_m = round((step * tokens_per_opt_step) / 1e6, 2)
                    tok_s = (step * tokens_per_opt_step) / max(1e-6, time.perf_counter() - t0)
                    ev = evaluate_all(moe, {dname: eval_sets[dname], "general": eval_sets["general"]}, device, dtype)
                    pt = {
                        "opt_step": step,
                        "tokens_m": tok_m,
                        "train_loss": round(acc_loss, 4),
                        "router_aux": round(acc_aux, 4),
                        "tok_s": round(tok_s, 0),
                        "domain_ce": ev[dname]["ce"],
                        "domain_ppl": ev[dname]["ppl"],
                        "domain_active_pct": round(100.0 - ev[dname]["null_pct"], 1),
                        "general_ce": ev["general"]["ce"],
                        "general_ppl": ev["general"]["ppl"],
                        "general_null_pct": ev["general"]["null_pct"],
                    }
                    curve.append(pt)
                    print(
                        f"[1B {dname} {tok_m:4.2f}M tok | step {step:3d}/{args.opt_steps}] "
                        f"{dname}: CE={pt['domain_ce']:.4f} (PPL {pt['domain_ppl']}) | "
                        f"general: CE={pt['general_ce']:.4f} (null={pt['general_null_pct']}%) | tok/s={pt['tok_s']:.0f}",
                        flush=True,
                    )

            peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
            pkg_path = save_expert_package(
                moe, out_dir / f"v17_1b_scaled_{dname}.safetensors",
                expert_names=[dname], domain_tag=dname, training_steps=args.opt_steps, dtype=torch.bfloat16,
                extra={"tokens_m": curve[-1]["tokens_m"], "peak_vram_mib": peak_mib},
            )
            pkgs.append(pkg_path)
            results["curves"][dname] = {
                "peak_vram_mib": peak_mib,
                "pkg_mb": round(pkg_path.stat().st_size / 1e6, 2),
                "points": curve,
            }
            del moe, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Zero-Coord Plug-and-Play Merge (Top-1 & Top-2) + Fast Router Calibration
        print("\n=== Merging Scaled 1B Experts (Zero-Coord, 0 Retraining!) ===", flush=True)
        for k in (1, 2):
            merged = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=min(k, len(pkgs)), null_threshold=0.5)
            ev = evaluate_all(merged, eval_sets, device, dtype)
            results[f"merged_zero_coord_top{k}"] = ev
            print(
                f"[Scaled Zero-Coord Top-{k}]",
                json.dumps({dn: f"CE={v['ce']} (PPL {v['ppl']}, loads={v['loads']})" for dn, v in ev.items()}),
                flush=True,
            )
            del merged
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.calib_steps > 0:
            print(f"\n=== Router-Only Calibration (+{args.calib_steps} steps, experts frozen) ===", flush=True)
            moe_cal = CrowdV17DeltaMoE.from_merged_packages(anchor, pkgs, top_k=min(2, len(pkgs)), null_threshold=0.5, anchor_dropout_p=0.0)
            moe_cal.set_router_only_mode(True)
            moe_cal.gradient_checkpointing_enable()
            opt_c = torch.optim.AdamW(moe_cal.get_expert_optimizer_groups(router_lr=args.router_lr))
            moe_cal.train()
            for step in range(1, args.calib_steps + 1):
                _, ds = dom_streams[(step - 1) % len(dom_streams)]
                x, _ = sample_mixed_batch(ds, gen_train, args.micro_batch, domain_ratio=0.75)
                x = x.to(device)
                opt_c.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = moe_cal(x, labels=x, return_logits=False, router_loss_weight=0.0)
                assert out.loss is not None
                out.loss.backward()
                opt_c.step()
            ev_cal = evaluate_all(moe_cal, eval_sets, device, dtype)
            results["merged_router_calibrated"] = ev_cal
            print(
                "[Scaled Router-Calibrated]",
                json.dumps({dn: f"CE={v['ce']} (PPL {v['ppl']}, null={v['null_pct']}%)" for dn, v in ev_cal.items()}),
                flush=True,
            )

        out_json = out_dir / "v17_1b_scaling_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED SCALING RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
