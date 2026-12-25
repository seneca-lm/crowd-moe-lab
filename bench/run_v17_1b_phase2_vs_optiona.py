"""Direct 1B Crowd-v1.7 Head-to-Head: Option A Coarse (`d=512`, Top-1) vs. Vxtzq Phase-2 Overlapping Subsets (`d=64`, 64 local, Top-8).

Both architectures use the EXACT SAME:
  - Frozen 1B Crowd-v1.7 Anchor (`model_bf16` + `engram_bf16`)
  - Active extra expert budget per token:
      * Option A: 1 x `d=512` = `+33.05M` active params/token
      * Phase-2:  8 x `d=64`  = `+33.20M` active params/token (1.00x exact match!)
  - Token budget per worker: `240` opt steps x `16,384` tok/step = `3.93M` tokens (`80%` domain + `20%` general replay)
  - Held-out `domains_65k_big` evaluation sets (`code`, `german`, `general`, `cross`)

Phase-2 Overlapping Affinity Subsets:
  - Global pool: `112` fine-grained `d=64` experts (`4.15M` / `8.3 MB` each)
  - Worker A (Code affinity):   local `64` experts `IDs 0..63`   (`528 MB`)
  - Worker B (German affinity): local `64` experts `IDs 48..111` (`528 MB`, **25% overlap = 16 bridge experts `48..63`**!)
  - Merged via `average_subset_packages()` (DiLoCo-averages overlapping IDs `48..63`), then evaluated
    globally unmasked (all 112 experts!) with ZERO retraining (`Top-8` & `Top-16`) + `+80`-step Router Calibration!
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
    average_subset_packages,
    save_expert_package,
)
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1B Phase-2 Overlapping-Subset (64 local, 25% overlap) benchmark.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--expert-dim", type=int, default=64)
    p.add_argument("--local-experts", type=int, default=64)
    p.add_argument("--overlap", type=int, default=16, help="Overlapping bridge expert IDs between Worker A & B (25% = 16)")
    p.add_argument("--top-k", type=int, default=8, help="8 x d=64 = 33.2M active (exact match to 1 x d=512!)")
    p.add_argument("--opt-steps", type=int, default=240)
    p.add_argument("--eval-every", type=int, default=80)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--router-lr", type=float, default=2e-3)
    p.add_argument("--calib-steps", type=int, default=80)
    p.add_argument("--engram-cpu-offload", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_phase2_subset")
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
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len

    n_local = args.local_experts
    n_overlap = args.overlap
    n_global = 2 * n_local - n_overlap  # 64 + 64 - 16 = 112 global experts
    worker_specs = [
        ("code", list(range(0, n_local))),
        ("german", list(range(n_local - n_overlap, n_global))),
    ]

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        print(
            f"=== 1B Phase-2 Overlapping-Subset Benchmark | global={n_global} x d={args.expert_dim} | "
            f"local={n_local}, overlap={n_overlap} ({100*n_overlap/n_local:.0f}%), top_k={args.top_k} | "
            f"{args.opt_steps} x {tok_per_step:,} = {args.opt_steps*tok_per_step/1e6:.2f}M tok/worker ===",
            flush=True,
        )
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, args.engram_cpu_offload)

        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_streams = {
            "code": Uint16ShardStream(data_dir / "code_train.bin", seq_len=args.seq_len, seed=args.seed + 17),
            "german": Uint16ShardStream(data_dir / "german_train.bin", seq_len=args.seq_len, seed=args.seed + 34),
        }

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in ("code", "german", "general"):
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.micro_batch, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        # Shared initial global pool (so overlapping bridge IDs 48..63 start from IDENTICAL init — true DiLoCo!)
        torch.manual_seed(args.seed + 500)
        init_dcfg = DeltaExpertConfig(
            expert_dim=args.expert_dim,
            num_local_experts=n_global,
            top_k=args.top_k,
            routing_mode="cosine_sigmoid",
            null_threshold=0.5,
            per_loop_alpha=True,
            anchor_dropout_p=0.15,
            init_mode="zero_down",
            init_alpha=1.0,
        )
        # Keep only the CPU initial state dict for slicing per worker + global router keys!
        with torch.device("cpu"):
            tmp_anchor_meta = anchor  # reuse config only
            global_init_banks: dict[str, dict[str, torch.Tensor]] = {}
            from crowd_moe.delta_expert import DeltaExpertBank
            for i in range(cfg.num_core_layers):
                b = DeltaExpertBank(cfg.hidden_size, init_dcfg, is_core=True, max_loops=cfg.max_loops)
                global_init_banks[f"core_{i}"] = {k: v.detach().clone() for k, v in b.state_dict().items()}
            for i in range(cfg.num_exit_layers):
                b = DeltaExpertBank(cfg.hidden_size, init_dcfg, is_core=False, max_loops=cfg.max_loops)
                global_init_banks[f"exit_{i}"] = {k: v.detach().clone() for k, v in b.state_dict().items()}

        results: dict[str, Any] = {
            "config": vars(args),
            "n_global": n_global,
            "workers": {},
        }
        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        results["baseline_1b_anchor"] = base_ev
        print("[Step 0: 1B Anchor]", json.dumps({k: f"CE={v['ce']} (PPL {v['ppl']})" for k, v in base_ev.items()}), flush=True)

        sub_pkgs: list[Path] = []
        for w_idx, (dname, g_ids) in enumerate(worker_specs):
            print(f"\n=== Phase-2 Worker {w_idx}: {dname} (local IDs {g_ids[0]}..{g_ids[-1]}, Top-{args.top_k}) ===", flush=True)
            torch.manual_seed(args.seed + 100 + w_idx)
            dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim,
                num_local_experts=n_local,
                top_k=args.top_k,
                routing_mode="cosine_sigmoid",
                null_threshold=0.5,
                per_loop_alpha=True,
                anchor_dropout_p=0.15,
                balance_gamma=0.002,
                repulsion_margin=0.35,
                repulsion_weight=0.05,
                init_mode="zero_down",
                init_alpha=1.0,
            )
            moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True, global_expert_ids=g_ids)
            # Load exact sliced weights from shared global init so bridge IDs 48..63 share common Step-0 weights!
            idx_t = torch.tensor(g_ids, dtype=torch.long)
            with torch.no_grad():
                for blk_name, bank in moe.delta_banks.items():
                    init_sd = global_init_banks[blk_name]
                    bank.gate_proj.copy_(init_sd["gate_proj"][idx_t])
                    bank.up_proj.copy_(init_sd["up_proj"][idx_t])
                    bank.down_proj.copy_(init_sd["down_proj"][idx_t])
                    bank.alpha.copy_(init_sd["alpha"][idx_t])
                    bank.router.keys.copy_(init_sd["router.keys"][idx_t])
                    bank.router.bias.copy_(init_sd["router.bias"][idx_t])
                    bank.router.set_global_keys(init_sd["router.keys"])

            moe.delta_banks.to(device=device, dtype=dtype)
            for blk_name, bank in moe.delta_banks.items():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()
                bank.router.set_global_keys(global_init_banks[blk_name]["router.keys"].to(device))

            moe.gradient_checkpointing_enable()
            if w_idx == 0:
                results["model_summary"] = moe.param_and_vram_summary(total_global_experts=n_global)

            opt = torch.optim.AdamW(
                moe.get_expert_optimizer_groups(
                    weight_lr=args.lr, gate_lr=8e-4, router_lr=args.router_lr, weight_decay=0.02
                ),
                betas=(0.9, 0.95),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            curve: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            warmup = max(15, args.opt_steps // 10)
            dstream = dom_streams[dname]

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
                for _ in range(args.grad_accum):
                    x, dom_mask = sample_mixed_batch(dstream, gen_train, args.micro_batch, domain_ratio=0.80)
                    x, dom_mask = x.to(device), dom_mask.to(device)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe(x, labels=x, return_logits=False, domain_targets=dom_mask, router_loss_weight=0.35)
                    assert out.loss is not None
                    (out.loss / args.grad_accum).backward()

                torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                opt.step()
                moe.step_load_balance()

                if step % args.eval_every == 0 or step == args.opt_steps:
                    tok_m = round((step * tok_per_step) / 1e6, 2)
                    tok_s = (step * tok_per_step) / max(1e-6, time.perf_counter() - t0)
                    ev = evaluate_all(moe, {dname: eval_sets[dname], "general": eval_sets["general"]}, device, dtype)
                    pt = {
                        "opt_step": step,
                        "tokens_m": tok_m,
                        "tok_s": round(tok_s, 0),
                        "domain_ce": ev[dname]["ce"],
                        "domain_ppl": ev[dname]["ppl"],
                        "general_ce": ev["general"]["ce"],
                        "general_ppl": ev["general"]["ppl"],
                        "general_null_pct": ev["general"]["null_pct"],
                    }
                    curve.append(pt)
                    print(
                        f"[Phase2 {dname} {tok_m:4.2f}M tok | step {step:3d}/{args.opt_steps}] "
                        f"{dname}: CE={pt['domain_ce']:.4f} (PPL {pt['domain_ppl']}) | "
                        f"general: CE={pt['general_ce']:.4f} (null={pt['general_null_pct']}%) | tok/s={pt['tok_s']:.0f}",
                        flush=True,
                    )

            peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
            pkg_p = save_expert_package(
                moe, out_dir / f"phase2_sub_{dname}.safetensors",
                expert_names=[f"exp_{gid}" for gid in g_ids],
                domain_tag=dname, training_steps=args.opt_steps, dtype=torch.bfloat16,
                extra={"peak_vram_mib": peak_mib},
            )
            sub_pkgs.append(pkg_p)
            results["workers"][dname] = {
                "global_ids": [g_ids[0], g_ids[-1]],
                "pkg_mb": round(pkg_p.stat().st_size / 1e6, 2),
                "peak_vram_mib": peak_mib,
                "curve": curve,
            }
            del moe, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # DiLoCo-average overlapping bridge experts 48..63 & unmask ALL 112 global experts!
        print(f"\n=== DiLoCo Overlapping-Subset Merge -> Unmasking ALL {n_global} Global Experts (0 Retraining!) ===", flush=True)
        merged_pkg = out_dir / "phase2_global_112.safetensors"
        meta_u, tens_u = average_subset_packages(sub_pkgs, out_path=merged_pkg)
        assert len(meta_u.global_expert_ids) == n_global

        for k_eval in (args.top_k, min(args.top_k * 2, n_global)):
            g_dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim,
                num_local_experts=n_global,
                top_k=k_eval,
                routing_mode="cosine_sigmoid",
                null_threshold=0.5,
                per_loop_alpha=True,
                anchor_dropout_p=0.0,
            )
            global_moe = CrowdV17DeltaMoE(anchor, g_dcfg, freeze_anchor=True, global_expert_ids=meta_u.global_expert_ids)
            global_moe.delta_banks.to(device=device, dtype=dtype)
            for bank in global_moe.delta_banks.values():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()
            global_moe.load_merged_tensors(tens_u, global_expert_ids=meta_u.global_expert_ids)

            ev = evaluate_all(global_moe, eval_sets, device, dtype)
            # Summarize routing split: Code-only [0..47], Bridge [48..63], German-only [64..111]
            summary_ev: dict[str, Any] = {}
            for dn, vals in ev.items():
                ld = vals["loads"]
                c_only = round(sum(ld[:48]), 3)
                bridge = round(sum(ld[48:64]), 3)
                g_only = round(sum(ld[64:]), 3)
                summary_ev[dn] = {
                    "ce": vals["ce"],
                    "ppl": vals["ppl"],
                    "null_pct": vals["null_pct"],
                    "slots": {"code_only_48": c_only, "bridge_16": bridge, "german_only_48": g_only},
                }
            results[f"global_unmasked_zero_coord_top{k_eval}"] = summary_ev
            print(
                f"[Global 112 Unmasked Zero-Coord Top-{k_eval}]",
                json.dumps({dn: f"CE={v['ce']} (PPL {v['ppl']}, slots={v['slots']})" for dn, v in summary_ev.items()}),
                flush=True,
            )

            if k_eval == args.top_k and args.calib_steps > 0:
                print(f"\n=== Global 112 Router-Only Calibration (+{args.calib_steps} steps, Top-{k_eval}) ===", flush=True)
                global_moe.set_router_only_mode(True)
                global_moe.gradient_checkpointing_enable()
                opt_c = torch.optim.AdamW(global_moe.get_expert_optimizer_groups(router_lr=args.router_lr))
                global_moe.train()
                streams_list = [dom_streams["code"], dom_streams["german"]]
                for step in range(1, args.calib_steps + 1):
                    x, _ = sample_mixed_batch(streams_list[(step - 1) % 2], gen_train, args.micro_batch, domain_ratio=0.75)
                    x = x.to(device)
                    opt_c.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = global_moe(x, labels=x, return_logits=False, router_loss_weight=0.0)
                    assert out.loss is not None
                    out.loss.backward()
                    opt_c.step()
                ev_cal = evaluate_all(global_moe, eval_sets, device, dtype)
                cal_sum = {}
                for dn, vals in ev_cal.items():
                    ld = vals["loads"]
                    cal_sum[dn] = {
                        "ce": vals["ce"],
                        "ppl": vals["ppl"],
                        "null_pct": vals["null_pct"],
                        "slots": {
                            "code_only_48": round(sum(ld[:48]), 3),
                            "bridge_16": round(sum(ld[48:64]), 3),
                            "german_only_48": round(sum(ld[64:]), 3),
                        },
                    }
                results[f"global_unmasked_router_calibrated_top{k_eval}"] = cal_sum
                print(
                    f"[Global 112 Router-Calibrated Top-{k_eval}]",
                    json.dumps({dn: f"CE={v['ce']} (PPL {v['ppl']}, null={v['null_pct']}%)" for dn, v in cal_sum.items()}),
                    flush=True,
                )
            del global_moe
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_json = out_dir / "v17_1b_phase2_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED PHASE-2 1B RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
