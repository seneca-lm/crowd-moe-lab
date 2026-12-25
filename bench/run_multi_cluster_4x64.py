"""Stage 5: Full Multi-Cluster Async 1B->1.87B Crowd-v1.7 Phase-2 Prototype (4 Overlapping 64-Expert Clusters = 208 Global Experts!).

Combines ALL winning techniques from Stages 1-4:
  - Frozen 1B Crowd-v1.7 Anchor (1.01B) + 208 fine-grained d=64 SwiGLU experts (863M -> 1.87B total)
  - 4 overlapping affinity clusters (64 local experts = 528 MB/client, 25% bridge overlap = 16 IDs between neighbors):
      * Cluster 0 (Code):    IDs   0..63
      * Cluster 1 (Math):    IDs  48..111
      * Cluster 2 (Science): IDs  96..159
      * Cluster 3 (German):  IDs 144..207
  - Balanced Top-k Hard-Negative Replay BCE (zero bias collapse!)
  - DeepSeek-V3 bias load balancing + global 208-key router repulsion
  - DiLoCo overlapping bridge averaging (`average_subset_packages`) -> Global 208-Expert Unmasked Zero-Coord Eval!
  - Fast Zero-Sync `set_collect_stats(False)` decode speed check (`CrowdV17Cache`)!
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
from crowd_moe.delta_expert import DeltaExpertBank
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-Cluster 208-Expert Overlapping-Subset Phase-2 1B Prototype.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--expert-dim", type=int, default=64)
    p.add_argument("--local-experts", type=int, default=64)
    p.add_argument("--overlap", type=int, default=16)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--opt-steps", type=int, default=180, help="180 x 16,384 = 2.95M tokens per cluster")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=14)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--router-lr", type=float, default=2e-3)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_4cluster_208")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    domains = ["code", "math", "science", "german"]
    stride = args.local_experts - args.overlap  # 48
    n_global = stride * (len(domains) - 1) + args.local_experts  # 48*3 + 64 = 208
    clusters = [(d, list(range(i * stride, i * stride + args.local_experts))) for i, d in enumerate(domains)]

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        print(
            f"=== 4-Cluster 208-Expert Phase-2 Prototype | global={n_global} x d={args.expert_dim} "
            f"(~1.87B total) | {args.opt_steps} x {tok_per_step:,} = {args.opt_steps*tok_per_step/1e6:.2f}M tok/cluster ===",
            flush=True,
        )
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)
        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_streams = {
            d: Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 19 * i)
            for i, d in enumerate(domains)
        }

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in domains + ["general"]:
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.micro_batch, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        # Shared Step-0 global pool init for exact DiLoCo bridge consistency
        torch.manual_seed(args.seed + 500)
        init_dcfg = DeltaExpertConfig(
            expert_dim=args.expert_dim, num_local_experts=n_global, top_k=args.top_k,
            routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True,
            init_mode="zero_down", init_alpha=1.0,
        )
        global_init: dict[str, dict[str, torch.Tensor]] = {}
        with torch.device("cpu"):
            for i in range(cfg.num_core_layers):
                b = DeltaExpertBank(cfg.hidden_size, init_dcfg, is_core=True, max_loops=cfg.max_loops)
                global_init[f"core_{i}"] = {k: v.detach().clone() for k, v in b.state_dict().items()}
            for i in range(cfg.num_exit_layers):
                b = DeltaExpertBank(cfg.hidden_size, init_dcfg, is_core=False, max_loops=cfg.max_loops)
                global_init[f"exit_{i}"] = {k: v.detach().clone() for k, v in b.state_dict().items()}

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print("[Step 0: 1B Anchor]", json.dumps({k: f"PPL {v['ppl']}" for k, v in base_ev.items()}), flush=True)

        results: dict[str, Any] = {"n_global": n_global, "domains": domains, "baseline_1b_anchor": base_ev, "clusters": {}}
        pkgs: list[Path] = []

        for c_idx, (dname, g_ids) in enumerate(clusters):
            print(f"\n=== Cluster {c_idx}: {dname} (IDs {g_ids[0]}..{g_ids[-1]}, Top-{args.top_k}) ===", flush=True)
            torch.manual_seed(args.seed + 100 + c_idx)
            dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim, num_local_experts=args.local_experts, top_k=args.top_k,
                routing_mode="cosine_sigmoid", null_threshold=0.5, per_loop_alpha=True,
                anchor_dropout_p=0.15, balance_gamma=0.002, repulsion_margin=0.35, repulsion_weight=0.05,
                init_mode="zero_down", init_alpha=1.0,
            )
            moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True, global_expert_ids=g_ids)
            idx_t = torch.tensor(g_ids, dtype=torch.long)
            with torch.no_grad():
                for blk_name, bank in moe.delta_banks.items():
                    sd = global_init[blk_name]
                    bank.gate_proj.copy_(sd["gate_proj"][idx_t])
                    bank.up_proj.copy_(sd["up_proj"][idx_t])
                    bank.down_proj.copy_(sd["down_proj"][idx_t])
                    bank.alpha.copy_(sd["alpha"][idx_t])
                    bank.router.keys.copy_(sd["router.keys"][idx_t])
                    bank.router.bias.copy_(sd["router.bias"][idx_t])
            moe.delta_banks.to(device=device, dtype=dtype)
            for blk_name, bank in moe.delta_banks.items():
                bank.alpha.data = bank.alpha.data.float()
                bank.router.keys.data = bank.router.keys.data.float()
                bank.router.bias.data = bank.router.bias.data.float()
                bank.router.set_global_keys(global_init[blk_name]["router.keys"].to(device))
            moe.gradient_checkpointing_enable()

            opt = torch.optim.AdamW(
                moe.get_expert_optimizer_groups(weight_lr=args.lr, gate_lr=8e-4, router_lr=args.router_lr, weight_decay=0.02),
                betas=(0.9, 0.95),
            )
            warmup = max(12, args.opt_steps // 10)
            t0 = time.perf_counter()
            dstream = dom_streams[dname]
            for step in range(1, args.opt_steps + 1):
                moe.train()
                mult = (step / warmup) if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.opt_steps - warmup))))
                opt.param_groups[0]["lr"] = args.lr * mult
                opt.param_groups[1]["lr"] = 8e-4 * mult
                opt.param_groups[2]["lr"] = args.router_lr * mult
                opt.zero_grad(set_to_none=True)
                for _ in range(args.grad_accum):
                    x, m = sample_mixed_batch(dstream, gen_train, args.micro_batch, domain_ratio=0.80)
                    x, m = x.to(device), m.to(device)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe(x, labels=x, return_logits=False, domain_targets=m, router_loss_weight=0.35)
                    (out.loss / args.grad_accum).backward()
                torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                opt.step()
                moe.step_load_balance()

            tok_s = round((args.opt_steps * tok_per_step) / max(1e-6, time.perf_counter() - t0), 0)
            ev_solo = evaluate_all(moe, {dname: eval_sets[dname], "general": eval_sets["general"]}, device, dtype)
            p = save_expert_package(
                moe, out_dir / f"cluster_{c_idx}_{dname}.safetensors",
                expert_names=[f"exp_{gid}" for gid in g_ids], domain_tag=dname,
                training_steps=args.opt_steps, dtype=torch.bfloat16,
            )
            pkgs.append(p)
            results["clusters"][dname] = {"ids": [g_ids[0], g_ids[-1]], "tok_s": tok_s, "eval": ev_solo}
            print(
                f"[Cluster {c_idx} {dname:8s}] {base_ev[dname]['ppl']} -> {ev_solo[dname]['ppl']} PPL | "
                f"gen: {ev_solo['general']['ppl']} (null={ev_solo['general']['null_pct']}%) | tok/s={tok_s:.0f}",
                flush=True,
            )
            del moe, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # DiLoCo-average overlapping bridge experts & unmask ALL 208 global experts (0 Retraining!)
        print(f"\n=== Unmasking ALL {n_global} Global Experts (~1.87B Total, 0 Retraining!) ===", flush=True)
        meta_u, tens_u = average_subset_packages(pkgs, out_path=out_dir / "global_208.safetensors")

        eval_variants = [
            (f"top{args.top_k}", args.top_k, None),
            (f"top{args.top_k * 2}_raw", args.top_k * 2, None),
            (f"top{args.top_k * 2}_capped", args.top_k * 2, float(args.top_k)),
        ]
        for tag, k_eval, cap in eval_variants:
            g_dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim, num_local_experts=n_global, top_k=k_eval,
                routing_mode="cosine_sigmoid", null_threshold=0.5, max_gate_sum=cap,
                per_loop_alpha=True, anchor_dropout_p=0.0,
            )
            g_moe = CrowdV17DeltaMoE(anchor, g_dcfg, freeze_anchor=True, global_expert_ids=meta_u.global_expert_ids)
            g_moe.delta_banks.to(device=device, dtype=dtype)
            for b in g_moe.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            g_moe.load_merged_tensors(tens_u, global_expert_ids=meta_u.global_expert_ids)

            ev = evaluate_all(g_moe, eval_sets, device, dtype)
            # Measure fast zero-sync T=1 decode speed on 208-expert global MoE!
            if tag == f"top{args.top_k}":
                g_moe.set_collect_stats(False)
                g_moe.eval()
                probe_ids = torch.randint(4, 1000, (1, 32), device=device)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    pref = g_moe(probe_ids, use_cache=True)
                    cache = pref.past_key_values
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_d0 = time.perf_counter()
                    for _ in range(40):
                        st_o = g_moe(torch.tensor([[42]], device=device), past_key_values=cache, use_cache=True)
                        cache = st_o.past_key_values
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    fast_tok_s = round(40.0 / max(1e-6, time.perf_counter() - t_d0), 1)
                results["global_208_zero_sync_decode_tok_s"] = fast_tok_s
                print(f"[Global 208 Zero-Sync Decode Top-{k_eval}] {fast_tok_s} tok/s", flush=True)
                g_moe.set_collect_stats(True)

            compact = {
                dn: {
                    "ce": v["ce"],
                    "ppl": v["ppl"],
                    "null_pct": v["null_pct"],
                    "cluster_slots": {
                        "code_0_47": round(sum(v["loads"][0:48]), 2),
                        "bridge_cm": round(sum(v["loads"][48:64]), 2),
                        "math_64_95": round(sum(v["loads"][64:96]), 2),
                        "bridge_ms": round(sum(v["loads"][96:112]), 2),
                        "sci_112_143": round(sum(v["loads"][112:144]), 2),
                        "bridge_sg": round(sum(v["loads"][144:160]), 2),
                        "de_160_207": round(sum(v["loads"][160:208]), 2),
                    },
                }
                for dn, v in ev.items()
            }
            results[f"global_208_zero_coord_{tag}"] = compact
            print(f"\n=== Global 208 Zero-Coord {tag} ===", flush=True)
            for dn, v in compact.items():
                print(f"  {dn:8s}: PPL {base_ev[dn]['ppl']:6.2f} -> {v['ppl']:6.2f} | null={v['null_pct']:4.1f}% | {v['cluster_slots']}", flush=True)
            del g_moe
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_json = out_dir / "v17_1b_4cluster_208_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED 4-CLUSTER 208-EXPERT RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
