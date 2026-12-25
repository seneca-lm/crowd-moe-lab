"""Stage 4: 5-Domain Competing-Sibling Router Stress Test on Real 1B Crowd-v1.7.

Splits the 65k-BPE `code` corpus into closely competing sibling domains (`code_python` vs `code_other`:
C/C++/JS/Rust/HTML) alongside `math`, `science`, and `german`, trains all 5 experts completely
independently on the frozen 1B Crowd-v1.7 Anchor, plugs all 5 together with ZERO retraining,
and measures the full 5x5 Zero-Coord routing confusion matrix + Top-1 / Top-2 / Router-Calibrated PPL!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch

from crowd_moe import (
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    save_expert_package,
)
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


PYTHON_RE = re.compile(
    r"(\bdef\s+\w+\s*\(|\bself\.|\belif\b|\bimport\s+(os|sys|re|json|math|torch|numpy|typing)\b|"
    r"\bfrom\s+\w+\s+import\b|__\w+__|\bNone\b|\bTrue\b|\bFalse\b)"
)
OTHER_CODE_RE = re.compile(
    r"(#include\s*<|\bfunction\s*\(|\bconst\s+\w+\s*=|\blet\s+\w+\s*=|\bvar\s+\w+\s*=|"
    r"\bpublic\s+(class|static|void)\b|\bfn\s+\w+\s*\(|=>\s*\{|;\s*\n|\bstd::|\bconsole\.log\b|</\w+>)"
)


def split_code_siblings(data_dir: Path, tokenizer_path: str, eos_id: int = 65473) -> dict[str, int]:
    """Splits `code_train.bin` & `code_val.bin` into `code_python` vs `code_other` without doc leakage."""
    out_info: dict[str, int] = {}
    tok = Tokenizer.from_file(tokenizer_path)
    for split in ("train", "val"):
        src = data_dir / f"code_{split}.bin"
        py_dst = data_dir / f"code_python_{split}.bin"
        ot_dst = data_dir / f"code_other_{split}.bin"
        if py_dst.exists() and ot_dst.exists():
            out_info[f"code_python_{split}"] = py_dst.stat().st_size // 2
            out_info[f"code_other_{split}"] = ot_dst.stat().st_size // 2
            continue
        arr = np.fromfile(str(src), dtype=np.uint16)
        eos_pos = np.where(arr == eos_id)[0]
        py_docs: list[np.ndarray] = []
        ot_docs: list[np.ndarray] = []
        prev = 0
        for pos in eos_pos:
            sl = arr[prev : pos + 1]
            prev = int(pos) + 1
            if len(sl) < 64:
                continue
            txt = tok.decode(sl[: min(len(sl), 260)].tolist())
            py_s = len(PYTHON_RE.findall(txt))
            ot_s = len(OTHER_CODE_RE.findall(txt))
            if py_s >= 2 and py_s > ot_s:
                py_docs.append(sl)
            elif ot_s >= 2 and ot_s >= py_s:
                ot_docs.append(sl)
        py_arr = np.concatenate(py_docs).astype(np.uint16) if py_docs else np.array([], dtype=np.uint16)
        ot_arr = np.concatenate(ot_docs).astype(np.uint16) if ot_docs else np.array([], dtype=np.uint16)
        py_dst.write_bytes(py_arr.tobytes())
        ot_dst.write_bytes(ot_arr.tobytes())
        out_info[f"code_python_{split}"] = int(len(py_arr))
        out_info[f"code_other_{split}"] = int(len(ot_arr))
    return out_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-Domain Competing-Sibling Router Stress Test on 1B Crowd-v1.7.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--tokenizer", type=str, default="/home/drluc/rggt-v17-Mq6PS42T/source/tokenizer.json")
    p.add_argument("--expert-dim", type=int, default=512)
    p.add_argument("--opt-steps", type=int, default=120, help="120 x 16,384 = 1.97M tok/expert")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=12)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--calib-steps", type=int, default=100)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_sibling_5domain")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sib_info = split_code_siblings(data_dir, args.tokenizer)
    print(f"=== Sibling Code Split === {json.dumps(sib_info)}", flush=True)

    domains = ["code_python", "code_other", "math", "science", "german"]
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
        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
        dom_streams = {
            d: Uint16ShardStream(data_dir / f"{d}_train.bin", seq_len=args.seq_len, seed=args.seed + 13 * i)
            for i, d in enumerate(domains)
        }

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in domains + ["general"]:
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.micro_batch, max_batches=args.eval_batches)
        if (data_dir / "cross_val.bin").exists():
            st_c = Uint16ShardStream(data_dir / "cross_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets["cross"] = st_c.sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print("[Step 0: 1B Anchor]", json.dumps({k: f"PPL {v['ppl']}" for k, v in base_ev.items()}), flush=True)

        results: dict[str, Any] = {"domains": domains, "sibling_split": sib_info, "baseline_1b_anchor": base_ev, "solo": {}}
        pkgs: list[Path] = []

        for i, dname in enumerate(domains):
            print(f"\n=== Training Isolated Expert {i+1}/5: {dname} (d={args.expert_dim}) ===", flush=True)
            torch.manual_seed(args.seed + 100 + i)
            dcfg = DeltaExpertConfig(
                expert_dim=args.expert_dim, num_local_experts=1, top_k=1,
                routing_mode="cosine_sigmoid", null_threshold=0.5,
                per_loop_alpha=True, anchor_dropout_p=0.20, init_mode="zero_down", init_alpha=1.0,
            )
            moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
            moe.delta_banks.to(device=device, dtype=dtype)
            for b in moe.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            moe.gradient_checkpointing_enable()

            opt = torch.optim.AdamW(
                moe.get_expert_optimizer_groups(weight_lr=args.lr, gate_lr=8e-4, router_lr=2e-3, weight_decay=0.02),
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
                opt.param_groups[2]["lr"] = 2e-3 * mult
                opt.zero_grad(set_to_none=True)
                for _ in range(args.grad_accum):
                    x, m = sample_mixed_batch(dstream, gen_train, args.micro_batch, domain_ratio=0.80)
                    x, m = x.to(device), m.to(device)
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe(x, labels=x, return_logits=False, domain_targets=m, router_loss_weight=0.35)
                    (out.loss / args.grad_accum).backward()
                torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
                opt.step()

            ev_solo = evaluate_all(moe, {dname: eval_sets[dname], "general": eval_sets["general"]}, device, dtype)
            p = save_expert_package(moe, out_dir / f"exp_{dname}.safetensors", expert_names=[dname], domain_tag=dname, training_steps=args.opt_steps, dtype=torch.bfloat16)
            pkgs.append(p)
            results["solo"][dname] = ev_solo
            print(
                f"[Solo {dname:11s}] {dname}: {base_ev[dname]['ppl']} -> {ev_solo[dname]['ppl']} PPL | "
                f"general: {ev_solo['general']['ppl']} (null={ev_solo['general']['null_pct']}%) | {time.perf_counter()-t0:.0f}s",
                flush=True,
            )
            del moe, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Plug ALL 5 experts together with ZERO retraining!
        eval_configs = [
            ("zero_coord_top1", 1, None),
            ("zero_coord_top2", 2, None),
            ("zero_coord_top2_capped", 2, 1.0),
        ]
        for label, k, cap in eval_configs:
            merged = CrowdV17DeltaMoE.from_merged_packages(
                anchor, pkgs, top_k=k, null_threshold=0.5, max_gate_sum=cap
            )
            ev = evaluate_all(merged, eval_sets, device, dtype)
            results[label] = ev
            print(f"\n=== 5-Expert {label} (0 Retraining!) ===", flush=True)
            for dn, v in ev.items():
                print(f"  {dn:12s}: PPL {base_ev[dn]['ppl']:6.2f} -> {v['ppl']:6.2f} | null={v['null_pct']:4.1f}% | loads={v['loads']}", flush=True)
            del merged
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Router-Only Calibration A: Unregularized LM-only (+100 steps)
        for cal_name, use_contrastive in (
            ("router_calibrated_top2_unreg", False),
            ("router_calibrated_top2_contrastive", True),
        ):
            moe_cal = CrowdV17DeltaMoE.from_merged_packages(
                anchor, pkgs, top_k=2, null_threshold=0.5, anchor_dropout_p=0.0,
                max_gate_sum=(1.0 if use_contrastive else None),
            )
            moe_cal.set_router_only_mode(True)
            moe_cal.gradient_checkpointing_enable()
            opt_c = torch.optim.AdamW(moe_cal.get_expert_optimizer_groups(router_lr=2e-3))
            moe_cal.train()
            stream_list = [dom_streams[d] for d in domains]
            for step in range(1, args.calib_steps + 1):
                d_idx = (step - 1) % len(stream_list)
                x, m = sample_mixed_batch(stream_list[d_idx], gen_train, args.micro_batch, domain_ratio=0.75)
                x, m = x.to(device), m.to(device)
                opt_c.zero_grad(set_to_none=True)
                if use_contrastive:
                    # Multi-label contrastive targets [B, T, 5]: 1.0 on active domain, 0.0 on siblings & general replay!
                    b_sz, seq_l = x.shape
                    tgt_5 = torch.zeros((b_sz, seq_l, len(domains)), device=device, dtype=torch.float32)
                    tgt_5[m > 0.5, :, d_idx] = 1.0
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe_cal(x, labels=x, return_logits=False, domain_targets=tgt_5, router_loss_weight=0.35)
                else:
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                        out = moe_cal(x, labels=x, return_logits=False, router_loss_weight=0.0)
                out.loss.backward()
                opt_c.step()
            ev_cal = evaluate_all(moe_cal, eval_sets, device, dtype)
            results[cal_name] = ev_cal
            print(f"\n=== 5-Expert {cal_name} (+{args.calib_steps} steps) ===", flush=True)
            for dn, v in ev_cal.items():
                print(f"  {dn:12s}: PPL {base_ev[dn]['ppl']:6.2f} -> {v['ppl']:6.2f} | null={v['null_pct']:4.1f}% | loads={v['loads']}", flush=True)
            del moe_cal, opt_c
            if device.type == "cuda":
                torch.cuda.empty_cache()

        out_json = out_dir / "sibling_5domain_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED 5-DOMAIN RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
