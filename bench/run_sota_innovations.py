"""Stage 3: SOTA Innovations, 4B-A1B Expert Width Sweep, INT8/INT4 Compression & Byzantine Defense on Real 1B Crowd-v1.7.

Runs 3 clean, self-contained experiments on GPU 1:
  - Part A (4B-A1B Width Sweep): d=512 (33M) vs d=1024 (66M) vs d=1536 (99M) on identical 2.62M German tokens.
  - Part B (Crowd-v1.7 SOTA Sidecars): SwiGLU d=512 alone vs +RoutedAttnFiLM (+42 KB!) vs +RoutedDomainEngram
    (+33.5 MB CPU RAM, ~0% FLOPs!) vs +BOTH on identical 2.62M German tokens.
  - Part C (Compression & Byzantine Security): INT8 & INT4 quantization round-trip PPL on real 1B Code & German
    experts + 4-Layer Holdout Canary Quarantine test against 4 poisoning attacks.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

from safetensors.torch import save_file
import torch

from crowd_moe import (
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
    load_expert_package,
    save_expert_package,
)
from crowd_moe.compress import compress_expert_package, decompress_expert_package, verify_expert_submission
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SOTA Innovations, Width Sweep, Compression & Byzantine Lab on 1B Crowd-v1.7.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--existing-code-pkg", type=str, default="runs/v17_1b_scaling/v17_1b_scaled_code.safetensors")
    p.add_argument("--existing-german-pkg", type=str, default="runs/v17_1b_scaling/v17_1b_scaled_german.safetensors")
    p.add_argument("--opt-steps", type=int, default=160, help="160 x 16,384 = 2.62M tokens per variant")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v17_1b_sota_innovations")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def train_variant(
    anchor,
    name: str,
    expert_dim: int,
    use_attn_film: bool,
    use_domain_engram: bool,
    dom_stream: Uint16ShardStream,
    gen_stream: Uint16ShardStream,
    eval_sets: dict[str, list[torch.LongTensor]],
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    torch.manual_seed(args.seed + 100)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    dcfg = DeltaExpertConfig(
        expert_dim=expert_dim, num_local_experts=1, top_k=1,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
    )
    moe = CrowdV17DeltaMoE(
        anchor, dcfg, freeze_anchor=True,
        use_attn_film=use_attn_film,
        use_domain_engram=use_domain_engram,
        domain_engram_buckets=65537,
        domain_engram_dim=256,
    )
    moe.delta_banks.to(device=device, dtype=dtype)
    for bank in moe.delta_banks.values():
        bank.alpha.data = bank.alpha.data.float()
        bank.router.keys.data = bank.router.keys.data.float()
        bank.router.bias.data = bank.router.bias.data.float()
    if moe.attn_film_banks is not None:
        moe.attn_film_banks.to(device=device, dtype=torch.float32)
    if moe.domain_engram is not None:
        moe.domain_engram.to(device=device, dtype=dtype)
        moe.domain_engram.alpha.data = moe.domain_engram.alpha.data.float()
        moe.domain_engram.router_key.data = moe.domain_engram.router_key.data.float()
        moe.domain_engram.router_bias.data = moe.domain_engram.router_bias.data.float()
    moe.gradient_checkpointing_enable()

    extra_params = sum(p.numel() for p in moe.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(
        moe.get_expert_optimizer_groups(weight_lr=args.lr, gate_lr=1.5e-3, router_lr=2e-3, weight_decay=0.02),
        betas=(0.9, 0.95),
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup = max(12, args.opt_steps // 10)
    tok_per_step = args.micro_batch * args.grad_accum * args.seq_len
    t0 = time.perf_counter()

    # Reset stream RNGs identically for every variant (Paired Common Random Numbers!)
    d_st = Uint16ShardStream(dom_stream.path, seq_len=args.seq_len, seed=args.seed)
    g_st = Uint16ShardStream(gen_stream.path, seq_len=args.seq_len, seed=args.seed + 77)

    for step in range(1, args.opt_steps + 1):
        moe.train()
        if step <= warmup:
            mult = step / warmup
        else:
            prog = (step - warmup) / max(1, args.opt_steps - warmup)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * mult
        opt.param_groups[1]["lr"] = 1.5e-3 * mult
        opt.param_groups[2]["lr"] = 2e-3 * mult

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            x, mask = sample_mixed_batch(d_st, g_st, args.micro_batch, domain_ratio=0.80)
            x, mask = x.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe(x, labels=x, return_logits=False, domain_targets=mask, router_loss_weight=0.35)
            assert out.loss is not None
            (out.loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_([p for p in moe.parameters() if p.requires_grad], 1.0)
        opt.step()

    elapsed = max(1e-6, time.perf_counter() - t0)
    tok_s = round((args.opt_steps * tok_per_step) / elapsed, 0)
    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    ev = evaluate_all(moe, eval_sets, device, dtype)

    res = {
        "name": name,
        "expert_dim": expert_dim,
        "use_attn_film": use_attn_film,
        "use_domain_engram": use_domain_engram,
        "trainable_params_m": round(extra_params / 1e6, 2),
        "bf16_mb": round(extra_params * 2 / 1e6, 2),
        "tok_s": tok_s,
        "peak_vram_mib": peak_mib,
        "eval": ev,
    }
    print(
        f"[{name:24s}] params={res['trainable_params_m']:5.2f}M ({res['bf16_mb']:5.1f} MB) | "
        f"vram={peak_mib:6.1f} MiB | tok/s={tok_s:5.0f} | "
        f"de: CE={ev['german']['ce']:.4f} (PPL {ev['german']['ppl']}) | "
        f"gen: CE={ev['general']['ce']:.4f} (null={ev['general']['null_pct']}%)",
        flush=True,
    )
    del moe, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_compression_and_byzantine(
    anchor,
    code_pkg: Path,
    german_pkg: Path,
    eval_sets: dict[str, list[torch.LongTensor]],
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> dict[str, Any]:
    print("\n=== Part C: INT8/INT4 Bandwidth Compression & Byzantine Poisoning Defense ===", flush=True)
    comp_res: dict[str, Any] = {"compression": {}, "byzantine": {}}

    for label, pkg in [("code", code_pkg), ("german", german_pkg)]:
        if not pkg.exists():
            continue
        # BF16 reference
        ref_moe = CrowdV17DeltaMoE.from_merged_packages(anchor, [pkg], top_k=1, null_threshold=0.5)
        ref_ev = evaluate_all(ref_moe, {label: eval_sets[label], "general": eval_sets["general"]}, device, dtype)
        del ref_moe
        comp_res["compression"][label] = {"bf16": {"mb": round(pkg.stat().st_size / 1e6, 2), "eval": ref_ev}}

        for bits in (8, 4):
            q_path = out_dir / f"{label}_int{bits}.safetensors"
            c_info = compress_expert_package(pkg, q_path, bits=bits)
            meta, restored = decompress_expert_package(q_path, dtype=dtype)
            dcfg = DeltaExpertConfig(
                expert_dim=meta.expert_dim, num_local_experts=len(meta.expert_names), top_k=1,
                routing_mode=meta.routing_mode, temperature=meta.temperature,
                null_threshold=meta.null_threshold, per_loop_alpha=meta.per_loop_alpha, anchor_dropout_p=0.0,
            )
            q_moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
            q_moe.delta_banks.to(device=device, dtype=dtype)
            for b in q_moe.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            q_moe.load_merged_tensors(restored)
            q_ev = evaluate_all(q_moe, {label: eval_sets[label], "general": eval_sets["general"]}, device, dtype)
            ppl_diff = round(q_ev[label]["ppl"] - ref_ev[label]["ppl"], 3)
            comp_res["compression"][label][f"int{bits}"] = {**c_info, "eval": q_ev, "ppl_diff": ppl_diff}
            print(
                f"[Compress {label} INT{bits}] {c_info['orig_mb']} MB -> {c_info['quant_mb']} MB "
                f"(wire {c_info['wire_zlib_mb']} MB, {c_info['compression_ratio']}x) | "
                f"PPL: {ref_ev[label]['ppl']} -> {q_ev[label]['ppl']} ({ppl_diff:+.3f})",
                flush=True,
            )
            del q_moe
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Byzantine Defense Tests on German expert (1 clean + 4 real adversarial attacks!)
    if german_pkg.exists():
        meta, clean_t = load_expert_package(german_pkg)
        with tempfile.TemporaryDirectory() as tmp:
            attacks: dict[str, Path] = {"clean_german": german_pkg}

            def _write_attack(aname: str, fn) -> None:
                bad = {k: fn(k, v.clone()) for k, v in clean_t.items()}
                p = Path(tmp) / f"{aname}.safetensors"
                save_file(bad, str(p), metadata=meta.to_metadata_strings())
                attacks[aname] = p

            _write_attack("sign_flip", lambda k, v: -v if k.endswith(".down_proj") else v)
            _write_attack("gaussian_noise", lambda k, v: torch.randn_like(v) * 0.25 if k.endswith((".gate_proj", ".up_proj", ".down_proj")) else v)
            _write_attack("scale_10x", lambda k, v: v * 10.0 if k.endswith(".down_proj") else v)
            _write_attack("general_hijack", lambda k, v: (v + 12.0 if k.endswith(".router.bias") else (-v * 2.0 if k.endswith(".down_proj") else v)))

            for aname, apath in attacks.items():
                verdict = verify_expert_submission(
                    anchor, apath, eval_sets["german"][:8], eval_sets["general"][:8], device, dtype
                )
                comp_res["byzantine"][aname] = {
                    "accepted": verdict.accepted,
                    "reasons": verdict.reasons,
                    "metrics": verdict.metrics,
                }
                status = "ACCEPTED" if verdict.accepted else "REJECTED"
                print(f"[Byzantine Gate | {aname:15s}] {status:8s} | {verdict.metrics} | {verdict.reasons}", flush=True)
    return comp_res


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        de_train = Uint16ShardStream(data_dir / "german_train.bin", seq_len=args.seq_len, seed=args.seed)
        gen_train = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 77)

        eval_sets: dict[str, list[torch.LongTensor]] = {}
        for d in ("code", "german", "general"):
            st = Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999)
            eval_sets[d] = st.sequential_batches(args.micro_batch, max_batches=args.eval_batches)

        base_ev = evaluate_all(anchor, eval_sets, device, dtype)
        print("[Baseline 1B Anchor]", json.dumps({k: f"CE={v['ce']} (PPL {v['ppl']})" for k, v in base_ev.items()}), flush=True)

        results: dict[str, Any] = {"baseline_1b_anchor": base_ev, "width_sweep": [], "innovations": []}

        # Part C FIRST (super fast ~60s on existing trained 1B packages!)
        results["part_c"] = run_compression_and_byzantine(
            anchor, Path(args.existing_code_pkg), Path(args.existing_german_pkg), eval_sets, device, dtype, out_dir
        )

        # Part A: 4B-A1B Expert Width Sweep (d=512 [33M] vs d=1024 [66M] vs d=1536 [99M])
        print("\n=== Part A: 4B-A1B Expert Width Sweep (2.62M German Tokens, Identical Schedule) ===", flush=True)
        de_eval = {"german": eval_sets["german"], "general": eval_sets["general"]}
        r_512 = train_variant(anchor, "swiglu_d512_33M", 512, False, False, de_train, gen_train, de_eval, args, device, dtype)
        r_1024 = train_variant(anchor, "swiglu_d1024_66M", 1024, False, False, de_train, gen_train, de_eval, args, device, dtype)
        r_1536 = train_variant(anchor, "swiglu_d1536_99M", 1536, False, False, de_train, gen_train, de_eval, args, device, dtype)
        results["width_sweep"] = [r_512, r_1024, r_1536]

        # Part B: SOTA Crowd-v1.7 Sidecars (RoutedAttnFiLM +42 KB, RoutedDomainEngram +33.5 MB CPU RAM)
        print("\n=== Part B: SOTA Sidecars (+RoutedAttnFiLM, +RoutedDomainEngram, +BOTH) ===", flush=True)
        r_film = train_variant(anchor, "d512_plus_AttnFiLM", 512, True, False, de_train, gen_train, de_eval, args, device, dtype)
        r_eng = train_variant(anchor, "d512_plus_DomainEngram", 512, False, True, de_train, gen_train, de_eval, args, device, dtype)
        r_both = train_variant(anchor, "d512_plus_FiLM+Engram", 512, True, True, de_train, gen_train, de_eval, args, device, dtype)
        results["innovations"] = [r_512, r_film, r_eng, r_both]

        out_json = out_dir / "sota_innovations_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n=== SAVED SOTA INNOVATIONS RESULTS TO {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
