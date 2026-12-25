"""True 4B-A1B Crowd-v1.7 Production Blueprint Hardware & Inference Probe.

Instantiates all 3 candidate ~4.0B total / ~1.0-1.2B active Crowd-v1.7 MoE blueprints
directly on a single GPU (e.g. R9700 32 GB) and measures exact:
  - Total params, Active params (with/without Null-Gate), Client subset params
  - BF16 / INT8 / INT4 full-model & per-client upload bandwidth
  - Real GPU VRAM allocated & reserved for full 4B inference + client subset training
  - Prefill throughput (`seq=512`) and Zero-Sync `CrowdV17Cache` decode `tok/s` (`64` steps)
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import torch

from crowd_moe import CrowdV17Anchor, CrowdV17Config, CrowdV17DeltaMoE, DeltaExpertConfig, GpuFileLock


BLUEPRINTS = [
    {
        "name": "anchor_1b_dense_ref",
        "n_global": 0,
        "n_client": 0,
        "expert_dim": 0,
        "top_k": 0,
    },
    {
        "name": "4b_fine_720x64_top8",
        "n_global": 720,
        "n_client": 64,
        "expert_dim": 64,
        "top_k": 8,
    },
    {
        "name": "4b_mid_90x512_top2",
        "n_global": 90,
        "n_client": 8,
        "expert_dim": 512,
        "top_k": 2,
    },
    {
        "name": "4b_coarse_30x1536_top2",
        "n_global": 30,
        "n_client": 1,
        "expert_dim": 1536,
        "top_k": 2,
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="True 4B-A1B Crowd-v1.7 Hardware & Decode Probe.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-json", type=str, default="runs/hw_probe_4b_a1b_blueprints.json")
    return p.parse_args()


def _bench_decode(model: torch.nn.Module, device: torch.device, dtype: torch.dtype, prefill_len: int = 256, gen_steps: int = 64) -> dict[str, float]:
    model.eval()
    prompt = torch.randint(4, 1000, (1, prefill_len), device=device)
    tok = torch.tensor([[42]], device=device)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
        # Warmup
        w_out = model(prompt[:, :32], use_cache=True)
        _ = model(tok, past_key_values=w_out.past_key_values, use_cache=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        out = model(prompt, use_cache=True)
        cache = out.past_key_values
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_prefill = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(gen_steps):
            st = model(tok, past_key_values=cache, use_cache=True)
            cache = st.past_key_values
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_dec = time.perf_counter() - t1

    return {
        "prefill_tok_s": round(prefill_len / max(1e-6, t_prefill), 1),
        "decode_tok_s": round(gen_steps / max(1e-6, t_dec), 1),
        "decode_ms_per_tok": round(1000.0 * t_dec / gen_steps, 2),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    out_rows: list[dict[str, Any]] = []
    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = CrowdV17Anchor(cfg).to(device=device, dtype=dtype)
        anchor.set_engram_cpu_offload(False)
        anchor.eval()
        bd = anchor.param_breakdown()

        for bp in BLUEPRINTS:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            if bp["n_global"] == 0:
                perf = _bench_decode(anchor, device, dtype)
                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                row = {
                    **bp,
                    "total_params_b": round(bd["grand_total"] / 1e9, 3),
                    "active_params_b": round(bd["grand_total"] / 1e9, 3),
                    "active_core_b": round(bd["core_total"] / 1e9, 3),
                    "client_upload_bf16_mb": 0.0,
                    "client_upload_int4_mb": 0.0,
                    "full_infer_vram_mib": round(peak_alloc, 1),
                    **perf,
                }
                out_rows.append(row)
                print(json.dumps(row), flush=True)
                continue

            dcfg = DeltaExpertConfig(
                expert_dim=bp["expert_dim"],
                num_local_experts=bp["n_global"],
                top_k=bp["top_k"],
                routing_mode="cosine_sigmoid",
                null_threshold=0.0,  # Worst-case ALL experts firing every token (no Null-Gate skip)!
                per_loop_alpha=True,
                init_mode="zero_down",
                init_alpha=1.0,
            )
            moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
            moe.delta_banks.to(device=device, dtype=dtype)
            for b in moe.delta_banks.values():
                b.alpha.data = b.alpha.data.float()
                b.router.keys.data = b.router.keys.data.float()
                b.router.bias.data = b.router.bias.data.float()
            moe.set_collect_stats(False)

            summ = moe.param_and_vram_summary(total_global_experts=bp["n_global"])
            perf_all_on = _bench_decode(moe, device, dtype)
            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

            # Also check Null-Gate general-token speed (null_threshold=0.999 -> Anchor-only!)
            for b in moe.delta_banks.values():
                b.router.null_threshold = 0.999
            perf_null = _bench_decode(moe, device, dtype)

            client_params = bp["n_client"] * summ["per_expert_params"]
            row = {
                **bp,
                "total_params_b": round(summ["total_model_params"] / 1e9, 3),
                "active_params_b": round((bd["grand_total"] + summ["active_extra_params_topk"]) / 1e9, 3),
                "active_core_b": round((bd["core_total"] + summ["active_extra_params_topk"]) / 1e9, 3),
                "per_expert_m": round(summ["per_expert_params"] / 1e6, 2),
                "full_experts_bf16_gb": round(summ["local_delta_params"] * 2 / 1e9, 2),
                "client_subset_bf16_mb": round(client_params * 2 / 1e6, 1),
                "client_subset_int8_mb": round(client_params * 1.03 / 1e6, 1),
                "client_subset_int4_mb": round(client_params * 0.56 / 1e6, 1),
                "full_infer_vram_mib": round(peak_alloc, 1),
                "all_active_prefill_tok_s": perf_all_on["prefill_tok_s"],
                "all_active_decode_tok_s": perf_all_on["decode_tok_s"],
                "null_gate_decode_tok_s": perf_null["decode_tok_s"],
            }
            out_rows.append(row)
            print(json.dumps(row), flush=True)
            del moe
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    print(f"=== SAVED 4B-A1B PROBE TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
