"""Live 1B Crowd-v1.7 Cached Text Generation & Per-Token Routing Trace (Test #4).

Compares the Frozen 1B Crowd-v1.7 Anchor alone vs. the Zero-Coord Plug-and-Play Merged MoE
using exact `CrowdV17Cache` incremental decoding (`use_cache=True`), measuring decode `tok/s`
and printing which expert activated on each generated token!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

from tokenizers import Tokenizer
import torch

from crowd_moe import CrowdV17Config, CrowdV17DeltaMoE, GpuFileLock, load_expert_package
from bench.run_v17_1b_test import load_1b_anchor


DEFAULT_PROMPTS = [
    (
        "python_code",
        'def binary_search(arr: list[int], target: int) -> int:\n    """Return index of target in sorted arr, or -1."""\n',
    ),
    (
        "german_prose",
        "Künstliche Intelligenz verändert die moderne Forschung grundlegend, weil ",
    ),
    (
        "english_general",
        "The history of deep-sea exploration began in the nineteenth century when ",
    ),
    (
        "mixed_code_german",
        "Erkläre die folgende Python-Funktion kurz auf Deutsch:\n```python\ndef factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n```\nErklärung: ",
    ),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live 1B Crowd-v1.7 Anchor vs Async MoE cached generation demo.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--tokenizer", type=str, required=True)
    p.add_argument("--experts", nargs="+", required=True, help="Trained .safetensors expert packages")
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--null-threshold", type=float, default=0.5)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--repetition-penalty", type=float, default=1.12)
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-json", type=str, default="runs/v17_1b_gen_demo.json")
    return p.parse_args()


@torch.no_grad()
def greedy_generate(
    model: CrowdV17DeltaMoE,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int,
    device: torch.device,
    dtype: torch.dtype,
    expert_names: list[str],
    disable_experts: bool = False,
    repetition_penalty: float = 1.12,
) -> dict[str, Any]:
    model.eval()
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_prefill0 = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
        out = model(x, use_cache=True, return_logits=True, disable_experts=disable_experts)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_prefill0

    cache = out.past_key_values
    logits = out.logits[:, -1, :].float()
    generated: list[int] = []
    token_routes: list[dict[str, Any]] = []
    seen_ids = set(prompt_ids[-64:])

    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens):
        # Light repetition penalty for readable greedy decoding on base checkpoints
        if repetition_penalty != 1.0 and seen_ids:
            idx_t = torch.tensor(list(seen_ids), device=device, dtype=torch.long)
            vals = logits[0, idx_t]
            logits[0, idx_t] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)

        next_id = int(torch.argmax(logits[0]).item())
        generated.append(next_id)
        seen_ids.add(next_id)

        if not disable_experts:
            rs = model.routing_stats()
            loads = rs.get("avg_per_expert_load", [])
            null_f = rs.get("avg_null_fraction", 1.0)
            if null_f >= 0.65 or not loads or max(loads) < 0.15:
                winner = "ANCHOR"
            else:
                winner = expert_names[int(max(range(len(loads)), key=lambda i: loads[i]))]
            token_routes.append({"tok_id": next_id, "winner": winner, "loads": [round(v, 2) for v in loads], "null": round(null_f, 2)})

        if next_id == eos_id:
            break

        step_x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = model(step_x, past_key_values=cache, use_cache=True, return_logits=True, disable_experts=disable_experts)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_s = max(1e-6, time.perf_counter() - t_dec0)

    # Summarize routing distribution across generated tokens
    route_counts: dict[str, int] = {}
    for tr in token_routes:
        w = tr["winner"]
        route_counts[w] = route_counts.get(w, 0) + 1

    return {
        "generated_ids": generated,
        "num_tokens": len(generated),
        "prefill_ms": round(prefill_s * 1000.0, 1),
        "decode_tok_s": round(len(generated) / decode_s, 1),
        "route_counts": route_counts,
        "token_routes": token_routes,
    }


def main() -> None:
    args = parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    expert_names: list[str] = []
    for p in args.experts:
        m, _ = load_expert_package(p)
        expert_names.extend(m.expert_names)

    lock_ctx = (
        GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True)
        if (args.gpu_lock_dir and gpu_idx is not None)
        else nullcontext()
    )

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)
        moe = CrowdV17DeltaMoE.from_merged_packages(anchor, args.experts, top_k=args.top_k, null_threshold=args.null_threshold)

        # Warmup 1 pass on GPU so decode timing is steady-state
        _ = greedy_generate(moe, [cfg.bos_token_id, 100, 101], 4, cfg.eos_token_id, device, dtype, expert_names, disable_experts=False)

        report: dict[str, Any] = {"experts": expert_names, "top_k": args.top_k, "prompts": {}}
        for name, prompt in DEFAULT_PROMPTS:
            enc = tok.encode(prompt)
            ids = [cfg.bos_token_id] + list(enc.ids)

            base_out = greedy_generate(
                moe, ids, args.max_new_tokens, cfg.eos_token_id, device, dtype, expert_names,
                disable_experts=True, repetition_penalty=args.repetition_penalty,
            )
            moe_out = greedy_generate(
                moe, ids, args.max_new_tokens, cfg.eos_token_id, device, dtype, expert_names,
                disable_experts=False, repetition_penalty=args.repetition_penalty,
            )

            base_text = tok.decode(base_out["generated_ids"])
            moe_text = tok.decode(moe_out["generated_ids"])

            # Build readable per-token trace for first 24 tokens
            trace_parts = []
            for tr in moe_out["token_routes"][:24]:
                piece = tok.decode([tr["tok_id"]]).replace("\n", "\\n")
                trace_parts.append(f"{piece}[{tr['winner']}]")

            print(f"\n================ PROMPT: {name} ================", flush=True)
            print(f"Prompt: {prompt!r}", flush=True)
            print(f"[Anchor 1B | {base_out['decode_tok_s']} tok/s] -> {base_text!r}", flush=True)
            print(f"[MoE 1B    | {moe_out['decode_tok_s']} tok/s | routes={moe_out['route_counts']}] -> {moe_text!r}", flush=True)
            print(f"Token trace (first 24): {' '.join(trace_parts)}", flush=True)

            report["prompts"][name] = {
                "prompt": prompt,
                "anchor_text": base_text,
                "anchor_decode_tok_s": base_out["decode_tok_s"],
                "moe_text": moe_text,
                "moe_decode_tok_s": moe_out["decode_tok_s"],
                "route_counts": moe_out["route_counts"],
                "trace_sample": " ".join(trace_parts),
            }

        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== SAVED DEMO OUTPUT TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
