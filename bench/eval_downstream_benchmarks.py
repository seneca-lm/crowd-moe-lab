"""Downstream Multiple-Choice Benchmark Evaluation (ARC-Easy, ARC-Challenge, MMLU-STEM, German MMMLU).

Evaluates the frozen 1B Crowd-v1.7 Anchor head-to-head against our asynchronously trained
Delta-MoE checkpoints (`Stage 6 99M/expert INT4 Code+Math+German` and `Stage 4 33M/expert 5-Domain`)
using standard EleutherAI `lm-eval` log-likelihood scoring (`acc` and char-length `acc_norm`),
plus per-benchmark expert routing telemetry!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

from datasets import load_dataset
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from crowd_moe import CrowdV17Config, CrowdV17DeltaMoE, GpuFileLock
from bench.run_v17_1b_test import load_1b_anchor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real Downstream Benchmarks: ARC-Easy, ARC-Challenge, MMLU-STEM, German MMMLU.")
    p.add_argument("--anchor-model", type=str, required=True)
    p.add_argument("--anchor-engram", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default="/home/drluc/rggt-v17-Mq6PS42T/source/tokenizer.json")
    p.add_argument("--stage6-dir", type=str, default="runs/v17_1b_4b_spec_finale")
    p.add_argument("--stage4-dir", type=str, default="runs/v17_1b_sibling_5domain")
    p.add_argument("--arc-limit", type=int, default=1000, help="Max ARC-Easy / ARC-Challenge test items (0 = all)")
    p.add_argument("--mmlu-de-limit", type=int, default=600, help="Max German MMMLU items")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-json", type=str, default="runs/downstream_mc_eval.json")
    return p.parse_args()


def _load_arc(subset: str, limit: int) -> list[dict[str, Any]]:
    ds = load_dataset("allenai/ai2_arc", subset, split="test")
    items: list[dict[str, Any]] = []
    for row in ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans_key = row["answerKey"]
        if ans_key not in labels:
            continue
        gold = labels.index(ans_key)
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        choices = [" " + t.strip() for t in texts]
        items.append({"prompt": prompt, "choices": choices, "gold": gold})
        if limit > 0 and len(items) >= limit:
            break
    return items


def _load_mmlu_stem() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    subjects = [
        "college_computer_science",
        "high_school_computer_science",
        "high_school_mathematics",
        "elementary_mathematics",
        "conceptual_physics",
        "high_school_biology",
        "high_school_chemistry",
    ]
    letter_items: list[dict[str, Any]] = []
    text_items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    for sub in subjects:
        ds = load_dataset("cais/mmlu", sub, split="test")
        for row in ds:
            q = row["question"].strip()
            ch = [c.strip() for c in row["choices"]]
            gold = int(row["answer"])
            # Standard 0-shot letter prompt
            l_prompt = f"Question: {q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            letter_items.append({"prompt": l_prompt, "choices": [" A", " B", " C", " D"], "gold": gold})
            # Base-model continuation text prompt (cleaner signal for pre-SFT base checkpoints)
            t_prompt = f"Question: {q}\nAnswer:"
            text_items.append({"prompt": t_prompt, "choices": [" " + c for c in ch], "gold": gold})
    return letter_items, text_items


def _load_mmmlu_german(limit: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ds = load_dataset("openai/MMMLU", "DE_DE", split="test")
    letter_items: list[dict[str, Any]] = []
    text_items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]
    # Sample evenly across all subjects (stride through dataset)
    step = max(1, len(ds) // max(1, limit)) if limit > 0 else 1
    for idx in range(0, len(ds), step):
        row = ds[idx]
        q = str(row["Question"]).strip()
        ch = [str(row[k]).strip() for k in letters]
        ans = str(row["Answer"]).strip()
        if ans not in letters:
            continue
        gold = letters.index(ans)
        l_prompt = f"Frage: {q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAntwort:"
        letter_items.append({"prompt": l_prompt, "choices": [" A", " B", " C", " D"], "gold": gold})
        t_prompt = f"Frage: {q}\nAntwort:"
        text_items.append({"prompt": t_prompt, "choices": [" " + c for c in ch], "gold": gold})
        if limit > 0 and len(letter_items) >= limit:
            break
    return letter_items, text_items


@torch.no_grad()
def evaluate_mc_task(
    model,
    tok: Tokenizer,
    items: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    max_seq_len: int = 512,
) -> dict[str, Any]:
    """Computes exact EleutherAI-style `acc` and character-normalized `acc_norm` + routing stats."""
    model.eval()
    is_moe = isinstance(model, CrowdV17DeltaMoE)
    if is_moe:
        model.set_collect_stats(True)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    # Flatten all (item_idx, choice_idx, full_ids, ctx_len, char_len) candidates for fast batched scoring
    flat_cands: list[tuple[int, int, list[int], int, int]] = []
    for i, it in enumerate(items):
        ctx_ids = tok.encode(it["prompt"]).ids
        for c_idx, ch in enumerate(it["choices"]):
            full_ids = tok.encode(it["prompt"] + ch).ids
            # Fallback if BPE merged boundary token: ensure at least 1 scored token
            ctx_len = len(ctx_ids)
            if len(full_ids) <= ctx_len:
                full_ids = ctx_ids + tok.encode(ch).ids
            if len(full_ids) > max_seq_len:
                trim = len(full_ids) - max_seq_len
                full_ids = full_ids[trim:]
                ctx_len = max(1, ctx_len - trim)
            flat_cands.append((i, c_idx, full_ids, ctx_len, max(1, len(ch.strip()))))

    # Sort by length to minimize padding waste!
    flat_cands.sort(key=lambda x: len(x[2]))

    scores_raw: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
    scores_norm: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
    null_fracs: list[float] = []
    load_sum: list[float] | None = None
    n_stat_batches = 0

    for start in range(0, len(flat_cands), batch_size):
        chunk = flat_cands[start : start + batch_size]
        max_l = max(len(c[2]) for c in chunk)
        inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, (_, _, fids, _, _) in enumerate(chunk):
            inp[bi, : len(fids)] = torch.tensor(fids, dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = model(inp, return_logits=True)
        logits = out.logits.float()  # [B, L, V]
        logp = F.log_softmax(logits[:, :-1, :], dim=-1)  # predicts token t+1 at index t

        for bi, (item_i, ch_i, fids, ctx_l, ch_chars) in enumerate(chunk):
            end_l = len(fids)
            s_pos = max(1, ctx_l)
            if s_pos >= end_l:
                s_pos = max(1, end_l - 1)
            tgt_ids = inp[bi, s_pos:end_l]
            tok_lp = logp[bi, s_pos - 1 : end_l - 1, :].gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)
            ll = float(tok_lp.sum().item())
            scores_raw[item_i][ch_i] = ll
            scores_norm[item_i][ch_i] = ll / float(ch_chars)

        if is_moe:
            st = model.routing_stats()
            if st:
                null_fracs.append(st["avg_null_fraction"])
                loads = st["avg_per_expert_load"]
                if load_sum is None:
                    load_sum = list(loads)
                else:
                    for j in range(len(loads)):
                        load_sum[j] += loads[j]
                n_stat_batches += 1

    corr_raw = sum(1 for i, it in enumerate(items) if int(max(range(len(scores_raw[i])), key=lambda k: scores_raw[i][k])) == it["gold"])
    corr_norm = sum(1 for i, it in enumerate(items) if int(max(range(len(scores_norm[i])), key=lambda k: scores_norm[i][k])) == it["gold"])
    n = max(1, len(items))
    return {
        "n": len(items),
        "acc": round(100.0 * corr_raw / n, 2),
        "acc_norm": round(100.0 * corr_norm / n, 2),
        "null_pct": round(100.0 * sum(null_fracs) / max(1, len(null_fracs)), 1) if null_fracs else 100.0,
        "loads": [round(v / max(1, n_stat_batches), 3) for v in load_sum] if load_sum else [],
    }


def main() -> None:
    args = parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print("=== Loading Benchmarks (ARC-Easy, ARC-Challenge, MMLU-STEM, German MMMLU) ===", flush=True)
    tasks: dict[str, list[dict[str, Any]]] = {}
    tasks["arc_easy"] = _load_arc("ARC-Easy", args.arc_limit)
    tasks["arc_challenge"] = _load_arc("ARC-Challenge", args.arc_limit)
    mmlu_l, mmlu_t = _load_mmlu_stem()
    tasks["mmlu_stem_letter"] = mmlu_l
    tasks["mmlu_stem_text"] = mmlu_t
    de_l, de_t = _load_mmmlu_german(args.mmlu_de_limit)
    tasks["mmmlu_de_letter"] = de_l
    tasks["mmmlu_de_text"] = de_t
    print("Loaded task sizes:", {k: len(v) for k, v in tasks.items()}, flush=True)

    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    results: dict[str, Any] = {"task_sizes": {k: len(v) for k, v in tasks.items()}, "models": {}}

    with lock_ctx:
        cfg = CrowdV17Config()
        anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

        s6_dir = Path(args.stage6_dir)
        s6_pkgs = [
            s6_dir / "exp99m_code_wire_int4.safetensors",
            s6_dir / "exp99m_math_wire_int4.safetensors",
            s6_dir / "exp99m_german_wire_int4.safetensors",
        ]
        s4_dir = Path(args.stage4_dir)
        s4_pkgs = [
            s4_dir / "exp_code_python.safetensors",
            s4_dir / "exp_code_other.safetensors",
            s4_dir / "exp_math.safetensors",
            s4_dir / "exp_science.safetensors",
            s4_dir / "exp_german.safetensors",
        ]

        model_specs: list[tuple[str, Any]] = [
            ("1b_anchor_baseline", lambda: anchor),
            ("moe_99m_int4_top1", lambda: CrowdV17DeltaMoE.from_merged_packages(anchor, s6_pkgs, top_k=1, null_threshold=0.5)),
            ("moe_99m_int4_top2_cap", lambda: CrowdV17DeltaMoE.from_merged_packages(anchor, s6_pkgs, top_k=2, null_threshold=0.5, max_gate_sum=1.0)),
            ("moe_33m_5dom_top2_cap", lambda: CrowdV17DeltaMoE.from_merged_packages(anchor, s4_pkgs, top_k=2, null_threshold=0.5, max_gate_sum=1.0)),
        ]

        for mname, builder in model_specs:
            t0 = time.perf_counter()
            print(f"\n=== Evaluating: {mname} ===", flush=True)
            m = builder()
            m_res: dict[str, Any] = {}
            for tname, items in tasks.items():
                r = evaluate_mc_task(m, tok, items, device, dtype, batch_size=args.batch_size)
                m_res[tname] = r
                print(
                    f"  [{mname:22s} | {tname:17s}] acc={r['acc']:5.2f}% | acc_norm={r['acc_norm']:5.2f}% | null={r['null_pct']:5.1f}% | loads={r['loads']}",
                    flush=True,
                )
            m_res["elapsed_s"] = round(time.perf_counter() - t0, 1)
            results["models"][mname] = m_res
            if m is not anchor:
                del m
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== SAVED DOWNSTREAM BENCHMARK RESULTS TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
