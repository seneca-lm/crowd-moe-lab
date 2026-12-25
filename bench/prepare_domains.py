"""Domain Shard Classifier & Splitter for Crowd-v1.7 (65k BPE) and SENECA (49k BPE) uint16 `.bin` shards.

Splits tokenized documents strictly at EOS boundaries into clean Train & Held-out Val shards for:
  - `code`   (Python, C/C++, JS/TS, Rust, HTML/CSS, shell/config code)
  - `math`   (equations, LaTeX, proofs, calculations, mathematical reasoning)
  - `german` (German text; falls back to `science` if German share is low)
  - `general` (broad English prose / web / replay mix)
  - `cross_val` (held-out sequences stitching real Code + Math + German/Science docs back-to-back!)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from tokenizers import Tokenizer


CODE_RE = re.compile(
    r"(\bdef\s+\w+\s*\(|\bclass\s+\w+|\bimport\s+\w+|\breturn\b|\bfunction\s*\(|\bconst\s+\w+\s*=|"
    r"\bpublic\s+static\b|#include\s*<|fn\s+\w+\s*\(|=>\s*\{|;\s*\n|\{\s*\n|\}\s*;|\bprintf\b|\bconsole\.log\b)"
)
MATH_RE = re.compile(
    r"(\\frac\{|\\sum|\\int|\\sqrt|\\alpha|\\beta|\\theta|\\mathbb\{|\\begin\{equation\}|"
    r"\btheorem\b|\blemma\b|\bproof\b|\bpolynomial\b|\bderivative\b|\bintegral\b|\bmatrix\b|\beigenvalue\b|"
    r"\bequation\b|\bsolve for\b|\bprobability\b|\b\d+\s*[\+\-\*\/\^=]\s*\d+\s*=\s*\d+)",
    re.IGNORECASE,
)
GERMAN_RE = re.compile(
    r"\b(und|der|die|das|nicht|ist|mit|auf|für|von|ein|eine|sich|dem|des|werden|auch|als|nach|bei|oder|über|durch|aber|wenn|wie|noch|nur|kann|sind)\b",
    re.IGNORECASE,
)
SCIENCE_RE = re.compile(
    r"\b(protein|molecule|cell|genome|quantum|electron|thermodynamic|catalyst|algorithm|neural|"
    r"hypothesis|experiment|clinical|spectrum|telescope|galaxy|chromosome|enzyme|antibody|isotope)\b",
    re.IGNORECASE,
)


def classify_text(text: str) -> str:
    n_chars = max(1, len(text))
    code_hits = len(CODE_RE.findall(text))
    symbol_density = sum(text.count(ch) for ch in "{}[]();=<>_") / n_chars
    if code_hits >= 3 or (code_hits >= 2 and symbol_density > 0.045):
        return "code"

    math_hits = len(MATH_RE.findall(text))
    latex_hits = text.count("\\") + text.count("$")
    if math_hits >= 3 or (math_hits >= 2 and latex_hits >= 4):
        return "math"

    words = re.findall(r"[A-Za-zÄÖÜäöüß]+", text)
    if len(words) >= 25:
        de_hits = len(GERMAN_RE.findall(text))
        umlaut_hits = sum(text.count(ch) for ch in "äöüßÄÖÜ")
        if (de_hits / len(words)) >= 0.14 and (umlaut_hits >= 1 or (de_hits / len(words)) >= 0.22):
            return "german"

    sci_hits = len(SCIENCE_RE.findall(text))
    if sci_hits >= 4:
        return "science"

    return "general"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split tokenized uint16 shards into domain-specific train/val bins.")
    p.add_argument("--input-glob", nargs="+", required=True, help="One or more globs matching uint16 .bin shards")
    p.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    p.add_argument("--eos-id", type=int, default=65473, help="EOS token id (65473 for Crowd-v1.7, 1 for SENECA v4)")
    p.add_argument("--max-files", type=int, default=32)
    p.add_argument("--min-file-bytes", type=int, default=1_000_000, help="Skip tiny helper/canary .bin files")
    p.add_argument("--max-tokens-per-domain", type=int, default=16_000_000)
    p.add_argument("--min-doc-tokens", type=int, default=96)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--out-dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    matched: list[str] = []
    for pat in args.input_glob:
        matched.extend(sorted(glob.glob(pat)))
    files = [fp for fp in dict.fromkeys(matched) if Path(fp).stat().st_size >= args.min_file_bytes][: args.max_files]
    if not files:
        raise FileNotFoundError(f"No files >= {args.min_file_bytes}B matched {args.input_glob}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[np.ndarray]] = {"code": [], "math": [], "german": [], "science": [], "general": []}
    counts: dict[str, int] = {k: 0 for k in buckets}
    all_docs = 0

    for fp in files:
        arr = np.fromfile(fp, dtype=np.uint16)
        eos_pos = np.where(arr == args.eos_id)[0]
        if len(eos_pos) < 2:
            # Fallback fixed-chunk split if shard has no explicit EOS delimiter
            chunk_sz = 1024
            starts = range(0, len(arr) - chunk_sz, chunk_sz)
            doc_slices = [arr[s : s + chunk_sz] for s in starts]
        else:
            doc_slices = []
            prev = 0
            for pos in eos_pos:
                sl = arr[prev : pos + 1]
                if len(sl) >= args.min_doc_tokens:
                    doc_slices.append(sl)
                prev = int(pos) + 1

        for sl in doc_slices:
            all_docs += 1
            sample_ids = sl[: min(len(sl), 280)].tolist()
            text = tok.decode(sample_ids)
            label = classify_text(text)
            if counts[label] < args.max_tokens_per_domain:
                buckets[label].append(sl)
                counts[label] += int(len(sl))

        if all(counts[k] >= args.max_tokens_per_domain for k in ("code", "math", "general")):
            break

    manifest: dict[str, Any] = {
        "input_files": len(files),
        "docs_scanned": all_docs,
        "eos_id": args.eos_id,
        "domains": {},
    }

    val_chunks_for_cross: dict[str, list[np.ndarray]] = {}
    for name, docs in buckets.items():
        if not docs:
            manifest["domains"][name] = {"docs": 0, "train_tokens": 0, "val_tokens": 0}
            continue
        n_val = max(1, int(len(docs) * args.val_ratio))
        val_docs = docs[:n_val]
        train_docs = docs[n_val:] if len(docs) > n_val else docs
        train_arr = np.concatenate(train_docs)
        val_arr = np.concatenate(val_docs)

        (out_dir / f"{name}_train.bin").write_bytes(train_arr.astype(np.uint16).tobytes())
        (out_dir / f"{name}_val.bin").write_bytes(val_arr.astype(np.uint16).tobytes())
        val_chunks_for_cross[name] = val_docs
        manifest["domains"][name] = {
            "docs": len(docs),
            "train_tokens": int(len(train_arr)),
            "val_tokens": int(len(val_arr)),
        }

    # Build true Cross-Domain held-out validation shard (alternating 256-token segments across top domains!)
    cross_parts: list[np.ndarray] = []
    avail = [k for k in ("code", "math", "german", "science") if k in val_chunks_for_cross and len(val_chunks_for_cross[k]) >= 2]
    if len(avail) >= 2:
        streams = {k: np.concatenate(val_chunks_for_cross[k]) for k in avail}
        seg = 256
        min_segs = min(len(v) // seg for v in streams.values())
        n_rounds = min(min_segs, 512)
        for r in range(n_rounds):
            for k in avail:
                cross_parts.append(streams[k][r * seg : (r + 1) * seg])
        if cross_parts:
            cross_arr = np.concatenate(cross_parts)
            (out_dir / "cross_val.bin").write_bytes(cross_arr.astype(np.uint16).tobytes())
            manifest["cross_val"] = {"domains": avail, "tokens": int(len(cross_arr))}

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
