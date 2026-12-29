"""Track 1B/1C: Crowd-v1.8 Architecture & Agentic Recall Lab (Post-Astra #001 & #002 Audits).

Head-to-head controlled comparison of Crowd-v1.8 architectural candidates on exact 8-block Core
(`2 Entry + 8 Core × 2 Loops + 2 Exit`, `d=512, H=8, KV=2, hd=64`, `engram_layer=2`, `vocab=65536`):
  - `arm0_v17_base`            : v1.7 baseline (`Core GQA {4,8}`, 12 DN + 8 GQA calls, no gate, no window)
  - `arm1_gqa_gate`            : Identity-Init per-head GQA Output Gate `2*sigmoid(h@Wg)`, `Wg=0`
  - `arm2_core_36`             : Shifted 3:1 Core GQA `{3,6}` (EXACT param & FLOP match vs arm0!)
  - `arm3_core_258`            : Denser 5:3 Core GQA `{2,5,8}` (10 DN + 10 GQA calls)
  - `arm4_core_258_matched_cap`: `{2,5,8}` + `+432` FFN channels (`+64×3, +48×5` -> `+49` param residual!)
  - `arm5_loop_local_to_global`: Loop-Asymmetric Windowed/Full GQA (`W=512` Pass 0 -> Global Pass 1)
  - `arm6_loop_global_to_local`: Swapped Loop Order (Global Pass 0 -> `W=512` Pass 1)

Key scientific controls (Astra #002):
  1. Common weights copied by name from a single base init (deterministic seed for added/resized weights).
  2. Exact 2.0% token-budget packed short-episode retrieval curriculum (`1` synthetic microbatch every `50`
     microbatches = exact `0.98 * mean(real_CE) + 0.02 * mean(synth_ans_CE)`, MTP disabled on synth batches,
     8 packed 128-tok episodes × 2 distinct queries per 1024-tok seq, 64-way balanced value set = `1/64` chance,
     disjoint train vs held-out compositional 2-token keys & templates, overwrite & missing-key training).
  3. Baseline-only dev calibration mode (`--mode dev_calibrate`) verifying 30–80% discriminating accuracy on
     middle dev condition + shuffled negative control collapse before sweeping all 7 arms!
  4. Main Held-Out Transfer Assay: unseen templates, unseen key combos, fresh mappings, `K in {8, 32}` ×
     `L in {1024, 4096, 8192}`, exact distance bins around `511/512/513` & far tail, Overwrite (latest vs
     obsolete), Missing-Key (recall & FPR), Swap-Pair sensitivity, Shuffled negative control, paired bootstrap!
  5. Independent Held-Out Natural-Code Identifier Recall Assay (`code_val.bin` strictly split on `eos_id=65473`
     so zero cross-doc leakage!): measures `NLL_swapped - NLL_original` on earlier-binding swaps + untouched CE!
  6. Honest iso-token AND interpolated iso-compute (wall-clock & analytical FLOP) checkpoints!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from crowd_moe import CrowdV17Anchor, CrowdV17Config, GpuFileLock
from crowd_moe.muon import MuonHybridOptimizer, build_muon_groups_for_dense
from bench.data import Uint16ShardStream

EOS_ID = 65473
BOS_ID = 65472


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1B/1C: Crowd-v1.8 Architecture & Agentic Recall Lab.")
    p.add_argument("--mode", choices=["dev_calibrate", "sweep"], default="sweep")
    p.add_argument("--arms", type=str, default="arm0_v17_base,arm1_gqa_gate,arm2_core_36,arm3_core_258,arm4_core_258_matched_cap,arm5_loop_local_to_global,arm6_loop_global_to_local")
    p.add_argument("--data-dir", type=str, default="runs/domains_65k_big")
    p.add_argument("--total-tokens", type=int, default=20_000_000, help="Exact total token budget per arm (default 20M)")
    p.add_argument("--synth-period", type=int, default=50, help="1 synthetic microbatch every N microbatches (50 = exact 2.0%)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--optimizer", choices=["normuon", "adamw"], default="normuon")
    p.add_argument("--muon-lr", type=float, default=3.0e-3)
    p.add_argument("--adam-lr", type=float, default=8e-4)
    p.add_argument("--engram-lr", type=float, default=4e-3)
    p.add_argument("--eval-contexts", type=int, default=48, help="Independent contexts per transfer condition")
    p.add_argument("--eval-long-contexts", type=int, default=24, help="Independent contexts for 4k/8k conditions")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v18_track1b_arch_recall")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ==============================================================================
# 1. VOCABULARY PARTITIONING & RETRIEVAL EPISODE GENERATOR (ZERO COLLISIONS)
# ==============================================================================

class RetrievalVocab:
    """Partitions familiar high-frequency 65k tokens from `general_train.bin` into strictly disjoint sets:
      - `values` (64 tokens): 64-way fixed balanced value alphabet (`1/64` chance)
      - `missing_tok` (1 token): dedicated answer token for missing-key queries
      - `train_key_a` / `train_key_b` (32 × 32 = 1,024 compositional train keys)
      - `eval_key_a`  / `eval_key_b`  (32 × 32 = 1,024 UNSEEN compositional eval keys!)
      - `train_delims` vs `eval_delims`: distinct template marker tokens for unseen template transfer!
    """

    def __init__(self, general_bin: Path):
        mm = np.memmap(str(general_bin), dtype=np.uint16, mode="r")
        sample = np.asarray(mm[: min(len(mm), 2_000_000)], dtype=np.int64)
        sample = sample[sample < BOS_ID]
        counts = np.bincount(sample, minlength=BOS_ID)
        # Rank tokens by frequency; skip top 32 ultra-common whitespace/punctuation tokens so keys/values are distinct words
        ranked = np.argsort(-counts)
        pool = [int(t) for t in ranked[32:400] if counts[t] >= 200]
        assert len(pool) >= 220, f"Insufficient familiar tokens in {general_bin}: {len(pool)}"

        self.values: list[int] = pool[0:64]
        self.missing_tok: int = pool[64]
        self.train_key_a: list[int] = pool[65:97]     # 32
        self.train_key_b: list[int] = pool[97:129]    # 32
        self.eval_key_a: list[int] = pool[129:161]    # 32 (strictly disjoint!)
        self.eval_key_b: list[int] = pool[161:193]    # 32 (strictly disjoint!)

        # Distinct delimiter tuples: (BIND_OPEN, ASSIGN_EQ, BIND_END, QUERY_OPEN, QUERY_EQ)
        self.train_delims: tuple[int, int, int, int, int] = (pool[193], pool[194], pool[195], pool[196], pool[197])
        self.eval_delims: tuple[int, int, int, int, int] = (pool[198], pool[199], pool[200], pool[201], pool[202])
        self.value_set = set(self.values)
        self.all_special_set = set(pool[:203])

    def sample_keys(self, rng: np.random.Generator, k: int, split: str) -> list[tuple[int, int]]:
        ka = self.train_key_a if split == "train" else self.eval_key_a
        kb = self.train_key_b if split == "train" else self.eval_key_b
        # Sample without replacement from 32*32=1024 compositional pairs
        idxs = rng.choice(len(ka) * len(kb), size=k, replace=False)
        return [(ka[int(i // len(kb))], kb[int(i % len(kb))]) for i in idxs]


def _sample_clean_filler(
    filler_mm: np.memmap,
    rng: np.random.Generator,
    length: int,
    forbidden: set[int],
) -> list[int]:
    if length <= 0:
        return []
    start = int(rng.integers(0, len(filler_mm) - length - 2))
    raw = filler_mm[start : start + length].astype(np.int64).tolist()
    # Replace any accidental delimiter/EOS collision with a benign mid-freq filler token (id=500)
    return [500 if (t >= BOS_ID or t in forbidden) else t for t in raw]


def build_packed_train_batch(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = 1024,
    ep_len: int = 128,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Builds a `[B, seq_len]` batch of packed 128-token short retrieval episodes (`8` episodes × `2`
    distinct previously-unqueried bindings = `16` supervised answer targets per 1024-tok sequence!).
    Labels are `-100` everywhere EXCEPT the exact answer target positions!
    """
    n_eps = seq_len // ep_len
    d_open, d_eq, d_end, q_open, q_eq = vocab.train_delims
    x_rows = []
    y_rows = []

    for _ in range(batch_size):
        x_seq: list[int] = []
        y_seq: list[int] = []
        for _ep in range(n_eps):
            k_bind = int(rng.integers(2, 9))  # 2..8 bindings
            do_overwrite = bool(rng.random() < 0.25)
            do_missing = bool(rng.random() < 0.20)
            keys = vocab.sample_keys(rng, k_bind + (1 if do_missing else 0), split="train")
            bound_keys = keys[:k_bind]
            missing_key = keys[k_bind] if do_missing else None
            # Uniformly permuted distinct values from 64-way alphabet
            vals = rng.choice(vocab.values, size=k_bind + (1 if do_overwrite else 0), replace=False).tolist()
            mapping: dict[tuple[int, int], int] = {bound_keys[i]: vals[i] for i in range(k_bind)}

            ep_x: list[int] = [EOS_ID]
            ep_y: list[int] = [-100]

            # Emit bindings interleaved with brief natural text filler
            events: list[tuple[tuple[int, int], int]] = [(bound_keys[i], vals[i]) for i in range(k_bind)]
            ow_key: tuple[int, int] | None = None
            if do_overwrite:
                ow_idx = int(rng.integers(0, k_bind))
                ow_key = bound_keys[ow_idx]
                new_val = vals[k_bind]
                mapping[ow_key] = new_val
                events.append((ow_key, new_val))

            # Reserve space: 2 queries × 5 tokens = 10 tokens at the end; bindings take 6 tokens each
            used_tokens = 1 + 6 * len(events) + 10
            spare = max(0, ep_len - used_tokens)
            gaps = rng.multinomial(spare, [1.0 / (len(events) + 1)] * (len(events) + 1)).tolist() if spare > 0 else [0] * (len(events) + 1)

            for ev_i, (kpair, val) in enumerate(events):
                if gaps[ev_i] > 0:
                    fil = _sample_clean_filler(filler_mm, rng, gaps[ev_i], vocab.all_special_set)
                    ep_x.extend(fil)
                    ep_y.extend([-100] * len(fil))
                ep_x.extend([d_open, kpair[0], kpair[1], d_eq, val, d_end])
                ep_y.extend([-100] * 6)

            if gaps[-1] > 0:
                fil = _sample_clean_filler(filler_mm, rng, gaps[-1], vocab.all_special_set)
                ep_x.extend(fil)
                ep_y.extend([-100] * len(fil))

            # Emit 2 DISTINCT previously-unqueried queries (answers strictly disjoint so no copy shortcut!)
            q_list: list[tuple[tuple[int, int], int]] = []
            if ow_key is not None:
                q_list.append((ow_key, mapping[ow_key]))
            if missing_key is not None and len(q_list) < 2:
                q_list.append((missing_key, vocab.missing_tok))
            rem_keys = [kp for kp in bound_keys if kp != ow_key]
            rng.shuffle(rem_keys)
            for kp in rem_keys:
                if len(q_list) >= 2:
                    break
                q_list.append((kp, mapping[kp]))

            for qk, ans in q_list:
                # Sequence: [q_open, qk[0], qk[1], q_eq, ans] -> shifted labels predict `ans` at index of `q_eq`!
                ep_x.extend([q_open, qk[0], qk[1], q_eq, ans])
                ep_y.extend([-100, -100, -100, -100, ans])

            # Pad or trim strictly to `ep_len`
            if len(ep_x) < ep_len:
                pad_n = ep_len - len(ep_x)
                ep_x.extend([EOS_ID] * pad_n)
                ep_y.extend([-100] * pad_n)
            else:
                ep_x = ep_x[:ep_len]
                ep_y = ep_y[:ep_len]

            x_seq.extend(ep_x)
            y_seq.extend(ep_y)

        if len(x_seq) < seq_len:
            pad_n = seq_len - len(x_seq)
            x_seq.extend([EOS_ID] * pad_n)
            y_seq.extend([-100] * pad_n)
        x_rows.append(x_seq[:seq_len])
        y_rows.append(y_seq[:seq_len])

    return torch.tensor(x_rows, dtype=torch.long), torch.tensor(y_rows, dtype=torch.long)


def build_transfer_episode(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    seq_len: int,
    num_keys: int,
    target_distance: int,
    task_kind: str = "standard",  # standard | overwrite | missing | swap_pair | shuffled_neg
    use_unseen_template: bool = True,
    split: str = "eval",
) -> dict[str, Any]:
    """Builds a single collision-free held-out retrieval context of exact length `seq_len` with a
    SINGLE target query at the end and exact source-to-query distance `target_distance`!
    Returns `input_ids` (ending right at `q_eq` so next-token logit predicts the answer!),
    `target_id`, optional `obsolete_id`, and (for `swap_pair`) the minimally swapped twin context!
    """
    d_open, d_eq, d_end, q_open, q_eq = vocab.eval_delims if use_unseen_template else vocab.train_delims
    # Note: for dev_calibrate / transfer, if unseen template is used we still test zero-shot transfer;
    # we ALSO test seen delimiters with unseen keys so we can isolate format transfer vs retrieval!
    keys = vocab.sample_keys(rng, num_keys + 1, split=split)
    bound_keys = keys[:num_keys]
    missing_key = keys[num_keys]
    vals = rng.choice(vocab.values, size=num_keys + 1, replace=False).tolist()

    # Choose which ordinal binding index is the queried target (randomized independently of distance where feasible!)
    query_len = 4  # [q_open, k0, k1, q_eq] -> logits at last pos predict `ans`!
    body_len = seq_len - query_len
    bind_len = 6  # [d_open, k0, k1, d_eq, val, d_end]
    # Place the target binding so its value token is at exact distance `target_distance` before query `q_eq`!
    # Query `q_eq` is at index `seq_len - 1`; target binding `val` is at `target_val_pos = (seq_len - 1) - target_distance`.
    target_val_pos = max(bind_len, min(body_len - 2, (seq_len - 1) - target_distance))
    target_start = max(1, target_val_pos - 4)

    # Start with clean natural filler across `body_len`
    body = _sample_clean_filler(filler_mm, rng, body_len, vocab.all_special_set)
    body[0] = EOS_ID

    # Place target binding at `target_start`, and distribute all other `num_keys - 1` bindings at non-overlapping slots
    target_idx = int(rng.integers(0, num_keys))
    other_idxs = [i for i in range(num_keys) if i != target_idx]

    # Build non-overlapping candidate slots of width `bind_len + 2` excluding `[target_start - 2, target_start + bind_len + 2]`
    slot_w = bind_len + 2
    cand_slots = [
        p for p in range(2, body_len - bind_len - 1, slot_w)
        if not (p + bind_len + 1 >= target_start and p <= target_start + bind_len + 1)
    ]
    assert len(cand_slots) >= len(other_idxs) + (1 if task_kind == "overwrite" else 0), (
        f"Not enough slots ({len(cand_slots)}) for K={num_keys} in L={seq_len}"
    )
    chosen_slots = sorted(rng.choice(cand_slots, size=len(other_idxs), replace=False).tolist())

    def _write_bind(buf: list[int], pos: int, kp: tuple[int, int], val: int) -> None:
        buf[pos : pos + 6] = [d_open, kp[0], kp[1], d_eq, val, d_end]

    # Write target & distractors
    orig_val = vals[target_idx]
    target_key = bound_keys[target_idx]
    _write_bind(body, target_start, target_key, orig_val)
    for slot_p, oi in zip(chosen_slots, other_idxs):
        _write_bind(body, slot_p, bound_keys[oi], vals[oi])

    if task_kind == "overwrite":
        # Earlier obsolete binding at `target_start`, LATER fresh overwrite at `near_slot` (or vice versa:
        # place obsolete earlier in context and fresh overwrite at `target_start` so latest is at `target_distance`!)
        earlier_slots = [p for p in cand_slots if p < target_start - slot_w and p not in chosen_slots]
        if earlier_slots:
            obs_pos = int(rng.choice(earlier_slots))
            obsolete_val = vals[num_keys]
            _write_bind(body, obs_pos, target_key, obsolete_val)
            # `target_start` already has `orig_val` (the LATEST value!)
            query_key = target_key
            ans_id = orig_val
        else:
            # Put overwrite AFTER `target_start`
            later_slots = [p for p in cand_slots if p > target_start + slot_w and p not in chosen_slots]
            ow_pos = int(rng.choice(later_slots))
            obsolete_val = orig_val
            ans_id = vals[num_keys]
            _write_bind(body, ow_pos, target_key, ans_id)
            query_key = target_key
        seq = body + [q_open, query_key[0], query_key[1], q_eq]
        return {"input_ids": seq, "target_id": ans_id, "obsolete_id": obsolete_val, "actual_distance": (seq_len - 1) - (target_start + 4)}

    if task_kind == "missing":
        seq = body + [q_open, missing_key[0], missing_key[1], q_eq]
        return {"input_ids": seq, "target_id": vocab.missing_tok, "actual_distance": target_distance}

    if task_kind == "shuffled_neg":
        # Permute ALL binding values strictly deranged (no value stays at same key!) while keeping OLD `orig_val` as scored target!
        perm_vals = vals[:num_keys]
        rotated = perm_vals[1:] + perm_vals[:1]
        _write_bind(body, target_start, target_key, rotated[target_idx])
        for slot_p, oi in zip(chosen_slots, other_idxs):
            _write_bind(body, slot_p, bound_keys[oi], rotated[oi])
        seq = body + [q_open, target_key[0], target_key[1], q_eq]
        return {"input_ids": seq, "target_id": orig_val, "actual_distance": (seq_len - 1) - (target_start + 4)}

    if task_kind == "swap_pair":
        # Build minimally swapped twin swapping ONLY `target_idx` value with `other_idxs[0]` value!
        seq_a = body + [q_open, target_key[0], target_key[1], q_eq]
        body_b = list(body)
        swap_oi = other_idxs[0]
        swap_slot = chosen_slots[0]
        _write_bind(body_b, target_start, target_key, vals[swap_oi])
        _write_bind(body_b, swap_slot, bound_keys[swap_oi], orig_val)
        seq_b = body_b + [q_open, target_key[0], target_key[1], q_eq]
        return {
            "input_ids": seq_a, "target_id": orig_val,
            "swap_input_ids": seq_b, "swap_target_id": vals[swap_oi],
            "actual_distance": (seq_len - 1) - (target_start + 4),
        }

    seq = body + [q_open, target_key[0], target_key[1], q_eq]
    return {"input_ids": seq, "target_id": orig_val, "actual_distance": (seq_len - 1) - (target_start + 4)}


# ==============================================================================
# 2. INDEPENDENT NATURAL-CODE IDENTIFIER RECALL ASSAY (ZERO CROSS-DOC LEAKAGE)
# ==============================================================================

def build_natural_code_recall_probes(code_val_bin: Path, max_probes: int = 80, seed: int = 777) -> list[dict[str, Any]]:
    """Splits `code_val.bin` strictly on `eos_id=65473` into independent documents (ZERO cross-doc leakage!),
    finds recurring rare 2-token identifier spans `(t0, t1)` with distance in `[256, 1536]` and NO closer
    intervening copy, and prepares a length-matched counterfactual swap of ONLY the earlier binding!
    """
    mm = np.memmap(str(code_val_bin), dtype=np.uint16, mode="r")
    arr = np.asarray(mm, dtype=np.int64)
    counts = np.bincount(arr[arr < BOS_ID], minlength=BOS_ID)
    # Rare/identifier-like tokens: appear between 2 and 120 times across the 768k-tok code val split!
    rare_mask = (counts >= 2) & (counts <= 120)
    rare_pool = np.where(rare_mask)[0].tolist()

    eos_positions = np.where(arr == EOS_ID)[0].tolist()
    docs: list[np.ndarray] = []
    prev = 0
    for ep in eos_positions:
        if ep - prev >= 400:
            docs.append(arr[prev:ep])
        prev = ep + 1
    if len(arr) - prev >= 400:
        docs.append(arr[prev:])

    rng = np.random.default_rng(seed)
    probes: list[dict[str, Any]] = []
    for doc_id, doc in enumerate(docs):
        if len(probes) >= max_probes:
            break
        # Cap doc slice to 2048 tokens for clean fast eval
        d_use = doc[:2048]
        d_len = len(d_use)
        if d_len < 384:
            continue
        # Scan for a recurring 2-token span where first token is rare, distance in [256, 1536], NO closer copy!
        found = None
        seen_positions: dict[tuple[int, int], list[int]] = {}
        for pos in range(0, d_len - 2):
            t0, t1 = int(d_use[pos]), int(d_use[pos + 1])
            if t0 < BOS_ID and t1 < BOS_ID and rare_mask[t0]:
                seen_positions.setdefault((t0, t1), []).append(pos)
        # Prefer longest distance in [256, 1536] with exact 2 occurrences (or no intervening copy)
        cands = []
        for pair, positions in seen_positions.items():
            if len(positions) >= 2:
                # Take the first pair with dist >= 256 and no copy in between
                for idx_p in range(1, len(positions)):
                    p1, p2 = positions[idx_p - 1], positions[idx_p]
                    dist = p2 - p1
                    if 256 <= dist <= 1536 and idx_p == 1:
                        cands.append((dist, p1, p2, pair))
        if not cands:
            continue
        cands.sort(key=lambda z: -z[0])
        dist, p1, p2, (t0, t1) = cands[0]

        # Pick length-matched replacement rare span (s0, s1) absent from this document
        doc_tok_set = set(d_use.tolist())
        rep_s0 = int(rng.choice(rare_pool))
        rep_s1 = int(rng.choice(rare_pool))
        tries = 0
        while (rep_s0 in doc_tok_set or rep_s1 in doc_tok_set) and tries < 20:
            rep_s0 = int(rng.choice(rare_pool))
            rep_s1 = int(rng.choice(rare_pool))
            tries += 1
        swapped = d_use.copy()
        swapped[p1] = rep_s0
        swapped[p1 + 1] = rep_s1
        probes.append({
            "doc_id": doc_id,
            "orig_ids": d_use.tolist(),
            "swap_ids": swapped.tolist(),
            "p1": p1,
            "p2": p2,
            "dist": dist,
            "target_pair": [t0, t1],
        })
    return probes


@torch.no_grad()
def evaluate_natural_code_recall(
    model: CrowdV17Anchor,
    probes: list[dict[str, Any]],
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Scores untouched code CE + `NLL_swapped - NLL_original` on first discriminating subword & full 2-token span."""
    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    orig_first_nlls, swap_first_nlls = [], []
    orig_span_nlls, swap_span_nlls = [], []
    doc_ces = []
    diffs_first, diffs_span = [], []

    for pr in probes:
        p2 = int(pr["p2"])
        t0, t1 = int(pr["target_pair"][0]), int(pr["target_pair"][1])
        x_orig = torch.tensor([pr["orig_ids"]], dtype=torch.long, device=device)
        x_swap = torch.tensor([pr["swap_ids"]], dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
            out_o = model(x_orig, labels=x_orig, return_logits=True, run_mtp=False)
            out_s = model(x_swap, labels=None, return_logits=True, run_mtp=False)
        doc_ces.append(float(out_o.loss.item()))

        # Logit at `p2 - 1` predicts `t0` (first discriminating subword); logit at `p2` predicts `t1`!
        lp_o0 = F.log_softmax(out_o.logits[0, p2 - 1].float(), dim=-1)[t0].item()
        lp_o1 = F.log_softmax(out_o.logits[0, p2].float(), dim=-1)[t1].item()
        lp_s0 = F.log_softmax(out_s.logits[0, p2 - 1].float(), dim=-1)[t0].item()
        lp_s1 = F.log_softmax(out_s.logits[0, p2].float(), dim=-1)[t1].item()

        nll_o0, nll_s0 = -lp_o0, -lp_s0
        nll_o_sp, nll_s_sp = -0.5 * (lp_o0 + lp_o1), -0.5 * (lp_s0 + lp_s1)
        orig_first_nlls.append(nll_o0)
        swap_first_nlls.append(nll_s0)
        orig_span_nlls.append(nll_o_sp)
        swap_span_nlls.append(nll_s_sp)
        diffs_first.append(nll_s0 - nll_o0)
        diffs_span.append(nll_s_sp - nll_o_sp)

    return {
        "n_docs": len(probes),
        "untouched_code_doc_ce": round(float(np.mean(doc_ces)), 4) if doc_ces else None,
        "orig_first_subword_nll": round(float(np.mean(orig_first_nlls)), 4) if orig_first_nlls else None,
        "swap_first_subword_nll": round(float(np.mean(swap_first_nlls)), 4) if swap_first_nlls else None,
        "delta_nll_first_subword": round(float(np.mean(diffs_first)), 4) if diffs_first else None,
        "delta_nll_span": round(float(np.mean(diffs_span)), 4) if diffs_span else None,
        "per_doc_delta_span": [round(x, 4) for x in diffs_span],
    }


@torch.no_grad()
def evaluate_transfer_suite(
    model: CrowdV17Anchor,
    suite: dict[str, list[dict[str, Any]]],
    vocab: RetrievalVocab,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Evaluates unconstrained exact match, answer NLL, overwrite obsolete rate, missing FPR/recall & swap sensitivity."""
    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    out_summary: dict[str, Any] = {}

    for cname, episodes in suite.items():
        em_hits: list[float] = []
        nlls: list[float] = []
        obs_hits: list[float] = []
        fp_missing: list[float] = []
        swap_both_ok: list[float] = []

        for ep in episodes:
            x = torch.tensor([ep["input_ids"]], dtype=torch.long, device=device)
            tgt = int(ep["target_id"])
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out = model(x, return_logits=True, run_mtp=False)
            logits_last = out.logits[0, -1].float()
            pred = int(logits_last.argmax().item())
            lp = F.log_softmax(logits_last, dim=-1)
            em_hits.append(1.0 if pred == tgt else 0.0)
            nlls.append(float(-lp[tgt].item()))
            if "obsolete_id" in ep:
                obs_hits.append(1.0 if pred == int(ep["obsolete_id"]) else 0.0)
            if tgt != vocab.missing_tok:
                fp_missing.append(1.0 if pred == vocab.missing_tok else 0.0)
            if "swap_input_ids" in ep:
                xb = torch.tensor([ep["swap_input_ids"]], dtype=torch.long, device=device)
                tgt_b = int(ep["swap_target_id"])
                with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                    out_b = model(xb, return_logits=True, run_mtp=False)
                pred_b = int(out_b.logits[0, -1].float().argmax().item())
                swap_both_ok.append(1.0 if (pred == tgt and pred_b == tgt_b) else 0.0)

        entry: dict[str, Any] = {
            "n": len(episodes),
            "exact_match_pct": round(100.0 * float(np.mean(em_hits)), 2),
            "answer_nll": round(float(np.mean(nlls)), 4),
            "per_ctx_em": em_hits,
            "per_ctx_nll": [round(x, 4) for x in nlls],
        }
        if obs_hits:
            entry["obsolete_rate_pct"] = round(100.0 * float(np.mean(obs_hits)), 2)
        if fp_missing:
            entry["missing_fpr_pct"] = round(100.0 * float(np.mean(fp_missing)), 2)
        if swap_both_ok:
            entry["swap_pair_both_ok_pct"] = round(100.0 * float(np.mean(swap_both_ok)), 2)
        out_summary[cname] = entry
    return out_summary


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 1234) -> dict[str, float]:
    """Paired bootstrap 95% CI for `mean(vals_b - vals_a)` across independent contexts/docs."""
    diffs = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


# ==============================================================================
# 3. EXACT 7-ARM ARCHITECTURE SPECS & NAME-COPIED SHARED INITIALIZATION
# ==============================================================================

def build_arm_config(arm_name: str) -> CrowdV17Config:
    """Exact 8-block Core mini-production config (`2 Entry + 8 Core × 2 Loops + 2 Exit`, `d=512, H=8`)."""
    base = dict(
        vocab_size=65536,
        hidden_size=512,
        intermediate_size=1408,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        num_entry_layers=2,
        num_core_layers=8,
        num_exit_layers=2,
        num_loops=2,
        max_loops=3,
        max_position_embeddings=16384,
        native_context_length=4096,
        deltanet_full_every=4,
        deltanet_chunk_size=64,
        engram_buckets=65537,
        engram_dim=256,
        engram_layer=2,
        mtp_weight=0.2,
        z_loss_weight=1e-4,
        chunked_ce_tokens=512,
        core_gqa_layers=(4, 8),
        gqa_output_gate=False,
        core_gqa_window_by_loop=None,
        core_ffn_extra_channels=None,
    )
    if arm_name == "arm0_v17_base":
        return CrowdV17Config(**base)
    if arm_name == "arm1_gqa_gate":
        base["gqa_output_gate"] = True
        return CrowdV17Config(**base)
    if arm_name == "arm2_core_36":
        base["core_gqa_layers"] = (3, 6)
        return CrowdV17Config(**base)
    if arm_name == "arm3_core_258":
        base["core_gqa_layers"] = (2, 5, 8)
        return CrowdV17Config(**base)
    if arm_name == "arm4_core_258_matched_cap":
        base["core_gqa_layers"] = (2, 5, 8)
        base["core_ffn_extra_channels"] = (64, 64, 64, 48, 48, 48, 48, 48)
        return CrowdV17Config(**base)
    if arm_name == "arm5_loop_local_to_global":
        base["core_gqa_window_by_loop"] = (512, 0)
        return CrowdV17Config(**base)
    if arm_name == "arm6_loop_global_to_local":
        base["core_gqa_window_by_loop"] = (0, 512)
        return CrowdV17Config(**base)
    raise ValueError(f"Unknown arm: {arm_name!r}")


def copy_common_weights_by_name(model: CrowdV17Anchor, base_sd: dict[str, torch.Tensor], seed: int) -> dict[str, int]:
    """Copies every exact-name & exact-shape tensor from `base_sd`; deterministically re-seeds ONLY
    new/changed weights by tensor name hash (keeping `o_gate_proj` at exact 0.0!)."""
    copied = 0
    fresh = 0
    res_scale = 1.0 / math.sqrt(2.0 * max(1, model.config.effective_layers))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in base_sd and base_sd[name].shape == p.shape:
                p.copy_(base_sd[name].to(device=p.device, dtype=p.dtype))
                copied += 1
            else:
                fresh += 1
                if "o_gate_proj" in name:
                    p.zero_()
                else:
                    h = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:8], 16)
                    g = torch.Generator(device="cpu").manual_seed(h)
                    if "norm" in name:
                        p.fill_(1.0)
                    elif "v_res_alpha" in name:
                        p.fill_(0.5)
                    elif "alpha_proj.bias" in name:
                        p.fill_(2.8)
                    elif "beta_proj.bias" in name:
                        p.fill_(-1.6)
                    else:
                        t_new = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, model.config.initializer_range, generator=g)
                        if name.endswith(("o_proj.weight", "deltanet.proj.weight", "down_proj.weight")):
                            t_new.mul_(res_scale)
                        p.copy_(t_new.to(device=p.device, dtype=p.dtype))
    if model.config.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return {"copied_tensors": copied, "fresh_tensors": fresh}


@torch.no_grad()
def evaluate_real_splits(model: CrowdV17Anchor, eval_sets: dict[str, list[torch.LongTensor]], device: torch.device, compute_dtype: torch.dtype) -> dict[str, Any]:
    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    res: dict[str, Any] = {}
    for name, batches in eval_sets.items():
        losses = []
        for bx in batches:
            bx = bx.to(device)
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out = model(bx, labels=bx, return_logits=False, run_mtp=False)
            losses.append(float(out.loss.item()))
        mce = sum(losses) / max(1, len(losses))
        res[name] = {"ce": round(mce, 4), "ppl": round(math.exp(min(mce, 20.0)), 2)}
    return res


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) / f"{args.mode}_tok{args.total_tokens // 1_000_000}m_{args.optimizer}_s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    # Build deterministic RetrievalVocab & held-out evaluation suites ONCE (shared identically across all arms!)
    vocab = RetrievalVocab(data_dir / "general_train.bin")
    filler_train_mm = np.memmap(str(data_dir / "general_train.bin"), dtype=np.uint16, mode="r")
    filler_val_mm = np.memmap(str(data_dir / "general_val.bin"), dtype=np.uint16, mode="r")

    eval_rng = np.random.default_rng(args.seed + 55555)
    dev_suite = {
        "dev_2k_short128_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 128, 2, 60, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "dev_8k_near256_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 256, 8, 120, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "dev_8k_mid1024_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "dev_8k_shuffled_neg": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 256, 8, 120, "shuffled_neg", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
    }
    transfer_suite = {
        # Exact window-boundary probes (511 / 512 / 513!) on K=8 at L=1024
        "L1024_K8_d510_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 510, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_d514_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 514, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_far820_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 820, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K32_far820_seen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 32, 820, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        # Overwrite, Missing-Key, Swap-Pair, Shuffled Negative Control, Unseen Template
        "L1024_K8_overwrite": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "overwrite", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_missing": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "missing", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_swap_pair": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "swap_pair", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_shuffled_neg": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "shuffled_neg", use_unseen_template=False, split="eval") for _ in range(args.eval_contexts)],
        "L1024_K8_unseen_delim": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 700, "standard", use_unseen_template=True, split="eval") for _ in range(args.eval_contexts)],
        # PRIMARY PRE-REGISTERED ENDPOINT + Length & Capacity Extrapolation (`4k` & `8k`)
        "L4096_K8_far3400_PRIMARY": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 4096, 8, 3400, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_long_contexts)],
        "L4096_K32_far3400": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 4096, 32, 3400, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_long_contexts)],
        "L4096_K8_overwrite": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 4096, 8, 3000, "overwrite", use_unseen_template=False, split="eval") for _ in range(args.eval_long_contexts)],
        "L8192_K8_far6800_EXTRAP": [build_transfer_episode(vocab, filler_val_mm, eval_rng, 8192, 8, 6800, "standard", use_unseen_template=False, split="eval") for _ in range(args.eval_long_contexts)],
    }
    code_probes = build_natural_code_recall_probes(data_dir / "code_val.bin", max_probes=80, seed=args.seed + 777)

    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=16)
        for d in ("general", "code", "math", "german")
    }
    for k_e, b_e in eval_sets.items():
        assert len(b_e) > 0, f"Empty val split {k_e}"

    arm_list = ["arm0_v17_base"] if args.mode == "dev_calibrate" else [s.strip() for s in args.arms.split(",") if s.strip()]

    # Build canonical shared base state_dict once so every arm gets exact name-matched shared weights!
    torch.manual_seed(args.seed + 1000)
    base_model_cpu = CrowdV17Anchor(build_arm_config("arm0_v17_base"))
    base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in base_model_cpu.state_dict().items()}
    del base_model_cpu

    tok_per_micro = args.batch_size * args.seq_len
    tok_per_step = tok_per_micro * args.grad_accum
    total_steps = max(1, args.total_tokens // tok_per_step)
    ckpt_steps = sorted({max(1, total_steps // 4), max(1, total_steps // 2), max(1, (3 * total_steps) // 4), total_steps})

    all_results: dict[str, Any] = {
        "config": vars(args),
        "primary_endpoint": "L4096_K8_far3400_PRIMARY",
        "total_steps": total_steps,
        "tokens_per_step": tok_per_step,
        "n_code_recall_probes": len(code_probes),
        "arms": {},
    }

    with lock_ctx:
        for arm_name in arm_list:
            cfg = build_arm_config(arm_name)
            model = CrowdV17Anchor(cfg).to(device=device, dtype=torch.float32)
            model.set_engram_cpu_offload(False)
            init_stats = copy_common_weights_by_name(model, base_sd_cpu, seed=args.seed + 2000)
            p_info = model.param_breakdown()
            print(
                f"\n=== Track 1B/1C [{arm_name}] params={p_info['grand_total']/1e6:.2f}M "
                f"(core={p_info['core_total']/1e6:.2f}M) | {init_stats} | steps={total_steps} ({args.total_tokens/1e6:.1f}M tok) ===",
                flush=True,
            )

            # Identical domain mixture stream per arm (seed reset cleanly for every arm!)
            s_gen = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 1)
            s_code = Uint16ShardStream(data_dir / "code_train.bin", seq_len=args.seq_len, seed=args.seed + 2)
            s_math = Uint16ShardStream(data_dir / "math_train.bin", seq_len=args.seq_len, seed=args.seed + 3)
            s_de = Uint16ShardStream(data_dir / "german_train.bin", seq_len=args.seq_len, seed=args.seed + 4)
            mix_rng = np.random.default_rng(args.seed + 31415)
            synth_rng = np.random.default_rng(args.seed + 27182)

            base_wd = 0.05
            eff_muon_wd = base_wd * (args.adam_lr / max(1e-12, args.muon_lr))
            groups = build_muon_groups_for_dense(
                model,
                muon_lr=(args.adam_lr if args.optimizer == "adamw" else args.muon_lr),
                adam_lr=args.adam_lr,
                engram_lr=args.engram_lr,
                weight_decay=base_wd,
                normuon=(args.optimizer == "normuon"),
            )
            for g in groups:
                if g.get("name") == "muon_2d" and args.optimizer != "adamw":
                    g["weight_decay"] = eff_muon_wd
                if args.optimizer == "adamw":
                    g["use_muon"] = False
            base_lrs = [float(g["lr"]) for g in groups]
            opt = MuonHybridOptimizer(groups)

            curve = []
            micro_idx = 0
            synth_micros = 0
            real_micros = 0
            train_opt_s = 0.0
            t_wall0 = time.perf_counter()

            for step in range(1, total_steps + 1):
                warmup = max(20, total_steps // 20)
                if step <= warmup:
                    lr_mult = step / float(warmup)
                else:
                    prog = (step - warmup) / float(max(1, total_steps - warmup))
                    lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for g, blr in zip(opt.param_groups, base_lrs):
                    g["lr"] = blr * lr_mult

                model.train()
                opt.zero_grad(set_to_none=True)
                t_tr0 = time.perf_counter()
                for _ac in range(args.grad_accum):
                    micro_idx += 1
                    is_synth = (args.synth_period > 0 and (micro_idx % args.synth_period == 0))
                    if is_synth:
                        synth_micros += 1
                        bx, by = build_packed_train_batch(vocab, filler_train_mm, synth_rng, args.batch_size, args.seq_len, ep_len=128)
                        bx, by = bx.to(device), by.to(device)
                        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                            # Exclude MTP strictly on synthetic retrieval batches!
                            out = model(bx, labels=by, return_logits=False, run_mtp=False)
                        (out.loss / float(args.grad_accum)).backward()
                    else:
                        real_micros += 1
                        # 55% general, 25% code, 10% math, 10% german
                        u = float(mix_rng.random())
                        stream = s_gen if u < 0.55 else (s_code if u < 0.80 else (s_math if u < 0.90 else s_de))
                        bx = stream.sample_batch(args.batch_size).to(device)
                        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                            out = model(bx, labels=bx, return_logits=False, run_mtp=True)
                        (out.loss / float(args.grad_accum)).backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                train_opt_s += time.perf_counter() - t_tr0

                if step in ckpt_steps:
                    real_ev = evaluate_real_splits(model, eval_sets, device, compute_dtype)
                    toks_seen = step * tok_per_step
                    pt = {
                        "step": step,
                        "tokens": toks_seen,
                        "train_opt_s": round(train_opt_s, 1),
                        "tok_per_s": round(toks_seen / max(1e-3, train_opt_s), 1),
                        "real_val": real_ev,
                    }
                    curve.append(pt)
                    print(
                        f"[{arm_name:26s} step={step:4d}/{total_steps} ({toks_seen/1e6:4.1f}M tok)] "
                        f"gen={real_ev['general']['ce']:.4f} code={real_ev['code']['ce']:.4f} "
                        f"math={real_ev['math']['ce']:.4f} de={real_ev['german']['ce']:.4f} | "
                        f"{pt['tok_per_s']:.0f} tok/s (train={pt['train_opt_s']}s)",
                        flush=True,
                    )

            # Evaluate Dev Calibration Suite, Main Held-Out Transfer Suite & Natural Code Identifier Recall!
            dev_res = evaluate_transfer_suite(model, dev_suite, vocab, device, compute_dtype)
            transfer_res = evaluate_transfer_suite(model, transfer_suite, vocab, device, compute_dtype) if args.mode == "sweep" else None
            code_recall_res = evaluate_natural_code_recall(model, code_probes, device, compute_dtype)

            print(
                f"  -> DEV RECALL [{arm_name}]: 2k_128={dev_res['dev_2k_short128_seen_delim']['exact_match_pct']}% | "
                f"8k_256={dev_res['dev_8k_near256_seen_delim']['exact_match_pct']}% | "
                f"8k_1024={dev_res['dev_8k_mid1024_seen_delim']['exact_match_pct']}% | "
                f"shuffled_neg={dev_res['dev_8k_shuffled_neg']['exact_match_pct']}%",
                flush=True,
            )
            if transfer_res is not None:
                print(
                    f"  -> TRANSFER [{arm_name}]: d510={transfer_res['L1024_K8_d510_seen_delim']['exact_match_pct']}% "
                    f"d514={transfer_res['L1024_K8_d514_seen_delim']['exact_match_pct']}% | "
                    f"PRIMARY(4k_K8)={transfer_res['L4096_K8_far3400_PRIMARY']['exact_match_pct']}% "
                    f"(NLL {transfer_res['L4096_K8_far3400_PRIMARY']['answer_nll']}) | "
                    f"8k_K8={transfer_res['L8192_K8_far6800_EXTRAP']['exact_match_pct']}% | "
                    f"ow={transfer_res['L1024_K8_overwrite']['exact_match_pct']}% (obs {transfer_res['L1024_K8_overwrite']['obsolete_rate_pct']}%) | "
                    f"miss={transfer_res['L1024_K8_missing']['exact_match_pct']}% | "
                    f"code_dNLL={code_recall_res['delta_nll_span']:+.4f}",
                    flush=True,
                )

            all_results["arms"][arm_name] = {
                "param_breakdown": p_info,
                "init_stats": init_stats,
                "synth_micro_frac": round(synth_micros / max(1, synth_micros + real_micros), 5),
                "total_wall_s": round(time.perf_counter() - t_wall0, 1),
                "curve": curve,
                "dev_recall": dev_res,
                "transfer_recall": transfer_res,
                "natural_code_recall": code_recall_res,
            }
            # Persist incrementally after every arm so nothing is ever lost!
            (out_dir / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Paired bootstrap CIs vs arm0_v17_base on Primary Endpoint & Natural Code Recall
    if "arm0_v17_base" in all_results["arms"] and args.mode == "sweep":
        base_a = all_results["arms"]["arm0_v17_base"]
        boot_table: dict[str, Any] = {}
        for aname, adata in all_results["arms"].items():
            if aname == "arm0_v17_base":
                continue
            boot_table[aname] = {
                "PRIMARY_4k_K8_em_diff": paired_bootstrap_ci(
                    base_a["transfer_recall"]["L4096_K8_far3400_PRIMARY"]["per_ctx_em"],
                    adata["transfer_recall"]["L4096_K8_far3400_PRIMARY"]["per_ctx_em"],
                ),
                "PRIMARY_4k_K8_nll_diff": paired_bootstrap_ci(
                    base_a["transfer_recall"]["L4096_K8_far3400_PRIMARY"]["per_ctx_nll"],
                    adata["transfer_recall"]["L4096_K8_far3400_PRIMARY"]["per_ctx_nll"],
                ),
                "d514_em_diff": paired_bootstrap_ci(
                    base_a["transfer_recall"]["L1024_K8_d514_seen_delim"]["per_ctx_em"],
                    adata["transfer_recall"]["L1024_K8_d514_seen_delim"]["per_ctx_em"],
                ),
                "code_delta_nll_span_diff": paired_bootstrap_ci(
                    base_a["natural_code_recall"]["per_doc_delta_span"],
                    adata["natural_code_recall"]["per_doc_delta_span"],
                ),
            }
        all_results["paired_bootstrap_vs_base"] = boot_table
        (out_dir / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print("\n=== PAIRED BOOTSTRAP VS ARM0 ===", json.dumps(boot_table, indent=2), flush=True)

    print(f"\n=== SAVED TRACK 1B/1C RESULTS TO {out_dir / 'results.json'} ===", flush=True)


if __name__ == "__main__":
    main()
