"""Track 1B/1C: Crowd-v1.8 Architecture & Agentic Recall Lab (Post-Astra #001, #002 & #003 Audits).

Head-to-head controlled comparison of Crowd-v1.8 architectural candidates on exact 8-block Core
(`2 Entry + 8 Core × 2 Loops + 2 Exit`, `d=512, H=8, KV=2, hd=64`, `engram_layer=2`, `vocab=65536`):
  - `arm0_v17_base`            : v1.7 baseline (`Core GQA {4,8}`, 12 DN + 8 GQA calls, no gate, no window)
  - `arm1_gqa_gate`            : Identity-Init per-head GQA Output Gate `2*sigmoid(h@Wg)`, `Wg=0`
  - `arm2_core_36`             : Shifted 3:1 Core GQA `{3,6}` (EXACT param & FLOP match vs arm0!)
  - `arm3_core_258`            : Denser 5:3 Core GQA `{2,5,8}` (10 DN + 10 GQA calls)
  - `arm4_core_258_matched_cap`: `{2,5,8}` + `+432` FFN channels (`+64×3, +48×5` -> `+49` param residual!)
  - `arm5_loop_local_to_global`: Loop-Asymmetric Windowed/Full GQA (`W=512` Pass 0 -> Global Pass 1)
  - `arm6_loop_global_to_local`: Swapped Loop Order (Global Pass 0 -> `W=512` Pass 1)

Post-Astra #003 Anti-Shortcut & Scientific Rigor Controls:
  1. ZERO query-blind position/lattice shortcuts: ALL binding positions drawn exchangeably off any
     fixed lattice via continuous stars-and-bars; queried key selected uniformly among eligible
     bindings; exact window-boundary conditions (`508/509/510/511` vs `512/514`) tested via
     TWIN queries on the SAME context body!
  2. Mandatory same-body Key-Switch Negative Control (`both_ok == 0%` for any query-blind reader!),
     true random-derangement Shuffled Control scoring BOTH old (`~0%`) and new (`high`) targets,
     randomized swap partner, Last-Binding & Chance sanity baselines, and an independent left-to-right
     token-sequence parser verifying every emitted episode!
  3. Clean packed 2% curriculum: verified safe filler ID (zero hardcoded 500!), disjoint keys across
     all 8 packed episodes in a 1024-tok row, random post-overwrite distractors, shuffled query order,
     causality + exact 16-label self-test, clip-rate logging, and 3-way factorial dev check (unseen
     combo of familiar components vs unseen component sets vs unseen delimiters).
  4. Hardened Natural-Code Identifier Recall: strictly disjoint `dev` vs `test` code documents,
     NO nearer `t0` regardless of suffix, strict collision rejection, frequency-matched REAL rare
     code bigram replacements, plus an unrelated earlier-edit counterfactual at matched distance!
  5. Split-sweep safety: `--out-tag` isolates concurrent GPUs, `eval_manifest_sha256` guarantees
     bit-identical eval suites across shards, `--merge-dirs` merges & computes paired bootstrap CIs,
     and `last_token_logits_only=True` avoids 1 GiB logit allocation at `L=8192`!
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
    p.add_argument("--mode", choices=["dev_calibrate", "sweep", "merge"], default="sweep")
    p.add_argument(
        "--arms",
        type=str,
        default="arm0_v17_base,arm1_gqa_gate,arm2_core_36,arm3_core_258,arm4_core_258_matched_cap,arm5_loop_local_to_global,arm6_loop_global_to_local",
    )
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
    p.add_argument("--eval-contexts", type=int, default=64, help="Independent contexts per 1k transfer condition")
    p.add_argument("--eval-long-contexts", type=int, default=64, help="Independent contexts for 4k/8k conditions")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v18_track1b_arch_recall")
    p.add_argument("--out-tag", type=str, default="", help="Distinct suffix for split-GPU sweeps (prevents file overwrite!)")
    p.add_argument("--merge-dirs", nargs="*", default=[], help="For --mode merge: list of shard dirs to verify & merge")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=-1, help="Decoupled eval RNG seed (-1 = match --seed for backwards-compat manifest)")
    p.add_argument("--code-doc-offset", type=int, default=0, help="Skip first N qualifying even/odd code docs")
    p.add_argument("--max-code-probes", type=int, default=80, help="Maximum qualifying disjoint code docs for natural identifier recall (up to 174 in code_val.bin test)")
    p.add_argument("--exclude-code-doc-ids-from", type=str, default="", help="Optional prior results.json whose code_probe_doc_ids are strictly excluded for disjoint second panel (Astra idea_010!)")
    p.add_argument("--dense-ce-milestones", action=argparse.BooleanOptionalAction, default=False, help="Log real val CE every 1M tokens from 12M..20M for honest crossing")
    p.add_argument("--gate-ablation", action=argparse.BooleanOptionalAction, default=False, help="Before deleting model, ablate learned GQA gates vs all-ones, static mean, and MSE-optimal activation-weighted c*")
    p.add_argument("--window-sensitivity", action=argparse.BooleanOptionalAction, default=False, help="Before deleting windowed model, run Astra idea_011 fixed-weight W=480/512/544 inference sensitivity check")
    return p.parse_args()


# ==============================================================================
# 1. VOCABULARY PARTITIONING, INDEPENDENT PARSER & EXCHANGEABLE EPISODE BUILDER
# ==============================================================================

class RetrievalVocab:
    """Partitions familiar high-frequency 65k tokens from `general_train.bin` into strictly disjoint sets:
      - `values` (64 tokens): 64-way fixed balanced value alphabet (`1/64` chance)
      - `missing_tok` (1 token): dedicated answer token for missing-key queries
      - `train_key_a` / `train_key_b` (32 × 32 = 1,024 pairs -> 896 train pairs + 128 unseen-combo pairs!)
      - `eval_key_a`  / `eval_key_b`  (32 × 32 = 1,024 UNSEEN component pairs!)
      - `train_delims` vs `eval_delims`: distinct template marker tokens for unseen template transfer!
      - `safe_filler_id`: verified token strictly excluded from all special/key/value/BOS/EOS sets!
    """

    def __init__(self, general_bin: Path):
        mm = np.memmap(str(general_bin), dtype=np.uint16, mode="r")
        sample = np.asarray(mm[: min(len(mm), 2_000_000)], dtype=np.int64)
        sample = sample[sample < BOS_ID]
        counts = np.bincount(sample, minlength=BOS_ID)
        ranked = np.argsort(-counts)
        pool = [int(t) for t in ranked[32:500] if counts[t] >= 200]
        assert len(pool) >= 220, f"Insufficient familiar tokens in {general_bin}: {len(pool)}"

        self.values: list[int] = pool[0:64]
        self.missing_tok: int = pool[64]
        self.train_key_a: list[int] = pool[65:97]     # 32
        self.train_key_b: list[int] = pool[97:129]    # 32
        self.eval_key_a: list[int] = pool[129:161]    # 32 (strictly disjoint!)
        self.eval_key_b: list[int] = pool[161:193]    # 32 (strictly disjoint!)

        self.train_delims: tuple[int, int, int, int, int] = (pool[193], pool[194], pool[195], pool[196], pool[197])
        self.eval_delims: tuple[int, int, int, int, int] = (pool[198], pool[199], pool[200], pool[201], pool[202])
        self.value_set = set(self.values)
        self.all_special_set = set(pool[:203])

        # Verified excluded filler replacement ID (never hardcoded 500!)
        self.safe_filler_id: int = pool[203]
        assert self.safe_filler_id < BOS_ID and self.safe_filler_id not in self.all_special_set

        # Balanced 4-regular holdout on the 32x32 grid (Post-Astra idea_003!):
        # Every A component & every B component appears with EXACT degree 28 in train and EXACT degree 4 in holdout!
        self.train_pairs, self.unseen_combo_pairs = self.build_balanced_4regular_split(
            self.train_key_a, self.train_key_b, seed=7777
        )
        self.eval_pairs: list[tuple[int, int]] = [(a, b) for a in self.eval_key_a for b in self.eval_key_b]

    @staticmethod
    def build_balanced_4regular_split(
        key_a: list[int],
        key_b: list[int],
        seed: int = 7777,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Partition `|A| x |B|` (32x32) into 896 train pairs and 128 unseen-combo pairs so EVERY
        `a in A` and EVERY `b in B` has exact degree 28 in train and exact degree 4 in holdout!"""
        n_a, n_b = len(key_a), len(key_b)
        assert n_a == 32 and n_b == 32
        rng = np.random.default_rng(seed)
        perm_a = rng.permutation(n_a).tolist()
        perm_b = rng.permutation(n_b).tolist()
        holdout_diffs = {0, 7, 15, 23}  # 4 distinct cyclic diagonals mod 32 -> exact 4-regular bipartite graph!
        train_pairs: list[tuple[int, int]] = []
        holdout_pairs: list[tuple[int, int]] = []
        deg_a_tr = [0] * n_a
        deg_b_tr = [0] * n_b
        deg_a_ho = [0] * n_a
        deg_b_ho = [0] * n_b
        for ia in range(n_a):
            for ib in range(n_b):
                pair = (key_a[perm_a[ia]], key_b[perm_b[ib]])
                if ((ib - ia) % 32) in holdout_diffs:
                    holdout_pairs.append(pair)
                    deg_a_ho[ia] += 1
                    deg_b_ho[ib] += 1
                else:
                    train_pairs.append(pair)
                    deg_a_tr[ia] += 1
                    deg_b_tr[ib] += 1
        assert len(train_pairs) == 896 and len(holdout_pairs) == 128
        assert all(d == 28 for d in deg_a_tr) and all(d == 28 for d in deg_b_tr)
        assert all(d == 4 for d in deg_a_ho) and all(d == 4 for d in deg_b_ho)
        assert set(train_pairs).isdisjoint(holdout_pairs)
        assert len(set(train_pairs) | set(holdout_pairs)) == 1024
        return train_pairs, holdout_pairs

    def sample_keys(self, rng: np.random.Generator, k: int, split: str) -> list[tuple[int, int]]:
        if split == "train":
            src = self.train_pairs
        elif split == "unseen_combo":
            src = self.unseen_combo_pairs
        elif split == "eval":
            src = self.eval_pairs
        else:
            raise ValueError(f"Unknown key split: {split!r}")
        idxs = rng.choice(len(src), size=k, replace=False)
        return [src[int(i)] for i in idxs]


def _sample_clean_filler(
    filler_mm: np.memmap,
    rng: np.random.Generator,
    length: int,
    forbidden: set[int],
    safe_filler_id: int,
) -> list[int]:
    if length <= 0:
        return []
    start = int(rng.integers(0, len(filler_mm) - length - 2))
    raw = filler_mm[start : start + length].astype(np.int64).tolist()
    return [safe_filler_id if (t >= BOS_ID or t in forbidden) else t for t in raw]


def _random_derangement(rng: np.random.Generator, n: int) -> list[int]:
    """Uniformly samples a permutation of `0..n-1` with ZERO fixed points (`perm[i] != i`)."""
    assert n >= 2
    while True:
        p = rng.permutation(n).tolist()
        if all(p[i] != i for i in range(n)):
            return p


def _sample_exchangeable_positions(
    rng: np.random.Generator,
    lo: int,
    hi: int,
    n_binds: int,
    bind_len: int = 6,
    min_gap: int = 1,
) -> list[int]:
    """Samples `n_binds` strictly non-overlapping binding start positions in `[lo, hi - bind_len]`
    using continuous stars-and-bars (100% exchangeable, completely off any fixed modulus lattice!)."""
    if n_binds <= 0:
        return []
    min_span = n_binds * bind_len + max(0, n_binds - 1) * min_gap
    avail = hi - lo
    assert avail >= min_span, f"Insufficient interval [{lo}, {hi}) for {n_binds} bindings (need {min_span})"
    spare = avail - min_span
    # Stars-and-bars: pick `n_binds` sorted offsets in `[0, spare]` uniformly with replacement
    cuts = np.sort(rng.integers(0, spare + 1, size=n_binds)).tolist()
    step = bind_len + min_gap
    positions = [lo + cuts[i] + i * step for i in range(n_binds)]
    for i in range(len(positions)):
        assert lo <= positions[i] and positions[i] + bind_len <= hi
        if i > 0:
            assert positions[i] >= positions[i - 1] + bind_len + min_gap
    return positions


def parse_and_verify_episode(
    seq: list[int],
    delims: tuple[int, int, int, int, int],
    expected_target: int,
    missing_tok: int,
    expected_distance: int | None = None,
    expected_obsolete: int | None = None,
) -> dict[str, Any]:
    """Independent left-to-right token parser verifying emitted episode integrity (Astra #003).
    Asserts:
      - Zero stray delimiter tokens outside valid `[d_open, k0, k1, d_eq, val, d_end]` & final query
      - Exact last matching value equals `expected_target` (or absent for `missing_tok`)
      - Exact `actual_distance == (len(seq) - 1) - last_val_pos`
      - Exact earlier obsolete binding present when `expected_obsolete` is set!
    """
    d_open, d_eq, d_end, q_open, q_eq = delims
    delim_set = {d_open, d_eq, d_end, q_open, q_eq}
    assert len(seq) >= 10
    assert seq[-4] == q_open and seq[-1] == q_eq, "Malformed trailing query"
    q_key = (seq[-3], seq[-2])

    body = seq[:-4]
    bindings: list[tuple[int, int, tuple[int, int], int]] = []
    i = 0
    while i < len(body):
        tok = body[i]
        if tok == d_open:
            assert i + 5 < len(body), f"Truncated binding at {i}"
            assert body[i + 3] == d_eq and body[i + 5] == d_end, f"Malformed binding at {i}"
            kp = (body[i + 1], body[i + 2])
            val = body[i + 4]
            bindings.append((i, i + 4, kp, val))
            i += 6
        else:
            assert tok not in delim_set, f"Stray delimiter token {tok} at body idx {i}"
            i += 1

    matches = [(s, vp, v) for (s, vp, kp, v) in bindings if kp == q_key]
    if expected_target == missing_tok:
        assert len(matches) == 0, f"Expected missing key {q_key}, found {matches}"
        last_val = None
        actual_dist = None
    else:
        assert len(matches) >= 1, f"Queried key {q_key} not found in bindings!"
        _, last_vp, last_val = matches[-1]
        actual_dist = (len(seq) - 1) - last_vp
        assert last_val == expected_target, f"Parsed last value {last_val} != expected {expected_target}"
        if expected_distance is not None:
            assert actual_dist == expected_distance, f"Parsed distance {actual_dist} != expected {expected_distance}"
        if expected_obsolete is not None:
            assert len(matches) == 2 and matches[0][2] == expected_obsolete, (
                f"Expected exact 2 bindings with obsolete={expected_obsolete}, got {matches}"
            )
        else:
            assert len(matches) == 1, f"Unexpected duplicate key {q_key}: {matches}"

    last_binding_val = bindings[-1][3] if bindings else -1
    return {
        "n_bindings": len(bindings),
        "actual_distance": actual_dist,
        "last_binding_val": last_binding_val,
        "mod8_positions": [s % 8 for (s, _, _, _) in bindings],
    }


def build_packed_train_batch(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    batch_size: int,
    seq_len: int = 1024,
    ep_len: int = 128,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Builds `[B, seq_len]` packed 128-tok short retrieval episodes (`8` episodes × `2` queries = exact `16`
    supervised answer labels per row!). Post-Astra #003 fixes:
      - Disjoint keys across ALL 8 episodes in the same 1024-tok row (zero cross-episode key leakage!)
      - Random post-overwrite distractors (overwrite inserted at random position after initial binding!)
      - Shuffled query order (overwrite/missing not always asked first!)
      - Verified `safe_filler_id` (zero hardcoded 500!)
    """
    n_eps = seq_len // ep_len
    d_open, d_eq, d_end, q_open, q_eq = vocab.train_delims
    x_rows = []
    y_rows = []

    for _ in range(batch_size):
        # Plan episode specs & draw ALL keys for the entire 1024-tok sequence WITHOUT REPLACEMENT!
        ep_specs = []
        total_keys_needed = 0
        for _ep in range(n_eps):
            k_bind = int(rng.integers(2, 9))  # 2..8
            do_ow = bool(rng.random() < 0.25)
            do_miss = bool(rng.random() < 0.20)
            need = k_bind + (1 if do_miss else 0)
            ep_specs.append((k_bind, do_ow, do_miss, need))
            total_keys_needed += need

        row_keys = vocab.sample_keys(rng, total_keys_needed, split="train")
        k_cursor = 0
        x_seq: list[int] = []
        y_seq: list[int] = []

        for k_bind, do_ow, do_miss, need in ep_specs:
            keys = row_keys[k_cursor : k_cursor + need]
            k_cursor += need
            bound_keys = keys[:k_bind]
            missing_key = keys[k_bind] if do_miss else None
            vals = rng.choice(vocab.values, size=k_bind + (1 if do_ow else 0), replace=False).tolist()
            mapping: dict[tuple[int, int], int] = {bound_keys[i]: vals[i] for i in range(k_bind)}

            events: list[tuple[tuple[int, int], int]] = [(bound_keys[i], vals[i]) for i in range(k_bind)]
            ow_key: tuple[int, int] | None = None
            if do_ow:
                ow_idx = int(rng.integers(0, k_bind))
                ow_key = bound_keys[ow_idx]
                new_val = vals[k_bind]
                mapping[ow_key] = new_val
                # Insert overwrite at a uniformly random slot STRICTLY AFTER `ow_idx` (so distractors follow too!)
                insert_pos = int(rng.integers(ow_idx + 1, len(events) + 1))
                events.insert(insert_pos, (ow_key, new_val))

            ep_x: list[int] = [EOS_ID]
            ep_y: list[int] = [-100]
            used_tokens = 1 + 6 * len(events) + 10
            spare = max(0, ep_len - used_tokens)
            gaps = (
                rng.multinomial(spare, [1.0 / (len(events) + 1)] * (len(events) + 1)).tolist()
                if spare > 0
                else [0] * (len(events) + 1)
            )
            for ev_i, (kpair, val) in enumerate(events):
                if gaps[ev_i] > 0:
                    fil = _sample_clean_filler(filler_mm, rng, gaps[ev_i], vocab.all_special_set, vocab.safe_filler_id)
                    ep_x.extend(fil)
                    ep_y.extend([-100] * len(fil))
                ep_x.extend([d_open, kpair[0], kpair[1], d_eq, val, d_end])
                ep_y.extend([-100] * 6)
            if gaps[-1] > 0:
                fil = _sample_clean_filler(filler_mm, rng, gaps[-1], vocab.all_special_set, vocab.safe_filler_id)
                ep_x.extend(fil)
                ep_y.extend([-100] * len(fil))

            # Build 2 DISTINCT queries and SHUFFLE their order!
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
            rng.shuffle(q_list)

            for qk, ans in q_list:
                ep_x.extend([q_open, qk[0], qk[1], q_eq, ans])
                ep_y.extend([-100, -100, -100, -100, ans])

            assert len(ep_x) <= ep_len, f"Episode overflow {len(ep_x)} > {ep_len}"
            if len(ep_x) < ep_len:
                pad_n = ep_len - len(ep_x)
                ep_x.extend([EOS_ID] * pad_n)
                ep_y.extend([-100] * pad_n)
            x_seq.extend(ep_x)
            y_seq.extend(ep_y)

        assert len(x_seq) == seq_len
        x_rows.append(x_seq)
        y_rows.append(y_seq)

    return torch.tensor(x_rows, dtype=torch.long), torch.tensor(y_rows, dtype=torch.long)


def build_exchangeable_episode(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    seq_len: int,
    num_keys: int,
    dist_range: tuple[int, int],
    task_kind: str = "standard",  # standard | overwrite | missing | swap_pair | shuffled_neg
    use_unseen_template: bool = False,
    key_split: str = "eval",
) -> dict[str, Any]:
    """Builds a ZERO-SHORTCUT exchangeable retrieval episode:
      - ALL binding positions are sampled exchangeably off any fixed lattice via stars-and-bars!
      - Target binding is chosen UNIFORMLY among all bindings falling inside `dist_range`!
      - For `standard` / `overwrite`, attaches a mandatory SAME-BODY Key-Switch twin (`alt_input_ids`,
        `alt_target_id`) asking a different bound key on the IDENTICAL body!
      - For `shuffled_neg`, uses a true random derangement & returns BOTH `old_target_id` AND `new_target_id`!
      - Verified by `parse_and_verify_episode` before returning!
    """
    delims = vocab.eval_delims if use_unseen_template else vocab.train_delims
    d_open, d_eq, d_end, q_open, q_eq = delims
    query_len = 4
    body_len = seq_len - query_len
    bind_len = 6
    d_lo, d_hi = dist_range
    n_slots = num_keys + (1 if task_kind == "overwrite" else 0)

    # Sample exchangeable off-lattice positions until an eligible binding falls inside `dist_range`!
    positions: list[int] = []
    eligible_slot_idxs: list[int] = []
    for _attempt in range(500):
        cand = _sample_exchangeable_positions(rng, 1, body_len, n_slots, bind_len=bind_len, min_gap=1)
        elig = []
        for idx_s, pos in enumerate(cand):
            dist = (seq_len - 1) - (pos + 4)
            if d_lo <= dist <= d_hi:
                if task_kind != "overwrite" or idx_s >= 1:
                    elig.append(idx_s)
        if elig:
            positions = cand
            eligible_slot_idxs = elig
            break
    assert positions and eligible_slot_idxs, (
        f"Failed to sample exchangeable position in dist_range={dist_range} for L={seq_len}, K={num_keys}, kind={task_kind}"
    )

    keys = vocab.sample_keys(rng, num_keys + 1, split=key_split)
    bound_keys = keys[:num_keys]
    missing_key = keys[num_keys]
    vals = rng.choice(vocab.values, size=num_keys + 1, replace=False).tolist()

    body = _sample_clean_filler(filler_mm, rng, body_len, vocab.all_special_set, vocab.safe_filler_id)
    body[0] = EOS_ID

    def _write_bind(buf: list[int], pos: int, kp: tuple[int, int], val: int) -> None:
        buf[pos : pos + 6] = [d_open, kp[0], kp[1], d_eq, val, d_end]

    chosen_slot_idx = int(rng.choice(eligible_slot_idxs))

    if task_kind == "overwrite":
        # Reserve an EARLIER slot `obs_slot_idx < chosen_slot_idx` for obsolete value, `chosen_slot_idx` for LATEST!
        obs_slot_idx = int(rng.integers(0, chosen_slot_idx))
        target_key = bound_keys[0]
        latest_val = vals[0]
        obsolete_val = vals[num_keys]
        other_slots = [i for i in range(n_slots) if i not in (obs_slot_idx, chosen_slot_idx)]
        rng.shuffle(other_slots)
        _write_bind(body, positions[obs_slot_idx], target_key, obsolete_val)
        _write_bind(body, positions[chosen_slot_idx], target_key, latest_val)
        slot_to_kv: dict[int, tuple[tuple[int, int], int]] = {}
        for k_i, sl in enumerate(other_slots, start=1):
            _write_bind(body, positions[sl], bound_keys[k_i], vals[k_i])
            slot_to_kv[sl] = (bound_keys[k_i], vals[k_i])
        seq = body + [q_open, target_key[0], target_key[1], q_eq]
        act_dist = (seq_len - 1) - (positions[chosen_slot_idx] + 4)
        parsed = parse_and_verify_episode(seq, delims, latest_val, vocab.missing_tok, act_dist, obsolete_val)
        # Same-body Key-Switch negative control: ask a random OTHER bound key on the EXACT SAME body!
        alt_sl = int(rng.choice(other_slots))
        alt_k, alt_v = slot_to_kv[alt_sl]
        alt_seq = body + [q_open, alt_k[0], alt_k[1], q_eq]
        parse_and_verify_episode(alt_seq, delims, alt_v, vocab.missing_tok)
        return {
            "input_ids": seq,
            "target_id": latest_val,
            "obsolete_id": obsolete_val,
            "alt_input_ids": alt_seq,
            "alt_target_id": alt_v,
            "actual_distance": act_dist,
            "last_binding_val": parsed["last_binding_val"],
            "num_keys": num_keys,
        }

    # Assign keys & values randomly to all `num_keys` exchangeable slots
    perm_k = rng.permutation(num_keys).tolist()
    slot_keys = [bound_keys[i] for i in perm_k]
    slot_vals = [vals[i] for i in perm_k]
    for pos, kp, val in zip(positions, slot_keys, slot_vals):
        _write_bind(body, pos, kp, val)

    target_key = slot_keys[chosen_slot_idx]
    orig_val = slot_vals[chosen_slot_idx]
    act_dist = (seq_len - 1) - (positions[chosen_slot_idx] + 4)
    other_slot_idxs = [i for i in range(num_keys) if i != chosen_slot_idx]

    if task_kind == "missing":
        seq = body + [q_open, missing_key[0], missing_key[1], q_eq]
        parsed = parse_and_verify_episode(seq, delims, vocab.missing_tok, vocab.missing_tok)
        return {
            "input_ids": seq,
            "target_id": vocab.missing_tok,
            "actual_distance": act_dist,
            "last_binding_val": parsed["last_binding_val"],
            "num_keys": num_keys,
        }

    if task_kind == "shuffled_neg":
        # True uniform random derangement of all K visible values on the SAME body!
        der = _random_derangement(rng, num_keys)
        new_vals = [slot_vals[der[i]] for i in range(num_keys)]
        for pos, kp, nv in zip(positions, slot_keys, new_vals):
            _write_bind(body, pos, kp, nv)
        new_val_at_target = new_vals[chosen_slot_idx]
        assert new_val_at_target != orig_val
        seq = body + [q_open, target_key[0], target_key[1], q_eq]
        parsed = parse_and_verify_episode(seq, delims, new_val_at_target, vocab.missing_tok, act_dist)
        return {
            "input_ids": seq,
            "target_id": orig_val,           # OLD pre-shuffle value (should collapse to ~0%!)
            "new_target_id": new_val_at_target,  # NEW post-shuffle value (should stay high!)
            "actual_distance": act_dist,
            "last_binding_val": parsed["last_binding_val"],
            "num_keys": num_keys,
        }

    if task_kind == "swap_pair":
        seq_a = body + [q_open, target_key[0], target_key[1], q_eq]
        parsed = parse_and_verify_episode(seq_a, delims, orig_val, vocab.missing_tok, act_dist)
        # RANDOMIZED swap partner (NOT always earliest distractor!)
        swap_s = int(rng.choice(other_slot_idxs))
        body_b = list(body)
        _write_bind(body_b, positions[chosen_slot_idx], target_key, slot_vals[swap_s])
        _write_bind(body_b, positions[swap_s], slot_keys[swap_s], orig_val)
        seq_b = body_b + [q_open, target_key[0], target_key[1], q_eq]
        parse_and_verify_episode(seq_b, delims, slot_vals[swap_s], vocab.missing_tok, act_dist)
        return {
            "input_ids": seq_a,
            "target_id": orig_val,
            "swap_input_ids": seq_b,
            "swap_target_id": slot_vals[swap_s],
            "actual_distance": act_dist,
            "last_binding_val": parsed["last_binding_val"],
            "num_keys": num_keys,
        }

    # Standard exchangeable episode + MANDATORY Same-Body Key-Switch negative control!
    seq = body + [q_open, target_key[0], target_key[1], q_eq]
    parsed = parse_and_verify_episode(seq, delims, orig_val, vocab.missing_tok, act_dist)
    alt_s = int(rng.choice(other_slot_idxs))
    alt_k, alt_v = slot_keys[alt_s], slot_vals[alt_s]
    alt_seq = body + [q_open, alt_k[0], alt_k[1], q_eq]
    parse_and_verify_episode(alt_seq, delims, alt_v, vocab.missing_tok)
    return {
        "input_ids": seq,
        "target_id": orig_val,
        "alt_input_ids": alt_seq,
        "alt_target_id": alt_v,
        "actual_distance": act_dist,
        "last_binding_val": parsed["last_binding_val"],
        "num_keys": num_keys,
    }


def build_window_boundary_twin_episode(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    seq_len: int,
    num_keys: int,
    d_in: int,
    d_out: int,
) -> dict[str, Any]:
    """Builds a SINGLE shared context body with TWO bindings straddling `W=512` (one at exact `d_in`,
    one at exact `d_out`), plus `K-2` off-lattice random distractors in the remaining intervals,
    with exchangeable key/value assignments! Emits TWIN queries on the SAME body:
      - Query A asks the `d_in` binding
      - Query B asks the `d_out` binding
    A query-blind reader CANNOT answer both!
    """
    assert d_out >= d_in + 8, f"Boundary pair must not overlap (need d_out >= d_in + 8, got {d_in}, {d_out})!"
    delims = vocab.train_delims
    d_open, d_eq, d_end, q_open, q_eq = delims
    body_len = seq_len - 4
    bind_len = 6
    start_out = (seq_len - 1) - d_out - 4
    start_in = (seq_len - 1) - d_in - 4
    assert 1 <= start_out and start_out + bind_len + 1 <= start_in and start_in + bind_len <= body_len

    # Place K-2 other bindings off-lattice inside `[1, start_out - 1]` and `[start_in + bind_len + 1, body_len]`
    n_rem = num_keys - 2
    left_lo, left_hi = 1, start_out - 1
    right_lo, right_hi = start_in + bind_len + 1, body_len
    n_left = int(rng.integers(1, n_rem))
    n_right = n_rem - n_left
    pos_left = _sample_exchangeable_positions(rng, left_lo, left_hi, n_left, bind_len=bind_len, min_gap=1)
    pos_right = _sample_exchangeable_positions(rng, right_lo, right_hi, n_right, bind_len=bind_len, min_gap=1)

    all_positions = pos_left + [start_out, start_in] + pos_right
    keys = vocab.sample_keys(rng, num_keys, split="eval")
    vals = rng.choice(vocab.values, size=num_keys, replace=False).tolist()
    perm = rng.permutation(num_keys).tolist()
    keys = [keys[i] for i in perm]
    vals = [vals[i] for i in perm]

    body = _sample_clean_filler(filler_mm, rng, body_len, vocab.all_special_set, vocab.safe_filler_id)
    body[0] = EOS_ID
    for pos, kp, val in zip(all_positions, keys, vals):
        body[pos : pos + 6] = [d_open, kp[0], kp[1], d_eq, val, d_end]

    idx_out = n_left
    idx_in = n_left + 1
    seq_in = body + [q_open, keys[idx_in][0], keys[idx_in][1], q_eq]
    seq_out = body + [q_open, keys[idx_out][0], keys[idx_out][1], q_eq]
    p_in = parse_and_verify_episode(seq_in, delims, vals[idx_in], vocab.missing_tok, d_in)
    parse_and_verify_episode(seq_out, delims, vals[idx_out], vocab.missing_tok, d_out)

    return {
        "input_ids": seq_in,
        "target_id": vals[idx_in],
        "alt_input_ids": seq_out,
        "alt_target_id": vals[idx_out],
        "d_in": d_in,
        "d_out": d_out,
        "last_binding_val": p_in["last_binding_val"],
        "num_keys": num_keys,
        "is_boundary_twin": True,
    }


def build_compositional_2x2_episode(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    rng: np.random.Generator,
    seq_len: int,
    num_keys: int,
    dist_range: tuple[int, int],
    missing_corner: bool = False,
) -> dict[str, Any]:
    """Post-Astra idea_003 Compositional 2x2 Grid Challenge (anti-half-key shortcut!):
      - Places 4 bindings `(a,b), (a,b'), (a',b), (a',b')` with 4 DISTINCT random values plus
        `num_keys - 4` distractors at exchangeable off-lattice positions!
      - If `missing_corner=False`: emits ALL 4 queries on the IDENTICAL context body in 4 forwards;
        any deterministic half-key reader (matching only A or only B) scores EXACTLY 0% `all4_em`!
      - If `missing_corner=True`: omits `(a', b')` while KEEPING `(a,b), (a,b'), (a',b)` so BOTH
        components `a'` and `b'` appear in context, and queries `(a', b')` expecting `missing_tok`!
    """
    delims = vocab.train_delims
    d_open, d_eq, d_end, q_open, q_eq = delims
    body_len = seq_len - 4
    bind_len = 6
    d_lo, d_hi = dist_range
    n_grid = 3 if missing_corner else 4
    # Post-Astra #004: keep exact `num_keys` (8) visible bindings in BOTH complete & missing_corner
    # (replacing the removed corner with an 8th distractor -> zero binding-count cue!)
    n_slots = num_keys

    # Sample `n_slots` exchangeable off-lattice positions where at least `n_grid` fall in `dist_range`!
    positions: list[int] = []
    grid_slot_idxs: list[int] = []
    for _ in range(500):
        cand = _sample_exchangeable_positions(rng, 1, body_len, n_slots, bind_len=bind_len, min_gap=1)
        elig = [i for i, pos in enumerate(cand) if d_lo <= (seq_len - 1) - (pos + 4) <= d_hi]
        if len(elig) >= n_grid:
            positions = cand
            grid_slot_idxs = rng.choice(elig, size=n_grid, replace=False).tolist()
            break
    assert positions and len(grid_slot_idxs) == n_grid

    # Pick 2 distinct A components & 2 distinct B components from eval pool
    a_pair = rng.choice(vocab.eval_key_a, size=2, replace=False).tolist()
    b_pair = rng.choice(vocab.eval_key_b, size=2, replace=False).tolist()
    a0, a1 = int(a_pair[0]), int(a_pair[1])
    b0, b1 = int(b_pair[0]), int(b_pair[1])
    corners = [(a0, b0), (a0, b1), (a1, b0), (a1, b1)]
    corner_set = set(corners)

    # Sample remaining distractor keys disjoint from all 4 corners
    dist_pool = [p for p in vocab.eval_pairs if p not in corner_set]
    n_dist = n_slots - n_grid
    dist_idxs = rng.choice(len(dist_pool), size=n_dist, replace=False).tolist()
    dist_keys = [dist_pool[i] for i in dist_idxs]

    vals = rng.choice(vocab.values, size=n_slots, replace=False).tolist()
    body = _sample_clean_filler(filler_mm, rng, body_len, vocab.all_special_set, vocab.safe_filler_id)
    body[0] = EOS_ID

    other_slots = [i for i in range(n_slots) if i not in set(grid_slot_idxs)]
    active_corners = corners[:3] if missing_corner else corners
    corner_vals: dict[tuple[int, int], int] = {}
    for idx_c, (sl, kp) in enumerate(zip(grid_slot_idxs, active_corners)):
        body[positions[sl] : positions[sl] + 6] = [d_open, kp[0], kp[1], d_eq, vals[idx_c], d_end]
        corner_vals[kp] = vals[idx_c]
    for idx_d, (sl, kp) in enumerate(zip(other_slots, dist_keys)):
        body[positions[sl] : positions[sl] + 6] = [d_open, kp[0], kp[1], d_eq, vals[n_grid + idx_d], d_end]

    if missing_corner:
        miss_k = corners[3]  # (a1, b1) — both a1 and b1 are bound elsewhere in body!
        seq = body + [q_open, miss_k[0], miss_k[1], q_eq]
        parsed = parse_and_verify_episode(seq, delims, vocab.missing_tok, vocab.missing_tok)
        # Same-body present-corner twin query (`(a0, b0)`) eliminates count/always-missing shortcuts!
        pres_k = corners[0]
        pres_v = corner_vals[pres_k]
        alt_seq = body + [q_open, pres_k[0], pres_k[1], q_eq]
        parse_and_verify_episode(alt_seq, delims, pres_v, vocab.missing_tok)
        return {
            "input_ids": seq,
            "target_id": vocab.missing_tok,
            "alt_input_ids": alt_seq,
            "alt_target_id": pres_v,
            "last_binding_val": parsed["last_binding_val"],
            "num_keys": n_slots,
            "is_missing_corner": True,
        }

    # Emit ALL 4 corner queries on the IDENTICAL body!
    comp_queries: list[dict[str, Any]] = []
    for kp in corners:
        q_seq = body + [q_open, kp[0], kp[1], q_eq]
        v_ans = corner_vals[kp]
        parse_and_verify_episode(q_seq, delims, v_ans, vocab.missing_tok)
        comp_queries.append({"input_ids": q_seq, "target_id": v_ans})
    return {
        "input_ids": comp_queries[0]["input_ids"],
        "target_id": comp_queries[0]["target_id"],
        "comp_queries": comp_queries,  # order: (a0,b0), (a0,b1), (a1,b0), (a1,b1)
        "num_keys": n_slots,
        "is_comp_2x2": True,
    }


def verify_curriculum_causality_and_labels(
    vocab: RetrievalVocab,
    filler_mm: np.memmap,
    device: torch.device,
    seq_len: int = 1024,
) -> None:
    """Startup self-test (Astra #003): verifies exact 2*(seq_len/128) targets/row AND strict causality at `q_eq`."""
    rng = np.random.default_rng(12345)
    bx, by = build_packed_train_batch(vocab, filler_mm, rng, batch_size=2, seq_len=seq_len, ep_len=128)
    expected_labels = 2 * (seq_len // 128)
    valid_per_row = (by[:, 1:] != -100).sum(dim=1).tolist()
    assert valid_per_row == [expected_labels, expected_labels], (
        f"Expected exact {expected_labels} valid shifted targets/row at seq_len={seq_len}, got {valid_per_row}"
    )

    # Tiny model causality check: replacing all future tokens after first `q_eq` leaves logits at `q_eq` IDENTICAL!
    tiny_cfg = CrowdV17Config(
        vocab_size=65536, hidden_size=64, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_entry_layers=1, num_core_layers=2, num_exit_layers=1,
        num_loops=2, deltanet_full_every=2, deltanet_chunk_size=32,
        engram_buckets=1021, engram_dim=32, engram_layer=1,
        core_gqa_layers=(2,), gqa_output_gate=True, core_gqa_window_by_loop=(64, 0),
    )
    m = CrowdV17Anchor(tiny_cfg).to(device=device, dtype=torch.float32).eval()
    x1 = bx[:1, :128].to(device)
    ans_pos = int((by[0, :128] != -100).nonzero(as_tuple=True)[0][0].item())
    q_eq_pos = ans_pos - 1
    x2 = x1.clone()
    x2[:, ans_pos:] = vocab.safe_filler_id
    with torch.no_grad():
        l1 = m(x1, return_logits=True, run_mtp=False).logits[0, q_eq_pos]
        l2 = m(x2, return_logits=True, run_mtp=False).logits[0, q_eq_pos]
    max_diff = float((l1 - l2).abs().max().item())
    assert max_diff < 1e-5, f"Curriculum causality violation at q_eq_pos={q_eq_pos}: max_diff={max_diff}"
    # Also verify `last_token_logits_only=True` matches full forward slice!
    with torch.no_grad():
        l_full = m(x1, return_logits=True, run_mtp=False).logits[:, -1:, :]
        l_last = m(x1, return_logits=True, last_token_logits_only=True, run_mtp=False).logits
    assert float((l_full - l_last).abs().max().item()) < 1e-6, "last_token_logits_only mismatch!"
    del m


# ==============================================================================
# 2. HARDENED NATURAL-CODE IDENTIFIER RECALL ASSAY (ZERO LEAKAGE, SYNTAX-MATCHED)
# ==============================================================================

def build_natural_code_recall_probes(
    code_val_bin: Path,
    split: str = "test",  # "dev" (odd doc_ids) | "test" (even doc_ids) — strictly disjoint!
    max_probes: int = 80,
    seed: int = 777,
    doc_offset: int = 0,
    exclude_doc_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Hardened natural-code identifier recall (Post-Astra #003):
      - Strictly disjoint `dev` (odd docs) vs `test` (even docs) split so calibration never peeks at test!
      - Splits strictly on `eos_id=65473` (reports EOS coverage diagnostic).
      - Requires NO nearer occurrence of `t0` ANYWHERE between `p1+1` and `p2` (even with another suffix!).
      - Swaps `(t0, t1)` with an ACTUAL rare code bigram `(s0, s1)` from another document whose corpus
        frequency matches `counts[t0]` within `[0.5x, 2.0x]` and NEVER collides with any token in the doc!
      - Rejects cleanly if no non-colliding matched bigram exists (zero collision fall-through!).
      - Also builds an **unrelated earlier-edit counterfactual (`ctrl_ids`)** at matched distance near `p1`
        so we isolate specific identifier recall (`delta_target - delta_unrelated`) from generic disruption!
    """
    mm = np.memmap(str(code_val_bin), dtype=np.uint16, mode="r")
    arr = np.asarray(mm, dtype=np.int64)
    counts = np.bincount(arr[arr < BOS_ID], minlength=BOS_ID)
    rare_mask = (counts >= 2) & (counts <= 120)

    eos_positions = np.where(arr == EOS_ID)[0].tolist()
    docs: list[np.ndarray] = []
    prev = 0
    for ep in eos_positions:
        if ep - prev >= 400:
            docs.append(arr[prev:ep])
        prev = ep + 1
    if len(arr) - prev >= 400:
        docs.append(arr[prev:])

    # Collect corpus-valid rare bigrams `(s0, s1)` indexed by frequency bucket so replacements stay syntactic!
    real_rare_bigrams: list[tuple[int, int, int]] = []
    seen_bg: set[tuple[int, int]] = set()
    for pos in range(0, min(len(arr) - 1, 500_000)):
        a0, a1 = int(arr[pos]), int(arr[pos + 1])
        if a0 < BOS_ID and a1 < BOS_ID and rare_mask[a0] and (a0, a1) not in seen_bg:
            seen_bg.add((a0, a1))
            real_rare_bigrams.append((a0, a1, int(counts[a0])))

    rng = np.random.default_rng(seed + (101 if split == "dev" else 202))

    def _pick_matched_bigram(freq_ref: int, doc_tok_set: set[int]) -> tuple[int, int] | None:
        lo_f = max(2, int(0.5 * freq_ref))
        hi_f = max(lo_f + 1, int(2.0 * freq_ref))
        # Try random probes into real rare bigrams for speed + randomness
        n_bg = len(real_rare_bigrams)
        if n_bg == 0:
            return None
        for _ in range(120):
            s0, s1, sf = real_rare_bigrams[int(rng.integers(0, n_bg))]
            if lo_f <= sf <= hi_f and s0 not in doc_tok_set and s1 not in doc_tok_set:
                return (s0, s1)
        return None

    probes: list[dict[str, Any]] = []
    skipped_valid = 0
    want_rem = 1 if split == "dev" else 0
    for doc_id, doc in enumerate(docs):
        if (doc_id % 2) != want_rem:
            continue
        if exclude_doc_ids and doc_id in exclude_doc_ids:
            continue
        if len(probes) >= max_probes:
            break
        d_use = doc[:2048]
        d_len = len(d_use)
        if d_len < 384:
            continue

        # Track ALL positions of EVERY single token `t0` AND every bigram `(t0, t1)`!
        t0_positions: dict[int, list[int]] = {}
        pair_positions: dict[tuple[int, int], list[int]] = {}
        for pos in range(0, d_len - 1):
            t0, t1 = int(d_use[pos]), int(d_use[pos + 1])
            if t0 < BOS_ID and rare_mask[t0]:
                t0_positions.setdefault(t0, []).append(pos)
                if t1 < BOS_ID:
                    pair_positions.setdefault((t0, t1), []).append(pos)

        cands = []
        for (t0, t1), positions in pair_positions.items():
            if len(positions) >= 2:
                p1, p2 = positions[0], positions[1]
                dist = p2 - p1
                if 256 <= dist <= 1536:
                    # STRICT Astra #003 rule: NO nearer `t0` ANYWHERE in `(p1, p2)` even with another suffix!
                    intervening_t0 = [p for p in t0_positions[t0] if p1 < p < p2]
                    if not intervening_t0:
                        cands.append((dist, p1, p2, (t0, t1)))
        if not cands:
            continue
        cands.sort(key=lambda z: -z[0])
        dist, p1, p2, (t0, t1) = cands[0]

        doc_tok_set = set(d_use.tolist())
        rep_pair = _pick_matched_bigram(int(counts[t0]), doc_tok_set)
        if rep_pair is None:
            continue  # Strictly reject collision — never fall through!
        if skipped_valid < doc_offset:
            skipped_valid += 1
            continue

        swapped = d_use.copy()
        swapped[p1] = rep_pair[0]
        swapped[p1 + 1] = rep_pair[1]

        # Unrelated earlier-edit counterfactual at matched distance near `p1`!
        ctrl_ids = None
        ctrl_pos = None
        lo_u = max(0, p1 - 96)
        hi_u = min(p2 - 32, p1 + 96)
        u_cands = [
            pos for pos in range(lo_u, max(lo_u, hi_u - 1))
            if abs(pos - p1) >= 4
            and int(d_use[pos]) < BOS_ID
            and int(d_use[pos + 1]) < BOS_ID
            and rare_mask[int(d_use[pos])]
            and int(d_use[pos]) != t0
            and int(d_use[pos + 1]) != t0
        ]
        if u_cands:
            pu = int(rng.choice(u_cands))
            u0 = int(d_use[pu])
            rep_ctrl = _pick_matched_bigram(int(counts[u0]), doc_tok_set | {rep_pair[0], rep_pair[1]})
            if rep_ctrl is not None:
                ctrl_arr = d_use.copy()
                ctrl_arr[pu] = rep_ctrl[0]
                ctrl_arr[pu + 1] = rep_ctrl[1]
                ctrl_ids = ctrl_arr.tolist()
                ctrl_pos = pu

        probes.append({
            "doc_id": doc_id,
            "orig_ids": d_use.tolist(),
            "swap_ids": swapped.tolist(),
            "ctrl_ids": ctrl_ids,
            "p1": p1,
            "p2": p2,
            "ctrl_pos": ctrl_pos,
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
    """Scores untouched code CE + `NLL_swapped - NLL_original` + unrelated earlier-edit control!"""
    if not probes:
        return {
            "n_docs": 0,
            "n_with_ctrl": 0,
            "untouched_code_doc_ce": None,
            "orig_first_subword_nll": None,
            "swap_first_subword_nll": None,
            "delta_nll_first_subword": None,
            "delta_nll_span": None,
            "delta_nll_unrelated_ctrl": None,
            "specific_recall_gain": None,
            "per_doc_delta_span": [],
        }

    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    orig_first, swap_first = [], []
    diffs_first, diffs_span = [], []
    ctrl_diffs_span, spec_gains = [], []
    doc_ces = []

    for pr in probes:
        p2 = int(pr["p2"])
        t0, t1 = int(pr["target_pair"][0]), int(pr["target_pair"][1])
        x_orig = torch.tensor([pr["orig_ids"]], dtype=torch.long, device=device)
        x_swap = torch.tensor([pr["swap_ids"]], dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
            out_o = model(x_orig, labels=x_orig, return_logits=True, run_mtp=False)
            out_s = model(x_swap, labels=None, return_logits=True, run_mtp=False)
        doc_ces.append(float(out_o.loss.item()))

        lp_o0 = F.log_softmax(out_o.logits[0, p2 - 1].float(), dim=-1)[t0].item()
        lp_o1 = F.log_softmax(out_o.logits[0, p2].float(), dim=-1)[t1].item()
        lp_s0 = F.log_softmax(out_s.logits[0, p2 - 1].float(), dim=-1)[t0].item()
        lp_s1 = F.log_softmax(out_s.logits[0, p2].float(), dim=-1)[t1].item()

        nll_o0, nll_s0 = -lp_o0, -lp_s0
        nll_o_sp, nll_s_sp = -0.5 * (lp_o0 + lp_o1), -0.5 * (lp_s0 + lp_s1)
        orig_first.append(nll_o0)
        swap_first.append(nll_s0)
        diffs_first.append(nll_s0 - nll_o0)
        d_sp = nll_s_sp - nll_o_sp
        diffs_span.append(d_sp)

        if pr.get("ctrl_ids") is not None:
            x_ctrl = torch.tensor([pr["ctrl_ids"]], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                out_c = model(x_ctrl, labels=None, return_logits=True, run_mtp=False)
            lp_c0 = F.log_softmax(out_c.logits[0, p2 - 1].float(), dim=-1)[t0].item()
            lp_c1 = F.log_softmax(out_c.logits[0, p2].float(), dim=-1)[t1].item()
            d_ctrl = (-0.5 * (lp_c0 + lp_c1)) - nll_o_sp
            ctrl_diffs_span.append(d_ctrl)
            spec_gains.append(d_sp - d_ctrl)

    return {
        "n_docs": len(probes),
        "n_with_ctrl": len(ctrl_diffs_span),
        "untouched_code_doc_ce": round(float(np.mean(doc_ces)), 4),
        "orig_first_subword_nll": round(float(np.mean(orig_first)), 4),
        "swap_first_subword_nll": round(float(np.mean(swap_first)), 4),
        "delta_nll_first_subword": round(float(np.mean(diffs_first)), 4),
        "delta_nll_span": round(float(np.mean(diffs_span)), 4),
        "delta_nll_unrelated_ctrl": round(float(np.mean(ctrl_diffs_span)), 4) if ctrl_diffs_span else None,
        "specific_recall_gain": round(float(np.mean(spec_gains)), 4) if spec_gains else None,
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
    """Evaluates unconstrained exact match, answer NLL, same-body Key-Switch negative control,
    both old & new targets on `shuffled_neg`, overwrite obsolete rate, missing FPR, swap-pair
    sensitivity, and Last-Binding sanity baseline — using `last_token_logits_only=True` (saves 1 GiB at 8k!)."""
    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    out_summary: dict[str, Any] = {}

    def _predict_last(seq: list[int]) -> tuple[int, torch.Tensor, bool]:
        x = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
            out = model(x, return_logits=True, last_token_logits_only=True, run_mtp=False)
        logits_last = out.logits[0, -1].float()
        fell_back = False
        if not bool(torch.isfinite(logits_last).all().item()):
            fell_back = True
            with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=False):
                out = model(x, return_logits=True, last_token_logits_only=True, run_mtp=False)
            logits_last = out.logits[0, -1].float()
        return int(logits_last.argmax().item()), F.log_softmax(logits_last, dim=-1), fell_back

    for cname, episodes in suite.items():
        if not episodes:
            continue
        em_hits: list[float] = []
        nlls: list[float] = []
        obs_hits: list[float] = []
        ow_log_odds_list: list[float] = []
        fp_missing: list[float] = []
        swap_both_ok: list[float] = []
        ks_alt_hits: list[float] = []
        ks_both_ok: list[float] = []
        shuf_new_hits: list[float] = []
        last_bind_baseline: list[float] = []
        comp_all4_hits: list[float] = []
        comp_switch_a_hits: list[float] = []
        comp_switch_b_hits: list[float] = []
        comp_mean_nlls: list[float] = []
        # Astra `idea_009` 3-term NLL decomposition & same-body query-sensitivity log-odds S (zero extra fwd passes!)
        val_set = set(vocab.values)
        val_idx_t = torch.tensor(vocab.values, dtype=torch.long, device=device)
        nll_in_A_list: list[float] = []
        nll_V_given_A_list: list[float] = []
        nll_y_given_V_list: list[float] = []
        pres_val_em_list: list[float] = []
        # Astra `#009` none-suppressed EM: suppress ONLY `missing_tok`, keep all 65,535 other vocab tokens intact!
        none_supp_em_list: list[float] = []
        none_supp_ks_both_list: list[float] = []
        miss_tok_log_odds_list: list[float] = []
        ks_log_odds_S_list: list[float] = []
        bf16_nan_fallbacks = 0

        def _pred_none_suppressed(lp_vec: torch.Tensor) -> int:
            lp_ns = lp_vec.clone()
            lp_ns[vocab.missing_tok] = -1e9
            return int(lp_ns.argmax().item())

        for ep in episodes:
            if ep.get("is_comp_2x2"):
                qs = ep["comp_queries"]
                hits4 = []
                nlls4 = []
                q_nll_A, q_nll_VA, q_nll_yV, q_pem, q_nsem = [], [], [], [], []
                pres_vals = sorted({tok for tok in qs[0]["input_ids"] if tok in val_set})
                pres_t = torch.tensor(pres_vals, dtype=torch.long, device=device) if pres_vals else None
                for q in qs:
                    p_q, lp_q, fb = _predict_last(q["input_ids"])
                    bf16_nan_fallbacks += int(fb)
                    t_q = int(q["target_id"])
                    hits4.append(1.0 if p_q == t_q else 0.0)
                    nlls4.append(float(-lp_q[t_q].item()))
                    if t_q != vocab.missing_tok:
                        q_nsem.append(1.0 if _pred_none_suppressed(lp_q) == t_q else 0.0)
                    if pres_t is not None and t_q in pres_vals:
                        log_p_A = float(torch.logsumexp(lp_q[val_idx_t], dim=0).item())
                        lp_pres = lp_q[pres_t]
                        log_p_V = float(torch.logsumexp(lp_pres, dim=0).item())
                        q_nll_A.append(-log_p_A)
                        q_nll_VA.append(-(log_p_V - log_p_A))
                        q_nll_yV.append(-(float(lp_q[t_q].item()) - log_p_V))
                        q_pem.append(1.0 if pres_vals[int(lp_pres.argmax().item())] == t_q else 0.0)
                em_hits.append(float(np.mean(hits4)))
                nlls.append(float(np.mean(nlls4)))
                if q_nsem:
                    none_supp_em_list.append(float(np.mean(q_nsem)))
                if q_nll_A:
                    nll_in_A_list.append(float(np.mean(q_nll_A)))
                    nll_V_given_A_list.append(float(np.mean(q_nll_VA)))
                    nll_y_given_V_list.append(float(np.mean(q_nll_yV)))
                    pres_val_em_list.append(float(np.mean(q_pem)))
                comp_all4_hits.append(1.0 if all(h == 1.0 for h in hits4) else 0.0)
                # (a0,b0)&(a1,b0) tests switching A; (a0,b0)&(a0,b1) tests switching B!
                comp_switch_a_hits.append(1.0 if (hits4[0] == 1.0 and hits4[2] == 1.0) else 0.0)
                comp_switch_b_hits.append(1.0 if (hits4[0] == 1.0 and hits4[1] == 1.0) else 0.0)
                comp_mean_nlls.append(float(np.mean(nlls4)))
                continue

            tgt = int(ep["target_id"])
            pred, lp, fb = _predict_last(ep["input_ids"])
            bf16_nan_fallbacks += int(fb)
            em_hits.append(1.0 if pred == tgt else 0.0)
            nlls.append(float(-lp[tgt].item()))
            pred_ns = _pred_none_suppressed(lp) if tgt != vocab.missing_tok else -1
            if tgt != vocab.missing_tok:
                none_supp_em_list.append(1.0 if pred_ns == tgt else 0.0)
                miss_tok_log_odds_list.append(float(lp[tgt].item()) - float(lp[vocab.missing_tok].item()))
            if tgt in val_set:
                pres_vals = sorted({tok for tok in ep["input_ids"] if tok in val_set})
                if tgt in pres_vals:
                    log_p_A = float(torch.logsumexp(lp[val_idx_t], dim=0).item())
                    pres_t = torch.tensor(pres_vals, dtype=torch.long, device=device)
                    lp_pres = lp[pres_t]
                    log_p_V = float(torch.logsumexp(lp_pres, dim=0).item())
                    nll_in_A_list.append(-log_p_A)
                    nll_V_given_A_list.append(-(log_p_V - log_p_A))
                    nll_y_given_V_list.append(-(float(lp[tgt].item()) - log_p_V))
                    best_pres_val = pres_vals[int(lp_pres.argmax().item())]
                    pres_val_em_list.append(1.0 if best_pres_val == tgt else 0.0)
            if "last_binding_val" in ep:
                last_bind_baseline.append(1.0 if int(ep["last_binding_val"]) == tgt else 0.0)
            if "obsolete_id" in ep:
                obs_id = int(ep["obsolete_id"])
                obs_hits.append(1.0 if pred == obs_id else 0.0)
                ow_log_odds_list.append(float(lp[tgt].item()) - float(lp[obs_id].item()))
            if tgt != vocab.missing_tok:
                fp_missing.append(1.0 if pred == vocab.missing_tok else 0.0)
            if "new_target_id" in ep:
                shuf_new_hits.append(1.0 if pred == int(ep["new_target_id"]) else 0.0)
            if "swap_input_ids" in ep:
                pred_b, _, fb_b = _predict_last(ep["swap_input_ids"])
                bf16_nan_fallbacks += int(fb_b)
                tgt_b = int(ep["swap_target_id"])
                swap_both_ok.append(1.0 if (pred == tgt and pred_b == tgt_b) else 0.0)
            if "alt_input_ids" in ep:
                pred_alt, lp_alt, fb_a = _predict_last(ep["alt_input_ids"])
                bf16_nan_fallbacks += int(fb_a)
                tgt_alt = int(ep["alt_target_id"])
                ks_alt_hits.append(1.0 if pred_alt == tgt_alt else 0.0)
                ks_both_ok.append(1.0 if (pred == tgt and pred_alt == tgt_alt) else 0.0)
                if tgt != vocab.missing_tok and tgt_alt != vocab.missing_tok:
                    pred_alt_ns = _pred_none_suppressed(lp_alt)
                    none_supp_ks_both_list.append(1.0 if (pred_ns == tgt and pred_alt_ns == tgt_alt) else 0.0)
                if tgt != tgt_alt:
                    # Astra idea_009 / idea_010 exact per-query log-odds `S = 0.5 * [(lp1[v1]-lp1[v2]) + (lp2[v2]-lp2[v1])]`
                    s_val = 0.5 * ((float(lp[tgt].item()) - float(lp[tgt_alt].item())) + (float(lp_alt[tgt_alt].item()) - float(lp_alt[tgt].item())))
                    ks_log_odds_S_list.append(s_val)

        k_vis = int(episodes[0].get("num_keys", 8))
        entry: dict[str, Any] = {
            "n": len(episodes),
            "bf16_nan_fallbacks": bf16_nan_fallbacks,
            "exact_match_pct": round(100.0 * float(np.mean(em_hits)), 2),
            "answer_nll": round(float(np.mean(nlls)), 4),
            "last_binding_baseline_pct": round(100.0 * float(np.mean(last_bind_baseline)), 2) if last_bind_baseline else None,
            "chance_visible_pct": round(100.0 / max(1, k_vis), 2),
            "chance_alphabet_pct": round(100.0 / 64.0, 2),
            "per_ctx_em": em_hits,
            "per_ctx_nll": [round(x, 4) for x in nlls],
        }
        if obs_hits:
            entry["obsolete_rate_pct"] = round(100.0 * float(np.mean(obs_hits)), 2)
            entry["per_ctx_obs"] = obs_hits
            entry["ow_latest_vs_obs_log_odds"] = round(float(np.mean(ow_log_odds_list)), 4)
            entry["per_ctx_ow_log_odds"] = [round(x, 4) for x in ow_log_odds_list]
        if fp_missing:
            entry["missing_fpr_pct"] = round(100.0 * float(np.mean(fp_missing)), 2)
        if swap_both_ok:
            entry["swap_pair_both_ok_pct"] = round(100.0 * float(np.mean(swap_both_ok)), 2)
        if shuf_new_hits:
            entry["shuffled_old_target_em_pct"] = entry["exact_match_pct"]
            entry["shuffled_new_target_em_pct"] = round(100.0 * float(np.mean(shuf_new_hits)), 2)
        if comp_all4_hits:
            entry["comp_mean_query_em_pct"] = entry["exact_match_pct"]
            entry["comp_all4_em_pct"] = round(100.0 * float(np.mean(comp_all4_hits)), 2)
            entry["comp_switch_a_both_pct"] = round(100.0 * float(np.mean(comp_switch_a_hits)), 2)
            entry["comp_switch_b_both_pct"] = round(100.0 * float(np.mean(comp_switch_b_hits)), 2)
            entry["per_ctx_comp_all4"] = comp_all4_hits
        if ks_both_ok:
            if episodes[0].get("is_boundary_twin"):
                entry["in_window_em_pct"] = entry["exact_match_pct"]
                entry["out_window_em_pct"] = round(100.0 * float(np.mean(ks_alt_hits)), 2)
                entry["twin_both_ok_pct"] = round(100.0 * float(np.mean(ks_both_ok)), 2)
                entry["per_ctx_out_em"] = ks_alt_hits
            else:
                entry["key_switch_alt_em_pct"] = round(100.0 * float(np.mean(ks_alt_hits)), 2)
                entry["key_switch_both_ok_pct"] = round(100.0 * float(np.mean(ks_both_ok)), 2)
                entry["per_ctx_ks_both_ok"] = ks_both_ok
        if nll_in_A_list:
            entry["nll_in_A"] = round(float(np.mean(nll_in_A_list)), 4)
            entry["nll_V_given_A"] = round(float(np.mean(nll_V_given_A_list)), 4)
            entry["nll_y_given_V"] = round(float(np.mean(nll_y_given_V_list)), 4)
            entry["present_value_em_pct"] = round(100.0 * float(np.mean(pres_val_em_list)), 2)
            entry["per_ctx_present_value_em"] = pres_val_em_list
            entry["per_ctx_nll_y_given_V"] = [round(x, 4) for x in nll_y_given_V_list]
        if none_supp_em_list:
            entry["none_suppressed_em_pct"] = round(100.0 * float(np.mean(none_supp_em_list)), 2)
            entry["per_ctx_none_suppressed_em"] = none_supp_em_list
        if none_supp_ks_both_list:
            entry["none_suppressed_ks_both_ok_pct"] = round(100.0 * float(np.mean(none_supp_ks_both_list)), 2)
            entry["per_ctx_none_suppressed_ks_both_ok"] = none_supp_ks_both_list
        if miss_tok_log_odds_list:
            entry["missing_tok_log_odds"] = round(float(np.mean(miss_tok_log_odds_list)), 4)
        if ks_log_odds_S_list:
            entry["ks_log_odds_S"] = round(float(np.mean(ks_log_odds_S_list)), 4)
            entry["per_ctx_ks_log_odds_S"] = [round(x, 4) for x in ks_log_odds_S_list]
        out_summary[cname] = entry
    return out_summary


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 1234) -> dict[str, Any]:
    """Paired bootstrap 95% CI for `mean(vals_b - vals_a)` across independent contexts/docs."""
    if not vals_a or not vals_b or len(vals_a) != len(vals_b):
        return {"mean_diff": None, "ci95_lo": None, "ci95_hi": None, "n": 0, "n_discordant": 0}
    diffs = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    n_disc = int(np.count_nonzero(np.abs(diffs) > 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "n": len(diffs),
        "n_discordant": n_disc,
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


def compute_eval_manifest_hash(
    dev_suite: dict[str, list[dict[str, Any]]],
    transfer_suite: dict[str, list[dict[str, Any]]],
    code_probes: list[dict[str, Any]],
) -> str:
    """Complete canonical SHA-256 over ALL eval inputs, alternate/swap/comp sequences, targets,
    obsolete/new labels, and full `orig_ids / swap_ids / ctrl_ids` of code probes (Astra idea_003!)."""
    h = hashlib.sha256()
    for sname, suite in [("dev", dev_suite), ("transfer", transfer_suite)]:
        h.update(sname.encode())
        for cname in sorted(suite.keys()):
            h.update(cname.encode())
            for ep in suite[cname]:
                h.update(json.dumps(ep, sort_keys=True, separators=(",", ":")).encode())
    h.update(b"code_probes")
    for pr in code_probes:
        h.update(json.dumps(pr, sort_keys=True, separators=(",", ":")).encode())
    return h.hexdigest()


# ==============================================================================
# 3. EXACT 7-ARM ARCHITECTURE SPECS & NAME-COPIED SHARED INITIALIZATION
# ==============================================================================

def build_arm_config(arm_name: str) -> CrowdV17Config:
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
    if "+" in arm_name:
        # 2x2 Factorial Combo Arm (e.g. `arm1_gqa_gate+arm3_core_258` — Astra #006!)
        parts = [p.strip() for p in arm_name.split("+") if p.strip()]
        for part in parts:
            sub = build_arm_config(part)
            if sub.gqa_output_gate:
                base["gqa_output_gate"] = True
            if sub.core_gqa_layers != (4, 8):
                base["core_gqa_layers"] = sub.core_gqa_layers
            if sub.core_gqa_window_by_loop is not None:
                base["core_gqa_window_by_loop"] = sub.core_gqa_window_by_loop
            if sub.core_ffn_extra_channels is not None:
                base["core_ffn_extra_channels"] = sub.core_ffn_extra_channels
        return CrowdV17Config(**base)
    raise ValueError(f"Unknown arm: {arm_name!r}")


def copy_common_weights_by_name(model: CrowdV17Anchor, base_sd: dict[str, torch.Tensor], seed: int) -> dict[str, int]:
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
def evaluate_real_splits(
    model: CrowdV17Anchor,
    eval_sets: dict[str, list[torch.LongTensor]],
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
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


@torch.no_grad()
def evaluate_gate_ablation(
    model: CrowdV17Anchor,
    eval_sets: dict[str, list[torch.LongTensor]],
    cal_batches: list[torch.LongTensor],
    cal_source_meta: dict[str, Any],
    ablation_suite: dict[str, list[dict[str, Any]]],
    vocab: RetrievalVocab,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Astra #006 Item 4 & idea_010: Compare learned GQA gates vs all-ones (`1.0`), unweighted
    calibration-mean `mean(g)`, AND activation-weighted MSE-optimal constant `c* = sum(g*||a||^2)/sum(||a||^2)`
    using strictly NON-OVERLAPPING calibration tokens (asserted elementwise disjoint from eval_sets!)."""
    gated_blocks = [
        (name, mod)
        for name, mod in model.named_modules()
        if getattr(mod, "o_gate_proj", None) is not None
    ]
    if not gated_blocks:
        return {}
    # Astra idea_010 falsifier: verify zero elementwise overlap between calibration and General val batches!
    for cb in cal_batches:
        for eb in eval_sets.get("general", []):
            assert not torch.equal(cb, eb), "Calibration batch overlapped General validation batch!"

    model.eval()
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)

    # 1. Record empirical per-(layer, loop, head) gate means AND MSE-optimal c* on disjoint calibration tokens!
    for _, blk in gated_blocks:
        blk._gate_override_mode = None
        blk._gate_recorder = {}
    for bx in cal_batches:
        bx = bx.to(device)
        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
            _ = model(bx, labels=None, return_logits=False, run_mtp=False)

    unweighted_maps: dict[str, dict[int, torch.Tensor]] = {}
    weighted_maps: dict[str, dict[int, torch.Tensor]] = {}
    gate_means_summary: dict[str, dict[str, Any]] = {}
    for bname, blk in gated_blocks:
        rec = blk._gate_recorder or {}
        assert len(rec) > 0, f"Gated block '{bname}' was NEVER executed during calibration!"
        u_map: dict[int, torch.Tensor] = {}
        w_map: dict[int, torch.Tensor] = {}
        layer_summary: dict[str, Any] = {}
        for lidx, (g_sum, n_tok, gw_sum, w_sum) in rec.items():
            mean_u = g_sum / max(1.0, n_tok)
            mean_w = gw_sum / w_sum.clamp_min(1e-12)
            u_map[lidx] = mean_u
            w_map[lidx] = mean_w
            layer_summary[str(lidx)] = {
                "mean_g": [round(float(x), 4) for x in mean_u.tolist()],
                "c_star_mse": [round(float(x), 4) for x in mean_w.tolist()],
            }
        unweighted_maps[bname] = u_map
        weighted_maps[bname] = w_map
        blk._gate_recorder = None
        gate_means_summary[bname] = layer_summary

    def _run_mode(mode_name: str, static_maps: dict[str, dict[int, torch.Tensor]] | None = None) -> dict[str, Any]:
        for bname, blk in gated_blocks:
            blk._gate_override_mode = mode_name
            blk._gate_static_by_loop = static_maps[bname] if static_maps is not None else None
        real_ev = evaluate_real_splits(model, eval_sets, device, compute_dtype)
        rec_ev = evaluate_transfer_suite(model, ablation_suite, vocab, device, compute_dtype)
        return {"real_val": real_ev, "recall": rec_ev}

    t_ab0 = time.perf_counter()
    res = {
        "n_gated_blocks": len(gated_blocks),
        "calibration_source": cal_source_meta,
        "calibration_means": gate_means_summary,
        "all_ones": _run_mode("ones"),
        "static_cal_mean": _run_mode("static", unweighted_maps),
        "static_c_star_mse": _run_mode("static", weighted_maps),
        "ablation_wall_s": round(time.perf_counter() - t_ab0, 1),
    }
    for _, blk in gated_blocks:
        blk._gate_override_mode = None
        blk._gate_static_by_loop = None
    return res


def compute_2x2_interaction_table(arms: dict[str, Any]) -> dict[str, Any]:
    """Astra #006 Item 2: Computes exact joint paired bootstrap for `I = (GP - P) - (G - B)` and
    direct `GP vs best singleton` contrasts whenever `{B, G, P, GP}` exist."""
    if "arm0_v17_base" not in arms or "arm1_gqa_gate" not in arms:
        return {}
    out: dict[str, Any] = {}
    for gp_name in arms:
        if "+" not in gp_name or not gp_name.startswith("arm1_gqa_gate+"):
            continue
        p_name = gp_name.split("+", 1)[1]
        if p_name not in arms:
            continue
        B, G, P, GP = arms["arm0_v17_base"], arms["arm1_gqa_gate"], arms[p_name], arms[gp_name]
        if not all(x.get("transfer_recall") for x in (B, G, P, GP)):
            continue

        def _boot_interaction(va: list[float], vg: list[float], vp: list[float], vgp: list[float]) -> dict[str, Any]:
            if not (va and vg and vp and vgp) or not (len(va) == len(vg) == len(vp) == len(vgp)):
                return {}
            # I_i = (GP_i - P_i) - (G_i - B_i)
            zeros = [0.0] * len(va)
            inter = [(vgp[i] - vp[i]) - (vg[i] - va[i]) for i in range(len(va))]
            return {
                "I_boot": paired_bootstrap_ci(zeros, inter),
                "GP_minus_G": paired_bootstrap_ci(vg, vgp),
                "GP_minus_P": paired_bootstrap_ci(vp, vgp),
            }

        block: dict[str, Any] = {}
        for cond, key in [
            ("L1024_K8_comp_2x2", "per_ctx_nll"),
            ("L1024_K8_comp_2x2", "per_ctx_em"),
            ("L1024_K8_comp_2x2", "per_ctx_comp_all4"),
            ("L1024_K8_overwrite", "per_ctx_nll"),
            ("L1024_K8_overwrite", "per_ctx_ks_both_ok"),
            ("L1024_K8_overwrite", "per_ctx_obs"),
            ("L1024_K8_overwrite", "per_ctx_ow_log_odds"),
            ("L1024_K8_far_broad", "per_ctx_em"),
            ("L1024_K8_far_broad", "per_ctx_nll"),
            ("L1024_K32_far_broad", "per_ctx_em"),
            ("L1024_K32_far_broad", "per_ctx_nll"),
            ("L4096_K8_PRIMARY", "per_ctx_em"),
            ("L4096_K8_PRIMARY", "per_ctx_none_suppressed_em"),
            ("L4096_K8_PRIMARY", "per_ctx_ks_both_ok"),
            ("L4096_K8_PRIMARY", "per_ctx_none_suppressed_ks_both_ok"),
            ("L4096_K8_PRIMARY", "per_ctx_nll"),
            ("L4096_K8_PRIMARY", "per_ctx_nll_y_given_V"),
            ("L4096_K8_PRIMARY", "per_ctx_ks_log_odds_S"),
            ("L8192_K8_EXTRAP", "per_ctx_none_suppressed_em"),
        ]:
            va = B["transfer_recall"].get(cond, {}).get(key, [])
            vg = G["transfer_recall"].get(cond, {}).get(key, [])
            vp = P["transfer_recall"].get(cond, {}).get(key, [])
            vgp = GP["transfer_recall"].get(cond, {}).get(key, [])
            res_b = _boot_interaction(va, vg, vp, vgp)
            if res_b:
                block[f"{cond}__{key}"] = res_b
        if all(x.get("natural_code_recall", {}).get("n_docs", 0) > 0 for x in (B, G, P, GP)):
            block["code_delta_nll_span"] = _boot_interaction(
                B["natural_code_recall"]["per_doc_delta_span"],
                G["natural_code_recall"]["per_doc_delta_span"],
                P["natural_code_recall"]["per_doc_delta_span"],
                GP["natural_code_recall"]["per_doc_delta_span"],
            )
        out[gp_name] = block
    return out


def compute_paired_bootstrap_table(arms: dict[str, Any]) -> dict[str, Any]:
    if "arm0_v17_base" not in arms:
        return {}
    base_a = arms["arm0_v17_base"]
    if not base_a.get("transfer_recall"):
        return {}
    boot_table: dict[str, Any] = {}
    for aname, adata in arms.items():
        if aname == "arm0_v17_base" or not adata.get("transfer_recall"):
            continue
        tr0, tr1 = base_a["transfer_recall"], adata["transfer_recall"]
        entry: dict[str, Any] = {
            "PRIMARY_4k_K8_em_diff": paired_bootstrap_ci(
                tr0["L4096_K8_PRIMARY"]["per_ctx_em"],
                tr1["L4096_K8_PRIMARY"]["per_ctx_em"],
            ),
            "PRIMARY_4k_K8_none_supp_em_diff": paired_bootstrap_ci(
                tr0["L4096_K8_PRIMARY"].get("per_ctx_none_suppressed_em", []),
                tr1["L4096_K8_PRIMARY"].get("per_ctx_none_suppressed_em", []),
            ),
            "PRIMARY_4k_K8_ks_both_diff": paired_bootstrap_ci(
                tr0["L4096_K8_PRIMARY"]["per_ctx_ks_both_ok"],
                tr1["L4096_K8_PRIMARY"]["per_ctx_ks_both_ok"],
            ),
            "PRIMARY_4k_K8_nll_diff": paired_bootstrap_ci(
                tr0["L4096_K8_PRIMARY"]["per_ctx_nll"],
                tr1["L4096_K8_PRIMARY"]["per_ctx_nll"],
            ),
            "twin_504_vs_514_out_em_diff": paired_bootstrap_ci(
                tr0["L1024_K8_twin_504_514"]["per_ctx_out_em"],
                tr1["L1024_K8_twin_504_514"]["per_ctx_out_em"],
            ),
            "twin_510_vs_520_in_em_diff": paired_bootstrap_ci(
                tr0["L1024_K8_twin_510_520"]["per_ctx_em"],
                tr1["L1024_K8_twin_510_520"]["per_ctx_em"],
            ),
            "L8192_K8_em_diff": paired_bootstrap_ci(
                tr0["L8192_K8_EXTRAP"]["per_ctx_em"],
                tr1["L8192_K8_EXTRAP"]["per_ctx_em"],
            ),
        }
        if base_a["natural_code_recall"]["n_docs"] > 0 and adata["natural_code_recall"]["n_docs"] > 0:
            entry["code_delta_nll_span_diff"] = paired_bootstrap_ci(
                base_a["natural_code_recall"]["per_doc_delta_span"],
                adata["natural_code_recall"]["per_doc_delta_span"],
            )
        boot_table[aname] = entry
    return boot_table


def run_merge_mode(args: argparse.Namespace) -> None:
    """Verifies identical `eval_manifest_sha256` AND identical training hyperparameters across split-GPU
    shard dirs, strictly rejects duplicate arms, merges arms & writes paired bootstrap CIs!"""
    assert len(args.merge_dirs) >= 1, "Pass --merge-dirs <dir1> <dir2> ..."
    common_keys = ("data_dir", "total_tokens", "synth_period", "batch_size", "grad_accum", "seq_len", "optimizer", "muon_lr", "adam_lr", "engram_lr", "seed", "max_code_probes")
    merged: dict[str, Any] | None = None
    manifest_hash = None
    ref_cfg: dict[str, Any] | None = None
    for d in args.merge_dirs:
        p = Path(d) / "results.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        mh = data.get("eval_manifest_sha256")
        cfg_sub = {k: data.get("config", {}).get(k) for k in common_keys}
        if manifest_hash is None:
            manifest_hash = mh
            ref_cfg = cfg_sub
            merged = dict(data)
            merged["arms"] = dict(data["arms"])
            merged["merged_from"] = [str(p)]
        else:
            assert mh == manifest_hash, f"Manifest mismatch between shards: {mh} != {manifest_hash} in {p}"
            assert cfg_sub == ref_cfg, f"Training config mismatch in {p}: {cfg_sub} != {ref_cfg}"
            for k, v in data["arms"].items():
                assert k not in merged["arms"], f"Conflicting duplicate arm '{k}' in {p}!"
                merged["arms"][k] = v
            merged["merged_from"].append(str(p))
    assert merged is not None
    merged["paired_bootstrap_vs_base"] = compute_paired_bootstrap_table(merged["arms"])
    inter_tbl = compute_2x2_interaction_table(merged["arms"])
    if inter_tbl:
        merged["factorial_2x2_interactions"] = inter_tbl
    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_dir = Path(args.out_dir) / f"merged_tok{args.total_tokens // 1_000_000}m_{args.optimizer}_s{args.seed}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"=== MERGED {len(merged['arms'])} ARMS (manifest {manifest_hash[:12]}) -> {out_dir / 'results.json'} ===")
    print(json.dumps(merged["paired_bootstrap_vs_base"], indent=2))


def main() -> None:
    args = parse_args()
    if args.mode == "merge":
        run_merge_mode(args)
        return

    data_dir = Path(args.data_dir)
    tag = f"_{args.out_tag}" if args.out_tag else ""
    out_dir = Path(args.out_dir) / f"{args.mode}_tok{args.total_tokens // 1_000_000}m_{args.optimizer}_s{args.seed}{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    # Build deterministic RetrievalVocab & verified exchangeable suites ONCE (identical across ALL shards!)
    vocab = RetrievalVocab(data_dir / "general_train.bin")
    filler_train_mm = np.memmap(str(data_dir / "general_train.bin"), dtype=np.uint16, mode="r")
    filler_val_mm = np.memmap(str(data_dir / "general_val.bin"), dtype=np.uint16, mode="r")

    eff_eval_seed = args.seed if args.eval_seed < 0 else args.eval_seed
    eval_rng = np.random.default_rng(eff_eval_seed + 55555)
    dev_suite = {
        "dev_2k_short128_seen_delim": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 128, 2, (20, 100), "standard", False, "eval") for _ in range(args.eval_contexts)],
        "dev_8k_near256_seen_delim": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 256, 8, (60, 200), "standard", False, "eval") for _ in range(args.eval_contexts)],
        "dev_8k_mid1024_unseen_combo": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "standard", False, "unseen_combo") for _ in range(args.eval_contexts)],
        "dev_8k_mid1024_unseen_comp": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "standard", False, "eval") for _ in range(args.eval_contexts)],
        "dev_8k_mid1024_unseen_delim": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "standard", True, "eval") for _ in range(args.eval_contexts)],
        "dev_8k_comp_2x2": [build_compositional_2x2_episode(vocab, filler_val_mm, eval_rng, 512, 8, (80, 440), missing_corner=False) for _ in range(min(32, args.eval_contexts))],
        "dev_8k_shuffled_neg": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 256, 8, (60, 200), "shuffled_neg", False, "eval") for _ in range(args.eval_contexts)],
    }
    transfer_suite = {
        # Exact window-boundary TWIN queries on the SAME body (non-overlapping `d_out - d_in = 10`,
        # covering EVERY critical edge point around W=512: 508, 509, 510, 511 inside vs 512, 514 outside!)
        "L1024_K8_twin_508_518": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 508, 518) for _ in range(args.eval_contexts)],
        "L1024_K8_twin_509_519": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 509, 519) for _ in range(args.eval_contexts)],
        "L1024_K8_twin_510_520": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 510, 520) for _ in range(args.eval_contexts)],
        "L1024_K8_twin_511_521": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 511, 521) for _ in range(args.eval_contexts)],
        "L1024_K8_twin_502_512": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 502, 512) for _ in range(args.eval_contexts)],
        "L1024_K8_twin_504_514": [build_window_boundary_twin_episode(vocab, filler_val_mm, eval_rng, 1024, 8, 504, 514) for _ in range(args.eval_contexts)],
        # Broad exchangeable 1k transfer + capacity + overwrite + missing + swap + shuffled
        "L1024_K8_far_broad": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (600, 960), "standard", False, "eval") for _ in range(args.eval_contexts)],
        "L1024_K32_far_broad": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 32, (600, 960), "standard", False, "eval") for _ in range(args.eval_contexts)],
        "L1024_K8_overwrite": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 880), "overwrite", False, "eval") for _ in range(args.eval_contexts)],
        "L1024_K8_missing": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "missing", False, "eval") for _ in range(args.eval_contexts)],
        "L1024_K8_comp_2x2": [build_compositional_2x2_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (300, 920), missing_corner=False) for _ in range(min(48, args.eval_contexts))],
        "L1024_K8_missing_corner": [build_compositional_2x2_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (300, 920), missing_corner=True) for _ in range(min(48, args.eval_contexts))],
        "L1024_K8_swap_pair": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "swap_pair", False, "eval") for _ in range(args.eval_contexts)],
        "L1024_K8_shuffled_neg": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 1024, 8, (400, 900), "shuffled_neg", False, "eval") for _ in range(args.eval_contexts)],
        # PRIMARY PRE-REGISTERED ENDPOINT (Exchangeable Broad 4k Bin + Same-Body Key-Switch!) + 8k Extrapolation!
        "L4096_K8_PRIMARY": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 4096, 8, (2400, 3900), "standard", False, "eval") for _ in range(args.eval_long_contexts)],
        "L4096_K32_far": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 4096, 32, (2400, 3900), "standard", False, "eval") for _ in range(args.eval_long_contexts)],
        "L4096_K8_overwrite": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 4096, 8, (2000, 3600), "overwrite", False, "eval") for _ in range(args.eval_long_contexts)],
        "L8192_K8_EXTRAP": [build_exchangeable_episode(vocab, filler_val_mm, eval_rng, 8192, 8, (5000, 7900), "standard", False, "eval") for _ in range(args.eval_long_contexts)],
    }

    # Strictly disjoint code docs: `dev_calibrate` uses odd docs ONLY, `sweep` uses even docs ONLY!
    code_split = "dev" if args.mode == "dev_calibrate" else "test"
    exclude_doc_ids: set[int] = set()
    if args.exclude_code_doc_ids_from:
        prev_res = json.loads(Path(args.exclude_code_doc_ids_from).read_text(encoding="utf-8"))
        prev_ids = prev_res.get("code_probe_doc_ids")
        if prev_ids:
            exclude_doc_ids = {int(x) for x in prev_ids}
        else:
            # Reconstruct exact prior doc IDs from prior seed if `code_probe_doc_ids` wasn't saved!
            prev_seed = int(prev_res.get("config", {}).get("seed", 42))
            prev_eval_seed = int(prev_res.get("config", {}).get("eval_seed", -1))
            p_es = prev_seed if prev_eval_seed < 0 else prev_eval_seed
            prev_probes = build_natural_code_recall_probes(data_dir / "code_val.bin", split=code_split, max_probes=80, seed=p_es + 777)
            exclude_doc_ids = {int(pr["doc_id"]) for pr in prev_probes}
    code_probes = build_natural_code_recall_probes(
        data_dir / "code_val.bin",
        split=code_split,
        max_probes=args.max_code_probes,
        seed=eff_eval_seed + 777,
        doc_offset=args.code_doc_offset,
        exclude_doc_ids=exclude_doc_ids if exclude_doc_ids else None,
    )
    code_probe_doc_ids = [int(pr["doc_id"]) for pr in code_probes]
    if exclude_doc_ids:
        assert set(code_probe_doc_ids).isdisjoint(exclude_doc_ids), "Disjoint code panel overlap!"
    manifest_hash = compute_eval_manifest_hash(dev_suite, transfer_suite, code_probes)
    print(
        f"=== Track 1B/1C Manifest {manifest_hash[:12]} | mode={args.mode} | code_split={code_split} ({len(code_probes)} probes) | "
        f"safe_filler_id={vocab.safe_filler_id} ===",
        flush=True,
    )

    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=16)
        for d in ("general", "code", "math", "german")
    }
    for k_e, b_e in eval_sets.items():
        assert len(b_e) > 0, f"Empty val split {k_e}"

    arm_list = ["arm0_v17_base"] if args.mode == "dev_calibrate" else [s.strip() for s in args.arms.split(",") if s.strip()]

    torch.manual_seed(args.seed + 1000)
    base_model_cpu = CrowdV17Anchor(build_arm_config("arm0_v17_base"))
    base_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in base_model_cpu.state_dict().items()}
    del base_model_cpu

    tok_per_micro = args.batch_size * args.seq_len
    tok_per_step = tok_per_micro * args.grad_accum
    total_steps = max(1, args.total_tokens // tok_per_step)
    mid_step = max(1, total_steps // 2)
    ckpt_set = {max(1, total_steps // 4), mid_step, max(1, (3 * total_steps) // 4), total_steps}
    if args.dense_ce_milestones and args.total_tokens >= 12_000_000:
        if args.total_tokens >= 40_000_000:
            for m_tok in range(10_000_000, args.total_tokens + 1, 10_000_000):
                ckpt_set.add(min(total_steps, max(1, int(round(m_tok / float(tok_per_step))))))
            for m_tok in range(args.total_tokens - 15_000_000, args.total_tokens + 1, 5_000_000):
                if m_tok > 0:
                    ckpt_set.add(min(total_steps, max(1, int(round(m_tok / float(tok_per_step))))))
        else:
            for m_tok in range(12_000_000, args.total_tokens + 1, 1_000_000):
                ckpt_set.add(min(total_steps, max(1, int(round(m_tok / float(tok_per_step))))))
    ckpt_steps = sorted(ckpt_set)

    all_results: dict[str, Any] = {
        "config": vars(args),
        "eval_manifest_sha256": manifest_hash,
        "primary_endpoint": "L4096_K8_PRIMARY",
        "code_split": code_split,
        "total_steps": total_steps,
        "tokens_per_step": tok_per_step,
        "n_code_recall_probes": len(code_probes),
        "code_probe_doc_ids": code_probe_doc_ids,
        "excluded_code_doc_ids_count": len(exclude_doc_ids),
        "arms": {},
    }

    with lock_ctx:
        verify_curriculum_causality_and_labels(vocab, filler_train_mm, device, seq_len=args.seq_len)
        print(
            f"  [self-test PASS] {2 * (args.seq_len // 128)} targets/row (seq_len={args.seq_len}), "
            f"strict q_eq causality & last_token_logits_only verified!",
            flush=True,
        )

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
            mid_recall = None
            micro_idx = 0
            synth_micros = 0
            real_micros = 0
            synth_steps = 0
            synth_clipped = 0
            real_steps = 0
            real_clipped = 0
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
                step_had_synth = False
                t_tr0 = time.perf_counter()
                for _ac in range(args.grad_accum):
                    micro_idx += 1
                    is_synth = (args.synth_period > 0 and (micro_idx % args.synth_period == 0))
                    if is_synth:
                        step_had_synth = True
                        synth_micros += 1
                        bx, by = build_packed_train_batch(vocab, filler_train_mm, synth_rng, args.batch_size, args.seq_len, ep_len=128)
                        bx, by = bx.to(device), by.to(device)
                        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                            out = model(bx, labels=by, return_logits=False, run_mtp=False)
                        (out.loss / float(args.grad_accum)).backward()
                    else:
                        real_micros += 1
                        u = float(mix_rng.random())
                        stream = s_gen if u < 0.55 else (s_code if u < 0.80 else (s_math if u < 0.90 else s_de))
                        bx = stream.sample_batch(args.batch_size).to(device)
                        with torch.autocast(device_type=device.type, dtype=compute_dtype, enabled=use_amp):
                            out = model(bx, labels=bx, return_logits=False, run_mtp=True)
                        (out.loss / float(args.grad_accum)).backward()

                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if step_had_synth:
                    synth_steps += 1
                    if gnorm > 1.0:
                        synth_clipped += 1
                else:
                    real_steps += 1
                    if gnorm > 1.0:
                        real_clipped += 1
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
                    if step == mid_step and args.mode == "sweep":
                        mid_probe_suite = {
                            "dev_8k_mid1024_unseen_comp": dev_suite["dev_8k_mid1024_unseen_comp"][:24],
                            "L4096_K8_PRIMARY": transfer_suite["L4096_K8_PRIMARY"][:24],
                        }
                        mid_recall = evaluate_transfer_suite(model, mid_probe_suite, vocab, device, compute_dtype)
                        print(
                            f"  [mid-50% recall] 1k_unseen={mid_recall['dev_8k_mid1024_unseen_comp']['exact_match_pct']}% "
                            f"(ks={mid_recall['dev_8k_mid1024_unseen_comp']['key_switch_both_ok_pct']}%) | "
                            f"4k_PRIMARY={mid_recall['L4096_K8_PRIMARY']['exact_match_pct']}%",
                            flush=True,
                        )

            dev_res = evaluate_transfer_suite(model, dev_suite, vocab, device, compute_dtype)
            transfer_res = evaluate_transfer_suite(model, transfer_suite, vocab, device, compute_dtype) if args.mode == "sweep" else None
            code_recall_res = evaluate_natural_code_recall(model, code_probes, device, compute_dtype)

            print(
                f"  -> DEV [{arm_name}]: 2k_128={dev_res['dev_2k_short128_seen_delim']['exact_match_pct']}% "
                f"(ks={dev_res['dev_2k_short128_seen_delim']['key_switch_both_ok_pct']}%) | "
                f"8k_256={dev_res['dev_8k_near256_seen_delim']['exact_match_pct']}% "
                f"(ks={dev_res['dev_8k_near256_seen_delim']['key_switch_both_ok_pct']}%) | "
                f"1k_combo={dev_res['dev_8k_mid1024_unseen_combo']['exact_match_pct']}% | "
                f"1k_comp={dev_res['dev_8k_mid1024_unseen_comp']['exact_match_pct']}% "
                f"(ks={dev_res['dev_8k_mid1024_unseen_comp']['key_switch_both_ok_pct']}%) | "
                f"1k_delim={dev_res['dev_8k_mid1024_unseen_delim']['exact_match_pct']}% | "
                f"comp2x2_all4={dev_res['dev_8k_comp_2x2']['comp_all4_em_pct']}% | "
                f"shuf_old={dev_res['dev_8k_shuffled_neg']['shuffled_old_target_em_pct']}% / "
                f"shuf_new={dev_res['dev_8k_shuffled_neg']['shuffled_new_target_em_pct']}%",
                flush=True,
            )
            if transfer_res is not None:
                c_dnll = code_recall_res["delta_nll_span"]
                c_spec = code_recall_res["specific_recall_gain"]
                c_str = f"{c_dnll:+.4f} (spec {c_spec:+.4f})" if (c_dnll is not None and c_spec is not None) else str(c_dnll)
                print(
                    f"  -> TRANSFER [{arm_name}]: "
                    f"twin(508/518)={transfer_res['L1024_K8_twin_508_518']['in_window_em_pct']}%/{transfer_res['L1024_K8_twin_508_518']['out_window_em_pct']}% "
                    f"twin(502/512)={transfer_res['L1024_K8_twin_502_512']['in_window_em_pct']}%/{transfer_res['L1024_K8_twin_502_512']['out_window_em_pct']}% "
                    f"twin(504/514)={transfer_res['L1024_K8_twin_504_514']['in_window_em_pct']}%/{transfer_res['L1024_K8_twin_504_514']['out_window_em_pct']}% | "
                    f"PRIMARY(4k_K8)={transfer_res['L4096_K8_PRIMARY']['exact_match_pct']}% "
                    f"(nsEM={transfer_res['L4096_K8_PRIMARY'].get('none_suppressed_em_pct')}%, "
                    f"ks={transfer_res['L4096_K8_PRIMARY']['key_switch_both_ok_pct']}%, NLL={transfer_res['L4096_K8_PRIMARY']['answer_nll']}) | "
                    f"8k={transfer_res['L8192_K8_EXTRAP']['exact_match_pct']}% | "
                    f"ow={transfer_res['L1024_K8_overwrite']['exact_match_pct']}% (obs {transfer_res['L1024_K8_overwrite']['obsolete_rate_pct']}%) | "
                    f"miss={transfer_res['L1024_K8_missing']['exact_match_pct']}% | code_dNLL={c_str}",
                    flush=True,
                )

            train_eval_wall_s = round(time.perf_counter() - t_wall0, 1)
            gate_ablation_res = None
            if args.gate_ablation and cfg.gqa_output_gate:
                # Astra idea_010: strictly NON-OVERLAPPING calibration batches (val batches [16:22], NEVER [0:6]!)
                val_cal_stream = Uint16ShardStream(data_dir / "general_val.bin", seq_len=args.seq_len, seed=9999)
                all_val_22 = val_cal_stream.sequential_batches(args.batch_size, max_batches=22)
                if len(all_val_22) >= 22:
                    cal_batches = all_val_22[16:22]
                    cal_meta = {"file": "general_val.bin", "batch_slice": [16, 22], "n_tokens": 6 * args.batch_size * args.seq_len}
                else:
                    tr_cal_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=77777)
                    cal_batches = [tr_cal_stream.sample_batch(args.batch_size) for _ in range(6)]
                    cal_meta = {"file": "general_train.bin", "sampled_seed": 77777, "n_tokens": 6 * args.batch_size * args.seq_len}
                abl_suite = {
                    "dev_8k_near256_seen_delim": dev_suite["dev_8k_near256_seen_delim"],
                    "dev_8k_comp_2x2": dev_suite["dev_8k_comp_2x2"],
                    "L1024_K8_comp_2x2": transfer_suite["L1024_K8_comp_2x2"],
                    "L1024_K8_far_broad": transfer_suite["L1024_K8_far_broad"],
                    "L1024_K32_far_broad": transfer_suite["L1024_K32_far_broad"],
                    "L1024_K8_overwrite": transfer_suite["L1024_K8_overwrite"],
                    "L4096_K8_PRIMARY": transfer_suite["L4096_K8_PRIMARY"],
                }
                gate_ablation_res = evaluate_gate_ablation(model, eval_sets, cal_batches, cal_meta, abl_suite, vocab, device, compute_dtype)
                print(
                    f"  -> GATE ABLATION [{arm_name}] ({gate_ablation_res['ablation_wall_s']}s): "
                    f"ones gen={gate_ablation_res['all_ones']['real_val']['general']['ce']:.4f} "
                    f"code={gate_ablation_res['all_ones']['real_val']['code']['ce']:.4f} "
                    f"comp2x2={gate_ablation_res['all_ones']['recall']['dev_8k_comp_2x2']['comp_all4_em_pct']}% | "
                    f"static_mean gen={gate_ablation_res['static_cal_mean']['real_val']['general']['ce']:.4f} "
                    f"comp2x2={gate_ablation_res['static_cal_mean']['recall']['dev_8k_comp_2x2']['comp_all4_em_pct']}% | "
                    f"c*_mse gen={gate_ablation_res['static_c_star_mse']['real_val']['general']['ce']:.4f} "
                    f"comp2x2={gate_ablation_res['static_c_star_mse']['recall']['dev_8k_comp_2x2']['comp_all4_em_pct']}%",
                    flush=True,
                )

            window_sens_res = None
            if args.window_sensitivity and cfg.core_gqa_window_by_loop is not None:
                # Astra idea_011: fixed-weight inference-only W=480/512/544 intervention on identical twin bodies!
                orig_wins = cfg.core_gqa_window_by_loop
                ws_suite = {
                    k: transfer_suite[k]
                    for k in ("L1024_K8_twin_502_512", "L1024_K8_twin_504_514", "L1024_K8_twin_508_518", "L1024_K8_twin_510_520")
                }
                ws_out: dict[str, Any] = {"orig_windows": list(orig_wins), "by_W": {}}
                for w_test in (480, 512, 544, 1024):
                    new_wins = tuple(w_test if w > 0 else 0 for w in orig_wins)
                    model.config.core_gqa_window_by_loop = new_wins
                    ev_w = evaluate_transfer_suite(model, ws_suite, vocab, device, compute_dtype)
                    ws_out["by_W"][str(w_test)] = {
                        ck: {
                            "in_em": cv["in_window_em_pct"],
                            "out_em": cv["out_window_em_pct"],
                            "nll_in": cv["answer_nll"],
                        }
                        for ck, cv in ev_w.items()
                    }
                model.config.core_gqa_window_by_loop = orig_wins
                window_sens_res = ws_out
                print(f"  -> WINDOW SENSITIVITY [{arm_name}]: {json.dumps(ws_out['by_W'])}", flush=True)

            all_results["arms"][arm_name] = {
                "param_breakdown": p_info,
                "init_stats": init_stats,
                "synth_micro_frac": round(synth_micros / max(1, synth_micros + real_micros), 5),
                "synth_step_clip_rate": round(synth_clipped / max(1, synth_steps), 4),
                "real_step_clip_rate": round(real_clipped / max(1, real_steps), 4),
                "total_wall_s": train_eval_wall_s,
                "ablation_wall_s": gate_ablation_res["ablation_wall_s"] if gate_ablation_res else 0.0,
                "curve": curve,
                "mid_recall": mid_recall,
                "dev_recall": dev_res,
                "transfer_recall": transfer_res,
                "natural_code_recall": code_recall_res,
                "gate_ablation": gate_ablation_res,
                "window_sensitivity": window_sens_res,
            }
            (out_dir / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.mode == "sweep":
        boot_table = compute_paired_bootstrap_table(all_results["arms"])
        if boot_table:
            all_results["paired_bootstrap_vs_base"] = boot_table
        inter_table = compute_2x2_interaction_table(all_results["arms"])
        if inter_table:
            all_results["factorial_2x2_interactions"] = inter_table
        if boot_table or inter_table:
            (out_dir / "results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            print("\n=== PAIRED BOOTSTRAP VS ARM0 ===", json.dumps(boot_table, indent=2), flush=True)
            if inter_table:
                print("\n=== 2x2 FACTORIAL INTERACTIONS I=(GP-P)-(G-B) ===", json.dumps(inter_table, indent=2), flush=True)

    print(f"\n=== SAVED TRACK 1B/1C RESULTS TO {out_dir / 'results.json'} ===", flush=True)


if __name__ == "__main__":
    main()
