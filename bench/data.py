"""Token shard readers (CrowdGPT uint16 `.bin`) + 80/20 Domain/Replay mixer + Synthetic multi-domain generator."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch


class Uint16ShardStream:
    """Memory-mapped CrowdGPT 65k BPE (`uint16`) `.bin` shard sampler."""

    def __init__(self, path: str | Path, seq_len: int, seed: int = 42):
        self.path = Path(path)
        self.seq_len = int(seq_len)
        self.data = np.memmap(str(self.path), dtype=np.uint16, mode="r")
        if len(self.data) <= self.seq_len + 1:
            raise ValueError(f"Shard {self.path} too small ({len(self.data)} tokens) for seq_len={self.seq_len}")
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> torch.LongTensor:
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        arr = np.stack([self.data[s : s + self.seq_len].astype(np.int64) for s in starts], axis=0)
        return torch.from_numpy(arr)

    def sequential_batches(self, batch_size: int, max_batches: int = 32) -> list[torch.LongTensor]:
        out: list[torch.LongTensor] = []
        stride = self.seq_len
        n_total = (len(self.data) - 1) // stride
        n_use = min(n_total, batch_size * max_batches)
        seqs = [self.data[i * stride : (i + 1) * stride].astype(np.int64) for i in range(n_use)]
        for i in range(0, len(seqs) - batch_size + 1, batch_size):
            out.append(torch.from_numpy(np.stack(seqs[i : i + batch_size], axis=0)))
        return out


class SyntheticDomainStream:
    """Deterministic Markov/pattern token generator for distinct synthetic domains (CPU/GPU smoke tests).

    Each domain uses a distinct token sub-vocabulary + distinct transition rule so we can cleanly verify
    expert specialization, contrastive routing, and cross-domain switching in seconds.
    """

    def __init__(self, domain_id: int, vocab_size: int, seq_len: int, seed: int = 42):
        self.domain_id = int(domain_id)
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.rng = torch.Generator().manual_seed(seed + 1009 * self.domain_id)

        # Partition tokens [8..vocab-1] into 4 disjoint bands for domains 0..3; domain -1 = general mix
        usable = max(32, self.vocab_size - 8)
        band = usable // 4
        self.band_size = max(8, band)
        self.offset = 8 + (self.domain_id % 4) * self.band_size if self.domain_id >= 0 else 8

    def _gen_domain_seq(self, dom: int, length: int) -> torch.Tensor:
        off = 8 + (dom % 4) * self.band_size
        step = (dom % 4) + 1  # Distinct deterministic modular progression per domain!
        start = int(torch.randint(0, self.band_size, (1,), generator=self.rng).item())
        seq = torch.empty(length, dtype=torch.long)
        cur = start
        for t in range(length):
            if t > 0 and (t % 7 == 0):
                # Periodic anchor token + small stochastic jump
                cur = (cur + step * 2 + int(torch.randint(0, 2, (1,), generator=self.rng).item())) % self.band_size
            else:
                cur = (cur + step) % self.band_size
            seq[t] = off + cur
        return seq

    def sample_batch(self, batch_size: int) -> torch.LongTensor:
        rows = []
        for _ in range(batch_size):
            if self.domain_id == -1:
                # General replay mix: uniform random across all tokens
                rows.append(torch.randint(8, self.vocab_size, (self.seq_len,), generator=self.rng))
            elif self.domain_id == -2:
                # Cross-domain stitched sequence: first half Domain 0, second half Domain 1!
                half = self.seq_len // 2
                s0 = self._gen_domain_seq(0, half)
                s1 = self._gen_domain_seq(1, self.seq_len - half)
                rows.append(torch.cat([s0, s1], dim=0))
            else:
                rows.append(self._gen_domain_seq(self.domain_id, self.seq_len))
        return torch.stack(rows, dim=0)


def sample_mixed_batch(
    domain_stream: Uint16ShardStream | SyntheticDomainStream,
    replay_stream: Uint16ShardStream | SyntheticDomainStream | None,
    batch_size: int,
    domain_ratio: float = 0.80,
) -> tuple[torch.LongTensor, torch.Tensor]:
    """Builds an 80/20 Domain + Base-Replay batch alongside binary `domain_targets` (`[B]`)."""
    if replay_stream is None or domain_ratio >= 1.0:
        x = domain_stream.sample_batch(batch_size)
        return x, torch.ones(batch_size, dtype=torch.float32)

    n_dom = max(1, min(batch_size - 1, round(batch_size * domain_ratio))) if batch_size > 1 else 1
    n_rep = batch_size - n_dom
    x_dom = domain_stream.sample_batch(n_dom)
    if n_rep > 0:
        x_rep = replay_stream.sample_batch(n_rep)
        x = torch.cat([x_dom, x_rep], dim=0)
        targets = torch.cat([torch.ones(n_dom), torch.zeros(n_rep)], dim=0)
    else:
        x = x_dom
        targets = torch.ones(n_dom)
    return x, targets
