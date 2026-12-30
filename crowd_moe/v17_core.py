"""Standalone pure-PyTorch Crowd-v1.7 Anchor (bit-exact with CrowdGPT/Crowd-v1.7).

Zero Hugging Face `transformers` dependency required at runtime — works directly inside
minimal PyTorch + safetensors environments (SENECA Lab, CrowdGPT client, ROCm/CUDA/MPS/CPU)
while staying 100% state_dict compatible with `model_bf16.safetensors` & `engram_bf16.safetensors`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")

_HAS_FLA_DELTANET = False
_FLA_DELTANET_FAILED = False
_fla_chunk_gated_delta_rule = None
try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gated_delta_rule  # type: ignore

    _HAS_FLA_DELTANET = True
except Exception:
    _HAS_FLA_DELTANET = False


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in str(ver).split("."):
        num = ""
        for ch in tok:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            parts.append(int(num))
    return tuple(parts)


def _fla_compatible_for_device(device: torch.device) -> bool:
    global _FLA_DELTANET_FAILED
    if not _HAS_FLA_DELTANET or _FLA_DELTANET_FAILED or device.type != "cuda":
        return False
    if os.getenv("CROWD_V1_7_DISABLE_FLA", "0").strip().lower() in ("1", "true", "yes"):
        return False
    if getattr(torch.version, "hip", None) is None:
        try:
            cc_major, _ = torch.cuda.get_device_capability(device)
            if cc_major >= 10:
                import triton  # type: ignore

                if _parse_version_tuple(getattr(triton, "__version__", "0.0.0")) < (3, 7, 1):
                    _FLA_DELTANET_FAILED = True
                    return False
        except Exception:
            _FLA_DELTANET_FAILED = True
            return False
    return True


def _run_fla_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    global _FLA_DELTANET_FAILED
    if not _fla_compatible_for_device(q.device):
        return None, None
    try:
        out, final_state = _fla_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=1.0,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=False,
        )
        return out, final_state
    except Exception:
        _FLA_DELTANET_FAILED = True
        return None, None


@dataclass
class CrowdV17Config:
    """Configuration matching `CrowdGPT/Crowd-v1.7/config.json`."""

    vocab_size: int = 65536
    hidden_size: int = 1536
    intermediate_size: int = 4352
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 96
    num_entry_layers: int = 6
    num_core_layers: int = 8
    num_exit_layers: int = 6
    num_loops: int = 2
    max_loops: int = 3
    max_position_embeddings: int = 16384
    native_context_length: int = 4096
    rope_theta: float = 50000.0
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    use_loop_film: bool = True
    use_value_residual: bool = True
    use_deltanet: bool = True
    deltanet_full_every: int = 4
    deltanet_chunk_size: int = 64
    # v1.8 Architecture Research Extensions (all default to exact v1.7 parity!)
    gqa_output_gate: bool = False  # Identity-init per-head scalar gate 2*sigmoid(h @ Wg), Wg=0
    core_gqa_layers: tuple[int, ...] | list[int] | None = None  # Explicit 1-based core GQA block indices
    core_gqa_window_by_loop: tuple[int, ...] | list[int] | None = None  # Per-loop sliding window W (0=full)
    core_ffn_extra_channels: tuple[int, ...] | list[int] | None = None  # Optional per-core-block extra FFN channels
    engram_buckets: int = 683593
    engram_dim: int = 512
    engram_layer: int = 2
    mtp_weight: float = 0.2
    z_loss_weight: float = 1e-4
    chunked_ce_tokens: int = 1024
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    bos_token_id: int = 65472
    eos_token_id: int = 65473
    pad_token_id: int = 65474

    def __post_init__(self) -> None:
        self.max_loops = max(int(self.max_loops), int(self.num_loops))
        self.engram_layer = max(1, min(int(self.num_entry_layers), int(self.engram_layer)))

    @property
    def physical_layers(self) -> int:
        return int(self.num_entry_layers + self.num_core_layers + self.num_exit_layers)

    @property
    def effective_layers(self) -> int:
        return int(self.num_entry_layers + (self.num_core_layers * self.num_loops) + self.num_exit_layers)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CrowdV17Config":
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "CrowdV17Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def mini_85m(cls, vocab_size: int = 65536) -> "CrowdV17Config":
        """Fast Phase-1 ablation preset (~71M core + ~34M Engram, 100% 65k shard compatible)."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=512,
            intermediate_size=1408,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            num_entry_layers=4,
            num_core_layers=4,
            num_exit_layers=4,
            num_loops=2,
            max_loops=3,
            max_position_embeddings=8192,
            native_context_length=2048,
            deltanet_full_every=4,
            deltanet_chunk_size=64,
            engram_buckets=131071,
            engram_dim=256,
            engram_layer=2,
            chunked_ce_tokens=512,
        )

    @classmethod
    def tiny_test(cls, vocab_size: int = 256) -> "CrowdV17Config":
        """Sub-second CPU invariant-test preset preserving all Crowd-v1.7 mechanics."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_entry_layers=2,
            num_core_layers=4,
            num_exit_layers=2,
            num_loops=2,
            max_loops=3,
            max_position_embeddings=512,
            native_context_length=128,
            deltanet_full_every=4,
            deltanet_chunk_size=16,
            engram_buckets=521,
            engram_dim=32,
            engram_layer=2,
            chunked_ce_tokens=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, scale_mod: torch.Tensor | None = None) -> torch.Tensor:
        w = self.weight if scale_mod is None else (self.weight * (1.0 + scale_mod.reshape(-1)))
        if _HAS_FUSED_RMS_NORM:
            return F.rms_norm(x, (x.shape[-1],), w.to(x.dtype), self.eps)
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * w.to(x.dtype)


def build_rope_tables(
    max_seq: int,
    head_dim: int,
    base: float = 50000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_seq, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    t = x.shape[2]
    c = cos[:, :, pos_offset : pos_offset + t, :].to(x.dtype)
    s = sin[:, :, pos_offset : pos_offset + t, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


def _ce_z_chunk(h_chunk: torch.Tensor, weight: torch.Tensor, t_chunk: torch.Tensor, z_weight: float) -> torch.Tensor:
    logits = F.linear(h_chunk, weight)
    loss = F.cross_entropy(logits, t_chunk, ignore_index=-100, reduction="sum")
    if z_weight > 0.0:
        valid = (t_chunk != -100).to(torch.float32)
        z = logits.logsumexp(dim=-1).float().pow(2)
        loss = loss + z_weight * (z * valid).sum()
    return loss


def chunked_cross_entropy(
    h: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    z_weight: float = 0.0,
    chunk_tokens: int = 1024,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    h_flat = h.reshape(-1, h.shape[-1])
    t_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    valid_count = (t_flat != -100).sum()
    denom = valid_count.clamp_min(1).to(torch.float32)

    total = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        hc = h_flat[start:end]
        tc = t_flat[start:end]
        if use_checkpoint and h.requires_grad:
            c_loss = checkpoint(_ce_z_chunk, hc, weight, tc, z_weight, use_reentrant=False)
        else:
            c_loss = _ce_z_chunk(hc, weight, tc, z_weight)
        total = total + c_loss.float()
    return torch.where(valid_count > 0, total / denom, torch.zeros_like(total))


@dataclass
class CrowdV17Cache:
    """Exact incremental decode cache for Crowd-v1.7 (100% preserved under Option A)."""

    entry_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    core_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    core_deltanet: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    exit_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    engram_prev_tokens: torch.Tensor | None = None
    seen_tokens: int = 0

    def __len__(self) -> int:
        return int(self.seen_tokens)


@dataclass
class CrowdV17Output:
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: CrowdV17Cache | None = None
    router_aux_loss: torch.Tensor | None = None


class LoopConditioner(nn.Module):
    def __init__(self, max_loops: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.loop_emb = nn.Parameter(torch.zeros(max_loops, 1, 1, hidden_size))
        self.loop_norm = RMSNorm(hidden_size, eps=eps)
        self.loop_alpha = nn.Parameter(torch.full((max_loops,), 0.8))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.loop_emb)
        nn.init.constant_(self.loop_alpha, 0.8)


class ExitMTPHead(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.norm_h = RMSNorm(hidden_size, eps=eps)
        self.norm_e = RMSNorm(hidden_size, eps=eps)
        self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.out_norm = RMSNorm(hidden_size, eps=eps)

    def forward(self, h: torch.Tensor, next_emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat((self.norm_h(h), self.norm_e(next_emb)), dim=-1)
        return self.out_norm(h + self.proj(fused))


class CompactEngramTable(nn.Module):
    def __init__(self, buckets: int, engram_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.buckets = int(buckets)
        self.engram_dim = int(engram_dim)
        self.cpu_offload = False
        self.table = nn.Embedding(self.buckets, self.engram_dim)
        self.norm = RMSNorm(self.engram_dim, eps=eps)
        self.proj = nn.Linear(self.engram_dim, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.table.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.gate)

    def set_cpu_offload(self, enabled: bool) -> None:
        self.cpu_offload = bool(enabled)
        if self.cpu_offload:
            self.table.to("cpu")

    def forward(
        self,
        input_ids: torch.Tensor,
        target_dtype: torch.dtype,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids_i64 = input_ids.to(torch.int64)
        bsz = ids_i64.shape[0]
        if prev_tokens is None:
            prefix = torch.zeros((bsz, 2), dtype=torch.int64, device=ids_i64.device)
        else:
            prefix = prev_tokens.to(device=ids_i64.device, dtype=torch.int64)
        full = torch.cat((prefix, ids_i64), dim=1)
        prev1 = full[:, 1:-1]
        prev2 = full[:, :-2]
        next_prev = full[:, -2:].detach()

        h2 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761)) % self.buckets
        h3 = ((ids_i64 * 1000003) ^ (prev1 * 2654435761) ^ (prev2 * 1597334677)) % self.buckets

        if self.cpu_offload and self.table.weight.device.type == "cpu" and ids_i64.device.type != "cpu":
            e = 0.5 * (self.table(h2.cpu()) + self.table(h3.cpu()))
            e = e.to(device=ids_i64.device, dtype=target_dtype, non_blocking=True)
        else:
            if self.table.weight.device != ids_i64.device:
                self.table.to(ids_i64.device)
            e = 0.5 * (self.table(h2) + self.table(h3))
            e = e.to(target_dtype)

        return torch.tanh(self.gate).to(target_dtype) * self.proj(self.norm(e)), next_prev


class GatedDeltaNetAttention(nn.Module):
    def __init__(self, cfg: CrowdV17Config):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.inner_dim = self.num_heads * self.head_dim
        self.chunk_size = max(16, int(cfg.deltanet_chunk_size))

        self.q_proj = nn.Linear(cfg.hidden_size, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(cfg.hidden_size, self.inner_dim, bias=False)
        self.alpha_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=True)
        self.o_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.proj = nn.Linear(self.inner_dim, cfg.hidden_size, bias=False)

        nn.init.constant_(self.alpha_proj.bias, 2.8)
        nn.init.constant_(self.beta_proj.bias, -1.6)

    def forward(
        self,
        h: torch.Tensor,
        recurrent_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, _ = h.shape
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = h.dtype

        if t == 1 and (recurrent_state is not None or return_state):
            q = F.normalize(self.q_proj(h).view(b, 1, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj(h).view(b, 1, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
            v = self.v_proj(h).view(b, 1, nh, hd).transpose(1, 2).float()
            g_out = F.silu(self.g_proj(h).view(b, 1, nh, hd).transpose(1, 2))
            log_alpha = F.logsigmoid(self.alpha_proj(h).transpose(1, 2).float()).clamp_min(-8.0)
            beta = torch.sigmoid(self.beta_proj(h).transpose(1, 2).float())

            state = (
                recurrent_state.to(device=h.device, dtype=torch.float32)
                if recurrent_state is not None
                else torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
            )
            alpha = log_alpha.exp()[:, :, 0, None, None]
            bt = beta[:, :, 0, None, None]
            k_t, v_t, q_t = k[:, :, 0, :], v[:, :, 0, :], q[:, :, 0, :]

            state = state * alpha
            pred = torch.einsum("bhij,bhi->bhj", state, k_t)
            state = state + bt * torch.einsum("bhi,bhj->bhij", k_t, v_t - pred)
            o_t = torch.einsum("bhij,bhi->bhj", state, q_t).unsqueeze(2)
            out = self.o_norm(o_t.to(orig_dtype)) * g_out.to(orig_dtype)
            y = self.proj(out.transpose(1, 2).contiguous().view(b, 1, self.inner_dim))
            return y, (state if return_state else None)

        fla_dtype = (
            torch.get_autocast_dtype("cuda")
            if (h.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else orig_dtype
        )
        if fla_dtype in (torch.bfloat16, torch.float16) and _fla_compatible_for_device(h.device):
            q_f = F.normalize(self.q_proj(h).view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            k_f = F.normalize(self.k_proj(h).view(b, t, nh, hd).float(), p=2, dim=-1, eps=1e-6).to(fla_dtype).contiguous()
            v_f = self.v_proj(h).view(b, t, nh, hd).to(fla_dtype).contiguous()
            g_f = F.logsigmoid(self.alpha_proj(h).float()).clamp_min(-8.0).contiguous()
            beta_f = torch.sigmoid(self.beta_proj(h).float()).to(fla_dtype).contiguous()
            init_s = recurrent_state.to(device=h.device, dtype=torch.float32).contiguous() if recurrent_state is not None else None
            o_fla, final_s = _run_fla_gated_delta_rule(
                q_f, k_f, v_f, g_f, beta_f, initial_state=init_s, output_final_state=return_state
            )
            if o_fla is not None:
                g_out_f = F.silu(self.g_proj(h).view(b, t, nh, hd))
                out_f = self.o_norm(o_fla.to(orig_dtype)) * g_out_f.to(orig_dtype)
                return self.proj(out_f.reshape(b, t, self.inner_dim)), (final_s.float() if final_s is not None else None)

        q = F.normalize(self.q_proj(h).view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h).view(b, t, nh, hd).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
        v = self.v_proj(h).view(b, t, nh, hd).transpose(1, 2).float()
        g_out = F.silu(self.g_proj(h).view(b, t, nh, hd).transpose(1, 2))
        log_alpha = F.logsigmoid(self.alpha_proj(h).transpose(1, 2).float()).clamp_min(-8.0)
        beta = torch.sigmoid(self.beta_proj(h).transpose(1, 2).float())

        cs = min(self.chunk_size, t)
        pad = (cs - (t % cs)) % cs
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_alpha = F.pad(log_alpha, (0, pad))
            beta = F.pad(beta, (0, pad))

        t_pad = q.shape[2]
        n_chunks = t_pad // cs
        q = q.view(b, nh, n_chunks, cs, hd)
        k = k.view(b, nh, n_chunks, cs, hd)
        v = v.view(b, nh, n_chunks, cs, hd)
        la = log_alpha.view(b, nh, n_chunks, cs)
        bt = beta.view(b, nh, n_chunks, cs)

        g_cum = la.cumsum(dim=-1)
        g_diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(-20.0, 20.0)
        strict_lower = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=h.device), diagonal=-1)
        causal_mask = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=h.device), diagonal=0)
        decay_strict = torch.where(strict_lower, g_diff.exp(), torch.zeros_like(g_diff))
        decay_causal = torch.where(causal_mask, g_diff.exp(), torch.zeros_like(g_diff))

        kk = torch.matmul(k, k.transpose(-1, -2))
        eye = torch.eye(cs, device=h.device, dtype=torch.float32)
        a_mat = eye + bt.unsqueeze(-1) * decay_strict * kk

        rhs_w = (bt * g_cum.exp()).unsqueeze(-1) * k
        rhs_u = bt.unsqueeze(-1) * v
        w_all = torch.linalg.solve_triangular(a_mat, rhs_w, upper=False, unitriangular=True)
        u_all = torch.linalg.solve_triangular(a_mat, rhs_u, upper=False, unitriangular=True)

        qk_causal = torch.matmul(q, k.transpose(-1, -2)) * decay_causal
        q_scaled = q * g_cum.exp().unsqueeze(-1)
        g_end = g_cum[..., -1:]
        k_decay_end = k * (g_end - g_cum).clamp(-20.0, 20.0).exp().unsqueeze(-1)
        chunk_decay = g_end.squeeze(-1).exp()

        state = (
            recurrent_state.to(device=h.device, dtype=torch.float32)
            if recurrent_state is not None
            else torch.zeros((b, nh, hd, hd), device=h.device, dtype=torch.float32)
        )
        outs = []
        for idx in range(n_chunks):
            u_adj = u_all[:, :, idx] - torch.matmul(w_all[:, :, idx], state)
            o_chunk = torch.matmul(q_scaled[:, :, idx], state) + torch.matmul(qk_causal[:, :, idx], u_adj)
            outs.append(o_chunk)
            state = state * chunk_decay[:, :, idx, None, None] + torch.matmul(
                k_decay_end[:, :, idx].transpose(-1, -2), u_adj
            )

        out = torch.cat(outs, dim=2)[:, :, :t, :]
        out = self.o_norm(out.to(orig_dtype)) * g_out.to(orig_dtype)
        return self.proj(out.transpose(1, 2).contiguous().view(b, t, self.inner_dim)), (state if return_state else None)


class CrowdV17Block(nn.Module):
    """Crowd-v1.7 block with an optional non-invasive `delta_module` sidecar on `h2`."""

    def __init__(
        self,
        cfg: CrowdV17Config,
        is_core: bool = False,
        accept_value_residual: bool = False,
        use_deltanet: bool = False,
        ffn_intermediate_override: int | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.is_core = bool(is_core)
        self.use_deltanet = bool(use_deltanet)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.accept_value_residual = bool(accept_value_residual and cfg.use_value_residual and not self.use_deltanet)

        self.norm1 = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm2 = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

        if self.is_core and cfg.use_loop_film:
            self.loop_film_attn = nn.Parameter(torch.zeros(cfg.max_loops, 1, 1, cfg.hidden_size))
            self.loop_film_mlp = nn.Parameter(torch.zeros(cfg.max_loops, 1, 1, cfg.hidden_size))
        else:
            self.loop_film_attn = None
            self.loop_film_mlp = None

        if self.use_deltanet:
            self.deltanet = GatedDeltaNetAttention(cfg)
            self.q_proj = self.k_proj = self.v_proj = self.o_proj = None
            self.q_norm = self.k_norm = None
            self.v_res_alpha = None
            self.o_gate_proj = None
        else:
            self.deltanet = None
            self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
            self.v_res_alpha = nn.Parameter(torch.tensor(0.5)) if self.accept_value_residual else None
            self.o_gate_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=False) if cfg.gqa_output_gate else None
        self._gate_override_mode: str | None = None
        self._gate_static_by_loop: dict[int, torch.Tensor] | None = None
        self._gate_recorder: dict[int, list[torch.Tensor]] | None = None

        inter_dim = int(cfg.intermediate_size if ffn_intermediate_override is None else ffn_intermediate_override)
        self.gate_proj = nn.Linear(cfg.hidden_size, inter_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        loop_idx: int = -1,
        v0: torch.Tensor | None = None,
        return_v: bool = False,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        deltanet_state: torch.Tensor | None = None,
        use_cache: bool = False,
        delta_module: nn.Module | None = None,
        attn_film_module: nn.Module | None = None,
        domain_targets: torch.Tensor | None = None,
        window_size: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any, torch.Tensor | None]:
        s1 = self.loop_film_attn[loop_idx] if (self.loop_film_attn is not None and loop_idx >= 0) else None
        h = self.norm1(x, scale_mod=s1)
        attn_film_aux: torch.Tensor | None = None
        if attn_film_module is not None:
            h, attn_film_aux = attn_film_module(h, loop_idx=loop_idx, domain_targets=domain_targets)
        v_raw: torch.Tensor | None = None
        next_cache: Any = None

        if self.use_deltanet:
            assert self.deltanet is not None
            dn_out, next_state = self.deltanet(h, recurrent_state=deltanet_state, return_state=use_cache)
            x = x + dn_out
            next_cache = next_state
        else:
            b, t, _ = h.shape
            q = self.q_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.q_norm is not None:
                q = self.q_norm(q)
                k = self.k_norm(k)

            q = apply_rope(q, cos, sin, pos_offset=pos_offset)
            k = apply_rope(k, cos, sin, pos_offset=pos_offset)

            if return_v:
                v_raw = v
            if self.v_res_alpha is not None and v0 is not None:
                lam = torch.sigmoid(self.v_res_alpha).to(v.dtype)
                v = (1.0 - lam) * v + lam * v0.to(v.dtype)

            l_prev = 0
            if kv_cache is not None:
                k_prev, v_prev = kv_cache
                l_prev = int(k_prev.shape[2])
                k = torch.cat((k_prev, k), dim=2)
                v = torch.cat((v_prev, v), dim=2)

            k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

            w_sz = int(window_size)
            if w_sz > 0:
                # Exact sliding-window causal mask using TRUE absolute key positions `k_start = pos_offset - l_prev`
                k_len = int(k_attn.shape[2])
                k_start = pos_offset - l_prev
                q_idx = torch.arange(pos_offset, pos_offset + t, device=x.device)[:, None]
                k_idx = torch.arange(k_start, k_start + k_len, device=x.device)[None, :]
                attn_mask = (k_idx <= q_idx) & (k_idx > (q_idx - w_sz))
                attn = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=False)
            elif t == 1 and kv_cache is not None:
                attn = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
            elif kv_cache is not None:
                k_len = int(k_attn.shape[2])
                k_start = pos_offset - l_prev
                q_idx = torch.arange(pos_offset, pos_offset + t, device=x.device)[:, None]
                k_idx = torch.arange(k_start, k_start + k_len, device=x.device)[None, :]
                attn_mask = k_idx <= q_idx
                attn = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=False)
            else:
                attn = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)

            # Trim KV cache AFTER computing multi-token attention (keep last W-1 prior keys for next query!)
            if use_cache:
                if w_sz > 0:
                    keep = max(0, w_sz - 1)
                    if keep == 0:
                        next_cache = (k[:, :, :0, :].contiguous(), v[:, :, :0, :].contiguous())
                    elif k.shape[2] > keep:
                        next_cache = (k[:, :, -keep:, :].contiguous(), v[:, :, -keep:, :].contiguous())
                    else:
                        next_cache = (k, v)
                else:
                    next_cache = (k, v)

            if self.o_gate_proj is not None:
                # Identity-Init per-head scalar output gate: 2 * sigmoid(h @ Wg); at Wg=0, 2*sigmoid(0) == 1.0 exactly!
                if self._gate_override_mode == "ones":
                    pass  # g_head == 1.0 identically (ablation: remove learned gate at inference)
                elif self._gate_override_mode == "static":
                    assert self._gate_static_by_loop is not None and loop_idx in self._gate_static_by_loop, (
                        f"Missing static gate mean for loop_idx={loop_idx} (never silently fall back to 1.0!)"
                    )
                    g_vec = self._gate_static_by_loop[loop_idx]
                    attn = attn * g_vec.to(device=attn.device, dtype=attn.dtype).view(1, self.num_heads, 1, 1)
                else:
                    g_val = 2.0 * torch.sigmoid(self.o_gate_proj(h))  # [B, T, H]
                    if self._gate_recorder is not None:
                        # Record BOTH unweighted sum(g) AND Astra idea_010 activation-weighted sum(g*||a||^2) / sum(||a||^2)
                        g_bht = g_val.detach().float().transpose(1, 2)  # [B, H, T]
                        a_sq = attn.detach().float().pow(2).sum(dim=-1)  # [B, H, T]
                        rec = self._gate_recorder.get(loop_idx)
                        g_sum = g_bht.sum(dim=(0, 2)).cpu()
                        n_tok = float(g_bht.shape[0] * g_bht.shape[2])
                        gw_sum = (g_bht * a_sq).sum(dim=(0, 2)).cpu()
                        w_sum = a_sq.sum(dim=(0, 2)).cpu()
                        if rec is None:
                            self._gate_recorder[loop_idx] = [g_sum, n_tok, gw_sum, w_sum]
                        else:
                            rec[0] = rec[0] + g_sum
                            rec[1] = rec[1] + n_tok
                            rec[2] = rec[2] + gw_sum
                            rec[3] = rec[3] + w_sum
                    g_head = g_val.transpose(1, 2).unsqueeze(-1).to(attn.dtype)
                    attn = attn * g_head

            x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim))

        s2 = self.loop_film_mlp[loop_idx] if (self.loop_film_mlp is not None and loop_idx >= 0) else None
        h2 = self.norm2(x, scale_mod=s2)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

        aux_loss: torch.Tensor | None = None
        if delta_module is not None:
            delta_out, aux_loss = delta_module(h2, loop_idx=loop_idx, domain_targets=domain_targets)
            x = x + mlp_out + delta_out
        else:
            x = x + mlp_out

        if attn_film_aux is not None:
            aux_loss = attn_film_aux if aux_loss is None else (aux_loss + attn_film_aux)

        return x, v_raw, next_cache, aux_loss


class CrowdV17Anchor(nn.Module):
    """Pure-PyTorch Crowd-v1.7 model with exact 1B parameter parity & split safetensors loading."""

    def __init__(self, config: CrowdV17Config):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.entry_blocks = nn.ModuleList(
            [
                CrowdV17Block(config, is_core=False, accept_value_residual=(i > 0), use_deltanet=False)
                for i in range(config.num_entry_layers)
            ]
        )
        core_gqa_set = set(int(idx) for idx in config.core_gqa_layers) if config.core_gqa_layers is not None else None
        extra_ch = list(config.core_ffn_extra_channels) if config.core_ffn_extra_channels is not None else None
        self.core_blocks = nn.ModuleList(
            [
                CrowdV17Block(
                    config,
                    is_core=True,
                    accept_value_residual=True,
                    use_deltanet=(
                        config.use_deltanet
                        and (
                            ((i + 1) not in core_gqa_set)
                            if core_gqa_set is not None
                            else ((i + 1) % max(1, config.deltanet_full_every) != 0)
                        )
                    ),
                    ffn_intermediate_override=(
                        (config.intermediate_size + int(extra_ch[i]))
                        if (extra_ch is not None and i < len(extra_ch))
                        else None
                    ),
                )
                for i in range(config.num_core_layers)
            ]
        )
        self.exit_blocks = nn.ModuleList(
            [
                CrowdV17Block(config, is_core=False, accept_value_residual=True, use_deltanet=False)
                for _ in range(config.num_exit_layers)
            ]
        )
        self.loop_cond = LoopConditioner(config.max_loops, config.hidden_size, eps=config.rms_norm_eps)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_head = ExitMTPHead(config.hidden_size, eps=config.rms_norm_eps) if config.mtp_weight > 0.0 else None
        self.engram = (
            CompactEngramTable(config.engram_buckets, config.engram_dim, config.hidden_size, eps=config.rms_norm_eps)
            if config.engram_buckets > 0
            else None
        )

        self._rope_len = 0
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

        self._init_all_weights()
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_all_weights(self) -> None:
        std = float(self.config.initializer_range)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        res_scale = 1.0 / math.sqrt(2.0 * max(1, self.config.effective_layers))
        with torch.no_grad():
            for blk in list(self.entry_blocks) + list(self.core_blocks) + list(self.exit_blocks):
                if blk.o_proj is not None:
                    blk.o_proj.weight.mul_(res_scale)
                    if blk.o_gate_proj is not None:
                        nn.init.zeros_(blk.o_gate_proj.weight)
                elif blk.deltanet is not None:
                    blk.deltanet.proj.weight.mul_(res_scale)
                    nn.init.constant_(blk.deltanet.alpha_proj.bias, 2.8)
                    nn.init.constant_(blk.deltanet.beta_proj.bias, -1.6)
                blk.down_proj.weight.mul_(res_scale)
                if blk.loop_film_attn is not None:
                    nn.init.zeros_(blk.loop_film_attn)
                if blk.loop_film_mlp is not None:
                    nn.init.zeros_(blk.loop_film_mlp)
            self.loop_cond.reset_parameters()
            if self.engram is not None:
                self.engram.reset_parameters()

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def set_engram_cpu_offload(self, enabled: bool) -> None:
        if self.engram is not None:
            self.engram.set_cpu_offload(enabled)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(seq_len, int(self.config.native_context_length))
        if self._rope_cos is None or self._rope_len < need or self._rope_cos.device != device:
            cos, sin = build_rope_tables(need, self.config.head_dim, base=self.config.rope_theta, device=device)
            self._rope_cos = cos
            self._rope_sin = sin
            self._rope_len = need
        return self._rope_cos, self._rope_sin

    def _run_block(
        self,
        blk: CrowdV17Block,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int,
        loop_idx: int,
        v0: torch.Tensor | None,
        return_v: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
        deltanet_state: torch.Tensor | None,
        use_cache: bool,
        delta_module: nn.Module | None = None,
        attn_film_module: nn.Module | None = None,
        domain_targets: torch.Tensor | None = None,
        window_size: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any, torch.Tensor | None]:
        if self.gradient_checkpointing and self.training and not use_cache and not return_v:
            # Checkpoint only when grads can flow through x or an attached trainable module
            delta_trainable = delta_module is not None and any(p.requires_grad for p in delta_module.parameters())
            film_trainable = attn_film_module is not None and any(p.requires_grad for p in attn_film_module.parameters())
            blk_trainable = any(p.requires_grad for p in blk.parameters())
            if x.requires_grad or blk_trainable or delta_trainable or film_trainable:
                has_aux = [False]

                def _fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    out, _, _, aux = blk(
                        inp,
                        cos,
                        sin,
                        pos_offset=pos_offset,
                        loop_idx=loop_idx,
                        v0=v0,
                        return_v=False,
                        use_cache=False,
                        delta_module=delta_module,
                        attn_film_module=attn_film_module,
                        domain_targets=domain_targets,
                        window_size=window_size,
                    )
                    if aux is not None:
                        has_aux[0] = True
                        return out, aux
                    return out, torch.zeros((), device=inp.device, dtype=torch.float32)

                out_ckpt, aux_ckpt = checkpoint(_fn, x, use_reentrant=False)
                return out_ckpt, None, None, (aux_ckpt if has_aux[0] else None)
        return blk(
            x,
            cos,
            sin,
            pos_offset=pos_offset,
            loop_idx=loop_idx,
            v0=v0,
            return_v=return_v,
            kv_cache=kv_cache,
            deltanet_state=deltanet_state,
            use_cache=use_cache,
            delta_module=delta_module,
            attn_film_module=attn_film_module,
            domain_targets=domain_targets,
            window_size=window_size,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        past_key_values: CrowdV17Cache | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        run_mtp: bool | None = None,
        return_logits: bool = True,
        last_token_logits_only: bool = False,
        delta_banks: nn.ModuleDict | dict[str, nn.Module] | None = None,
        attn_film_banks: nn.ModuleDict | dict[str, nn.Module] | None = None,
        domain_engram: nn.Module | None = None,
        domain_targets: torch.Tensor | None = None,
    ) -> CrowdV17Output:
        b, t = input_ids.shape
        device = input_ids.device

        cache = past_key_values if isinstance(past_key_values, CrowdV17Cache) else None
        if use_cache and cache is None:
            cache = CrowdV17Cache()
        pos_offset = cache.seen_tokens if cache is not None else 0

        cos, sin = self._get_rope(pos_offset + t, device)
        x = self.embed_tokens(input_ids)
        v0: torch.Tensor | None = None
        aux_losses: list[torch.Tensor] = []

        engram_after_idx = max(0, min(len(self.entry_blocks) - 1, int(self.config.engram_layer) - 1))
        for idx, blk in enumerate(self.entry_blocks):
            kv_in = cache.entry_kv.get(idx) if cache is not None else None
            dm = delta_banks[f"entry_{idx}"] if (delta_banks is not None and f"entry_{idx}" in delta_banks) else None
            fm = attn_film_banks[f"entry_{idx}"] if (attn_film_banks is not None and f"entry_{idx}" in attn_film_banks) else None
            x, v_out, kv_next, aux = self._run_block(
                blk, x, cos, sin, pos_offset, -1, v0, (idx == 0 and self.config.use_value_residual),
                kv_in, None, use_cache, delta_module=dm, attn_film_module=fm, domain_targets=domain_targets,
            )
            if aux is not None:
                aux_losses.append(aux)
            if idx == 0 and v_out is not None:
                v0 = v_out
            if use_cache and cache is not None:
                cache.entry_kv[idx] = kv_next
            if idx == engram_after_idx:
                prev_toks = cache.engram_prev_tokens if cache is not None else None
                if self.engram is not None:
                    eng_res, next_prev = self.engram(input_ids, x.dtype, prev_tokens=prev_toks)
                    x = x + eng_res
                    if use_cache and cache is not None:
                        cache.engram_prev_tokens = next_prev
                if domain_engram is not None:
                    dom_eng, dom_eng_aux = domain_engram(
                        input_ids, x, prev_tokens=prev_toks, domain_targets=domain_targets
                    )
                    x = x + dom_eng
                    if dom_eng_aux is not None:
                        aux_losses.append(dom_eng_aux)

        loops = int(self.config.num_loops if num_loops is None else num_loops)
        loops = max(1, min(loops, int(self.config.max_loops)))
        x_entry = x
        for lp in range(loops):
            alpha = torch.sigmoid(self.loop_cond.loop_alpha[lp]).to(x.dtype)
            if lp > 0:
                x = self.loop_cond.loop_norm(alpha * x + (1.0 - alpha) * x_entry)
            x = x + self.loop_cond.loop_emb[lp].to(x.dtype)
            win_cfg = self.config.core_gqa_window_by_loop
            core_win = int(win_cfg[lp]) if (win_cfg is not None and lp < len(win_cfg)) else 0
            for ci, blk in enumerate(self.core_blocks):
                key = (lp, ci)
                kv_in = cache.core_kv.get(key) if (cache is not None and not blk.use_deltanet) else None
                dn_in = cache.core_deltanet.get(key) if (cache is not None and blk.use_deltanet) else None
                dm = delta_banks[f"core_{ci}"] if (delta_banks is not None and f"core_{ci}" in delta_banks) else None
                fm = attn_film_banks[f"core_{ci}"] if (attn_film_banks is not None and f"core_{ci}" in attn_film_banks) else None
                x, _, next_st, aux = self._run_block(
                    blk, x, cos, sin, pos_offset, lp, v0, False,
                    kv_in, dn_in, use_cache, delta_module=dm, attn_film_module=fm, domain_targets=domain_targets,
                    window_size=(0 if blk.use_deltanet else core_win),
                )
                if aux is not None:
                    aux_losses.append(aux)
                if use_cache and cache is not None:
                    if blk.use_deltanet:
                        cache.core_deltanet[key] = next_st
                    else:
                        cache.core_kv[key] = next_st

        for idx, blk in enumerate(self.exit_blocks):
            kv_in = cache.exit_kv.get(idx) if cache is not None else None
            dm = delta_banks[f"exit_{idx}"] if (delta_banks is not None and f"exit_{idx}" in delta_banks) else None
            fm = attn_film_banks[f"exit_{idx}"] if (attn_film_banks is not None and f"exit_{idx}" in attn_film_banks) else None
            x, _, kv_next, aux = self._run_block(
                blk, x, cos, sin, pos_offset, -1, v0, False,
                kv_in, None, use_cache, delta_module=dm, attn_film_module=fm, domain_targets=domain_targets,
            )
            if aux is not None:
                aux_losses.append(aux)
            if use_cache and cache is not None:
                cache.exit_kv[idx] = kv_next

        if use_cache and cache is not None:
            cache.seen_tokens = pos_offset + t

        h_final = self.norm(x)
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        use_train_aux = self.training if run_mtp is None else bool(run_mtp)
        z_w = float(self.config.z_loss_weight) if (self.training and labels is not None) else 0.0

        if labels is not None:
            shift_h = h_final[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if return_logits:
                logits = self.lm_head(h_final)
                shift_logits = logits[:, :-1, :].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                if z_w > 0.0:
                    valid = (shift_labels != -100).float()
                    z = shift_logits.float().logsumexp(dim=-1).pow(2)
                    loss = loss + z_w * (z * valid).sum() / valid.sum().clamp_min(1.0)
            else:
                loss = chunked_cross_entropy(
                    shift_h,
                    self.lm_head.weight,
                    shift_labels,
                    z_weight=z_w,
                    chunk_tokens=int(self.config.chunked_ce_tokens),
                    use_checkpoint=self.training,
                )

            if use_train_aux and self.mtp_head is not None and self.config.mtp_weight > 0.0 and t > 2:
                h_mtp = h_final[:, :-2, :]
                next_tok_emb = self.embed_tokens(input_ids[:, 1:-1])
                mtp_hidden = self.mtp_head(h_mtp, next_tok_emb)
                mtp_targets = labels[:, 2:].contiguous()
                mtp_loss = chunked_cross_entropy(
                    mtp_hidden,
                    self.lm_head.weight,
                    mtp_targets,
                    z_weight=0.0,
                    chunk_tokens=int(self.config.chunked_ce_tokens),
                    use_checkpoint=self.training,
                )
                loss = loss + float(self.config.mtp_weight) * mtp_loss
        elif return_logits:
            if last_token_logits_only:
                logits = self.lm_head(h_final[:, -1:, :])
            else:
                logits = self.lm_head(h_final)

        router_aux = torch.stack(aux_losses).mean() if aux_losses else None
        return CrowdV17Output(
            loss=loss,
            logits=logits,
            past_key_values=cache if use_cache else None,
            router_aux_loss=router_aux,
        )

    def core_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        seen: set[int] = set()
        out: list[tuple[str, nn.Parameter]] = []
        for name, p in self.named_parameters():
            if name == "engram.table.weight" or id(p) in seen:
                continue
            seen.add(id(p))
            out.append((name, p))
        return out

    def param_breakdown(self) -> dict[str, int]:
        core_total = sum(p.numel() for _, p in self.core_named_parameters())
        emb_total = self.embed_tokens.weight.numel()
        engram_tbl = self.engram.table.weight.numel() if self.engram is not None else 0
        return {
            "embedding": int(emb_total),
            "core_non_embedding": int(core_total - emb_total),
            "core_total": int(core_total),
            "engram_table": int(engram_tbl),
            "grand_total": int(core_total + engram_tbl),
            "physical_layers": int(self.config.physical_layers),
            "effective_layers": int(self.config.effective_layers),
        }

    def load_split_safetensors(
        self,
        model_path: str | Path,
        engram_path: str | Path | None = None,
        strict_core: bool = True,
    ) -> dict[str, list[str]]:
        """Loads CrowdGPT's split `model_bf16.safetensors` (+ optional `engram_bf16.safetensors`).

        Supports BOTH:
          1. CrowdGPT production flat-vector format (`{"weights": 1D tensor}` in `core_named_parameters()` order)
          2. Standard Hugging Face named-tensor state_dict format.
        """
        from safetensors.torch import load_file

        core_sd = load_file(str(model_path), device="cpu")
        missing_core: list[str] = []
        unexpected: list[str] = []

        if list(core_sd.keys()) == ["weights"] and core_sd["weights"].ndim == 1:
            flat = core_sd["weights"]
            params = self.core_named_parameters()
            expected_n = sum(p.numel() for _, p in params)
            if flat.numel() != expected_n:
                raise RuntimeError(f"Flat core tensor length {flat.numel():,} != expected {expected_n:,}")
            offset = 0
            with torch.no_grad():
                for _, p in params:
                    n = p.numel()
                    p.copy_(flat[offset : offset + n].view_as(p).to(dtype=p.dtype))
                    offset += n
        else:
            if self.config.tie_word_embeddings and "lm_head.weight" not in core_sd and "embed_tokens.weight" in core_sd:
                core_sd["lm_head.weight"] = core_sd["embed_tokens.weight"]
            missing, unexpected = self.load_state_dict(core_sd, strict=False)
            missing_core = [k for k in missing if k != "engram.table.weight"]
            if strict_core and (missing_core or unexpected):
                raise RuntimeError(f"Split core load mismatch: missing={missing_core}, unexpected={unexpected}")

        if engram_path is not None and Path(engram_path).exists() and self.engram is not None:
            eng_sd = load_file(str(engram_path), device="cpu")
            if "engram.table.weight" in eng_sd:
                tbl = eng_sd["engram.table.weight"]
            elif "table.weight" in eng_sd:
                tbl = eng_sd["table.weight"]
            elif len(eng_sd) == 1:
                tbl = next(iter(eng_sd.values()))
            else:
                raise RuntimeError(f"Could not locate Engram table tensor in {engram_path}: keys={list(eng_sd.keys())}")
            with torch.no_grad():
                self.engram.table.weight.copy_(tbl.view_as(self.engram.table.weight).to(dtype=self.engram.table.weight.dtype))

        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        return {"missing": missing_core, "unexpected": unexpected}
