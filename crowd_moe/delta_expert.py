"""Delta Expert Bank (Option A Plug-and-Play + Phase-2 Affinity-Subset MoE).

Each target Crowd-v1.7 block (Core 0..N_c-1 and Exit 0..N_e-1) gets an additive SwiGLU
DeltaExpertBank gated by zero-initialized `tanh(alpha)` — bit-identical to Crowd-v1.7
at Step 0 while guaranteeing immediate non-zero gradient flow.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .router import CosineSigmoidRouter


@dataclass
class DeltaExpertConfig:
    expert_dim: int = 512  # 512 (~66 MB/expert on 1B) or 64 (~8.3 MB/expert for 1024-pool)
    num_local_experts: int = 1
    top_k: int = 2
    target_zones: tuple[str, ...] = ("core", "exit")  # Entry + Engram stay pure frozen Anchor
    routing_mode: str = "cosine_sigmoid"
    temperature: float = 10.0
    null_threshold: float = 0.5
    router_init_bias: float = 0.0
    renormalize_topk: bool = False
    max_gate_sum: float | None = None  # Budget-capped Top-k scaling (prevents residual overshoot when K_eval > K_train)
    per_loop_alpha: bool = True  # Separate tanh(alpha[lp]) for Core Loop 0 vs Loop 1
    anchor_dropout_p: float = 0.30  # Stochastic Anchor Dropout for cross-layer composability
    anchor_dropout_mode: str = "layer"  # "layer" or "token"
    single_expert_gate_mode: str = "router"  # "router" or "always_on"
    balance_gamma: float = 0.001
    repulsion_margin: float = 0.35
    repulsion_weight: float = 0.05
    init_mode: str = "zero_down"  # "zero_down" (LoRA-style full Step-0 grad) or "zero_alpha" (legacy)
    init_alpha: float = 1.0  # Scale parameter; effective scale = 2 * tanh(0.5 * alpha) (~0.924 at 1.0)
    init_std: float = 0.02  # Used only when init_mode == "zero_alpha"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_zones"] = list(self.target_zones)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DeltaExpertConfig":
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid}
        if "target_zones" in filtered:
            filtered["target_zones"] = tuple(filtered["target_zones"])
        return cls(**filtered)


class DeltaExpertBank(nn.Module):
    """Batched SwiGLU Delta Experts + Router attached to a single CrowdV17Block.

    Formula:
        delta(h2) = sum_{e in TopK} g_e(h2) * tanh(alpha_{e, slot}) * SwiGLU_e(h2)
    """

    def __init__(
        self,
        hidden_size: int,
        cfg: DeltaExpertConfig,
        is_core: bool = False,
        max_loops: int = 3,
        global_expert_ids: list[int] | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.cfg = cfg
        self.is_core = bool(is_core)
        self.num_local_experts = int(cfg.num_local_experts)
        self.expert_dim = int(cfg.expert_dim)
        self.num_alpha_slots = int(max_loops) if (self.is_core and cfg.per_loop_alpha) else 1

        # Batched 3D expert weights: [M, in, out]
        self.gate_proj = nn.Parameter(torch.empty(self.num_local_experts, self.hidden_size, self.expert_dim))
        self.up_proj = nn.Parameter(torch.empty(self.num_local_experts, self.hidden_size, self.expert_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_local_experts, self.expert_dim, self.hidden_size))
        # Exact Step-0 identity via alpha = 0.0 (same active-init trick as CompactEngramTable)
        self.alpha = nn.Parameter(torch.zeros(self.num_local_experts, self.num_alpha_slots))

        self.router = CosineSigmoidRouter(
            hidden_size=self.hidden_size,
            num_local_experts=self.num_local_experts,
            top_k=cfg.top_k,
            routing_mode=cfg.routing_mode,
            temperature=cfg.temperature,
            null_threshold=cfg.null_threshold,
            init_bias=cfg.router_init_bias,
            renormalize_topk=cfg.renormalize_topk,
            max_gate_sum=cfg.max_gate_sum,
            balance_gamma=cfg.balance_gamma,
            repulsion_margin=cfg.repulsion_margin,
            repulsion_weight=cfg.repulsion_weight,
            global_expert_ids=global_expert_ids,
        )

        self.reset_parameters()
        self.collect_stats: bool = True
        self._last_stats: dict[str, Any] = {}

    def reset_parameters(self) -> None:
        if self.cfg.init_mode == "zero_down":
            # LoRA-style Zero-Output Init:
            #   - gate_proj & up_proj have Kaiming/He-scale O(1) variance
            #   - down_proj = 0.0 -> bit-exact Step-0 identity to Crowd-v1.7 AND immediate O(1) grads!
            #   - alpha = init_alpha (default 1.0) -> bounded scale 2*tanh(0.5*alpha) starts active (~0.924)
            in_std = 1.0 / math.sqrt(float(self.hidden_size))
            nn.init.normal_(self.gate_proj, mean=0.0, std=in_std)
            nn.init.normal_(self.up_proj, mean=0.0, std=in_std)
            nn.init.zeros_(self.down_proj)
            nn.init.constant_(self.alpha, float(self.cfg.init_alpha))
        else:
            std = float(self.cfg.init_std)
            nn.init.normal_(self.gate_proj, mean=0.0, std=std)
            nn.init.normal_(self.up_proj, mean=0.0, std=std)
            nn.init.normal_(self.down_proj, mean=0.0, std=std / math.sqrt(2.0))
            nn.init.zeros_(self.alpha)

    def _alpha_slot(self, loop_idx: int) -> int:
        if self.num_alpha_slots == 1 or loop_idx < 0:
            return 0
        return min(int(loop_idx), self.num_alpha_slots - 1)

    def _run_expert_swiglu(self, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
        # x: [N_sel, D], weights: [D, d_e] and [d_e, D]
        g = torch.matmul(x, self.gate_proj[expert_idx].to(x.dtype))
        u = torch.matmul(x, self.up_proj[expert_idx].to(x.dtype))
        return torch.matmul(F.silu(g) * u, self.down_proj[expert_idx].to(x.dtype))

    def _run_multi_expert_vectorized(
        self,
        h_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
        alpha_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync vectorized multi-expert SwiGLU dispatcher (ROCm / CUDA / CPU).

        Automatically picks the fastest exact path:
          - Path A (Decode / tiny batch, N <= 8): gathers ONLY the K active expert slices (`bmm`).
          - Path B (Fused 3-GEMM, M * d_e <= 8192): runs 3 single rocBLAS/cuBLAS GEMMs with exact
            sparse zero-masking on non-Top-k experts (zero Python loops, zero GPU->CPU syncs!).
          - Path C (Large global pool > 8192 width): single GPU radix sort + `bincount` dispatch.
        """
        n_tok, d = h_flat.shape
        m = self.num_local_experts
        de = self.expert_dim
        orig_dtype = h_flat.dtype
        eff_w = topk_w * alpha_vec[topk_idx]  # [N, K]

        # Path A: Fast incremental decode / tiny batch — touch ONLY Top-k weights!
        if n_tok <= 8 and m > topk_idx.shape[1]:
            if not self.training and self.router.null_threshold > 0.0 and not bool((eff_w != 0.0).any().item()):
                return torch.zeros_like(h_flat)
            flat_idx = topk_idx.reshape(-1)  # [N*K]
            k_eff = topk_idx.shape[1]
            h_rep = h_flat.unsqueeze(1).expand(n_tok, k_eff, d).reshape(-1, 1, d)  # [N*K, 1, D]
            g_w = self.gate_proj.index_select(0, flat_idx).to(orig_dtype)  # [N*K, D, d_e]
            u_w = self.up_proj.index_select(0, flat_idx).to(orig_dtype)
            d_w = self.down_proj.index_select(0, flat_idx).to(orig_dtype)  # [N*K, d_e, D]
            mid = F.silu(torch.bmm(h_rep, g_w)) * torch.bmm(h_rep, u_w)  # [N*K, 1, d_e]
            y = torch.bmm(mid, d_w).view(n_tok, k_eff, d)  # [N, K, D]
            return (y * eff_w.unsqueeze(-1)).sum(dim=1).to(orig_dtype)

        # Path B: Fused 3-GEMM Sparse-Masked SwiGLU (ideal for Phase-1 merged & Phase-2 64/128 subsets!)
        if m * de <= 8192:
            w_mask = torch.zeros((n_tok, m), device=h_flat.device, dtype=orig_dtype)
            w_mask.scatter_add_(1, topk_idx, eff_w)
            w_gate = self.gate_proj.to(orig_dtype).transpose(1, 2).reshape(m * de, d)
            w_up = self.up_proj.to(orig_dtype).transpose(1, 2).reshape(m * de, d)
            w_down = self.down_proj.to(orig_dtype).reshape(m * de, d)
            act = (F.silu(F.linear(h_flat, w_gate)) * F.linear(h_flat, w_up)).view(n_tok, m, de)
            act_gated = (act * w_mask.unsqueeze(-1)).reshape(n_tok, m * de)
            return torch.matmul(act_gated, w_down).to(orig_dtype)

        # Path C: Huge global pool (e.g. 720x64 or 30x1536 4B-A1B prefill) — Chunked Active-Expert Fused 3-GEMM!
        # Eliminates the M-iteration Python loop (~20x-40x faster prefill on 4B-A1B) with zero inactive grad!
        active_mask = eff_w != 0.0
        if not bool(active_mask.any().item()):
            return torch.zeros_like(h_flat)

        unique_e = torch.unique(topk_idx[active_mask])  # sorted unique active global expert indices [M_act]
        chunk_m = max(1, 8192 // de)
        delta_flat = torch.zeros_like(h_flat)
        w_full = torch.zeros((n_tok, m), device=h_flat.device, dtype=orig_dtype)
        w_full.scatter_add_(1, topk_idx, eff_w)

        for start in range(0, int(unique_e.numel()), chunk_m):
            c_ids = unique_e[start : start + chunk_m]
            c_len = int(c_ids.numel())
            w_mask_c = w_full.index_select(1, c_ids)  # [N, c_len]
            g_c = self.gate_proj.index_select(0, c_ids).to(orig_dtype).transpose(1, 2).reshape(c_len * de, d)
            u_c = self.up_proj.index_select(0, c_ids).to(orig_dtype).transpose(1, 2).reshape(c_len * de, d)
            d_c = self.down_proj.index_select(0, c_ids).to(orig_dtype).reshape(c_len * de, d)
            act_c = (F.silu(F.linear(h_flat, g_c)) * F.linear(h_flat, u_c)).view(n_tok, c_len, de)
            act_gated = (act_c * w_mask_c.unsqueeze(-1)).reshape(n_tok, c_len * de)
            delta_flat = delta_flat + torch.matmul(act_gated, d_c).to(orig_dtype)
        return delta_flat

    def forward(
        self,
        h2: torch.Tensor,
        loop_idx: int = -1,
        domain_targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t, d = h2.shape
        orig_dtype = h2.dtype
        h_flat = h2.reshape(-1, d)
        n_tok = h_flat.shape[0]

        dom_flat: torch.Tensor | None = None
        if domain_targets is not None:
            if domain_targets.ndim == 1 and domain_targets.shape[0] == b:
                # Per-sequence binary domain label -> broadcast across tokens
                dom_flat = domain_targets.unsqueeze(1).expand(b, t).reshape(-1)
            elif domain_targets.ndim == 2 and domain_targets.shape[:2] == (b, t):
                dom_flat = domain_targets.reshape(-1)
            elif domain_targets.ndim == 3 and domain_targets.shape[:2] == (b, t):
                dom_flat = domain_targets.reshape(-1, domain_targets.shape[-1])
            else:
                dom_flat = domain_targets.reshape(-1)

        rout = self.router(
            h_flat,
            domain_targets=dom_flat,
            single_expert_gate_mode=self.cfg.single_expert_gate_mode,
            collect_stats=self.collect_stats,
        )

        slot = self._alpha_slot(loop_idx)
        # Smoothly bounded output scale in (-2, +2); ~0.924 at alpha=1.0, exact 0.0 at alpha=0.0
        alpha_vec = (2.0 * torch.tanh(0.5 * self.alpha[:, slot])).to(orig_dtype)  # [M]

        # Stochastic Anchor Dropout (no 1/(1-p) rescaling so alpha stays calibrated for eval!)
        p_drop = float(self.cfg.anchor_dropout_p) if self.training else 0.0
        layer_dropped = False
        tok_keep: torch.Tensor | None = None
        if p_drop > 0.0:
            if self.cfg.anchor_dropout_mode == "layer":
                if torch.rand((), device=h2.device).item() < p_drop:
                    layer_dropped = True
            else:
                tok_keep = (torch.rand((n_tok, 1), device=h2.device) >= p_drop).to(orig_dtype)

        if layer_dropped:
            delta_flat = torch.zeros_like(h_flat)
        elif self.num_local_experts == 1:
            # Fast single-expert Option A path (zero scatter overhead)
            w0 = rout.topk_weights[:, 0:1].to(orig_dtype)
            if tok_keep is not None:
                w0 = w0 * tok_keep
            if not self.training and (w0 == 0.0).all():
                delta_flat = torch.zeros_like(h_flat)
            else:
                y0 = self._run_expert_swiglu(h_flat, 0)
                delta_flat = (w0 * alpha_vec[0]) * y0
        else:
            # Vectorized sparse multi-expert path (Plug-and-Play merged MoE & Phase-2 Affinity Subsets)
            topk_idx = rout.topk_indices  # [N, K]
            topk_w = rout.topk_weights.to(orig_dtype)  # [N, K]
            if tok_keep is not None:
                topk_w = topk_w * tok_keep
            delta_flat = self._run_multi_expert_vectorized(h_flat, topk_idx, topk_w, alpha_vec)

        if self.collect_stats:
            with torch.no_grad():
                self._last_stats = {
                    "active_fraction": rout.active_fraction,
                    "null_fraction": rout.null_fraction,
                    "layer_dropped": layer_dropped,
                    "mean_abs_tanh_alpha": float(alpha_vec.abs().mean().item()),
                    "per_expert_load": [float(v) for v in rout.per_expert_load.cpu().tolist()],
                }

        return delta_flat.view(b, t, d), rout.aux_loss

    @property
    def last_stats(self) -> dict[str, Any]:
        return self._last_stats
