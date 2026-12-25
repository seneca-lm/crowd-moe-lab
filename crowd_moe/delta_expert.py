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
            balance_gamma=cfg.balance_gamma,
            repulsion_margin=cfg.repulsion_margin,
            repulsion_weight=cfg.repulsion_weight,
            global_expert_ids=global_expert_ids,
        )

        self.reset_parameters()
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
            # Sparse multi-expert path (Plug-and-Play merged MoE & Phase-2 Affinity Subsets)
            delta_flat = torch.zeros_like(h_flat)
            topk_idx = rout.topk_indices  # [N, K]
            topk_w = rout.topk_weights.to(orig_dtype)  # [N, K]
            if tok_keep is not None:
                topk_w = topk_w * tok_keep

            for e in range(self.num_local_experts):
                sel = (topk_idx == e) & (topk_w > 0.0)
                if not sel.any():
                    continue
                tok_pos, k_pos = torch.nonzero(sel, as_tuple=True)
                w_e = topk_w[tok_pos, k_pos].unsqueeze(-1) * alpha_vec[e]
                y_e = self._run_expert_swiglu(h_flat[tok_pos], e)
                delta_flat.index_add_(0, tok_pos, (y_e * w_e).to(orig_dtype))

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
