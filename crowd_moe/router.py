"""Zero-Coordination & Affinity-Subset Router for Crowd-v1.7 Delta MoE.

Supports:
  1. `cosine_sigmoid` (Default — Zero-Coord Plug-and-Play & Subset-Safe):
     Unit-normalized router keys `r_i` -> `logit_i = cos(h, r_i) * tau + bias_i`,
     `score_i = sigmoid(logit_i)`. Immune to masked-softmax logit-scale drift when
     combining asynchronously trained experts or unmasking a global 1024-expert pool.
  2. `masked_softmax` (Baseline for Phase-2 Drift Ablation).
  3. Null-Gate threshold (`null_threshold`): easy tokens stay Anchor-only (0 extra FLOPs).
  4. Optional Global Router Key Matrix (`global_keys`, ~44 MB total for 1024 experts x 14 blocks)
     to regularize local subset keys against non-downloaded experts.
  5. DeepSeek-V3 style auxiliary-loss-free bias load balancing inside local multi-expert subsets.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RoutingOutput:
    topk_indices: torch.Tensor  # [N, K] int64 local expert indices
    topk_weights: torch.Tensor  # [N, K] float32 gate weights (0.0 when below null_threshold)
    aux_loss: torch.Tensor | None
    active_fraction: float  # fraction of tokens activating >= 1 expert
    null_fraction: float  # fraction of tokens staying Anchor-only
    per_expert_load: torch.Tensor  # [M_local] fraction of tokens routed to each local expert


class CosineSigmoidRouter(nn.Module):
    """Per-block router supporting Option A (single/merged experts) and Phase 2 (affinity subsets)."""

    def __init__(
        self,
        hidden_size: int,
        num_local_experts: int,
        top_k: int = 2,
        routing_mode: str = "cosine_sigmoid",
        temperature: float = 10.0,
        null_threshold: float = 0.5,
        init_bias: float = 0.0,
        renormalize_topk: bool = False,
        max_gate_sum: float | None = None,
        balance_gamma: float = 0.001,
        repulsion_margin: float = 0.35,
        repulsion_weight: float = 0.05,
        global_expert_ids: list[int] | None = None,
    ):
        super().__init__()
        if routing_mode not in ("cosine_sigmoid", "masked_softmax"):
            raise ValueError(f"Unsupported routing_mode={routing_mode!r}")
        self.hidden_size = int(hidden_size)
        self.num_local_experts = int(num_local_experts)
        self.top_k = max(1, min(int(top_k), self.num_local_experts))
        self.routing_mode = routing_mode
        self.temperature = float(temperature)
        self.null_threshold = float(null_threshold)
        self.renormalize_topk = bool(renormalize_topk)
        self.max_gate_sum = float(max_gate_sum) if max_gate_sum is not None else None
        self.balance_gamma = float(balance_gamma)
        self.repulsion_margin = float(repulsion_margin)
        self.repulsion_weight = float(repulsion_weight)
        self.multi_label_pos_weight: float | None = None

        # Unit-normalized during forward so logit scale is strictly bounded in [-tau, +tau]
        self.keys = nn.Parameter(torch.empty(self.num_local_experts, self.hidden_size))
        self.bias = nn.Parameter(torch.full((self.num_local_experts,), float(init_bias)))
        nn.init.normal_(self.keys, mean=0.0, std=1.0 / (self.hidden_size ** 0.5))

        # DeepSeek-V3 auxiliary-loss-free selection bias (not added to output gate weights)
        self.register_buffer("load_bias", torch.zeros(self.num_local_experts, dtype=torch.float32))
        self.register_buffer("_accum_load", torch.zeros(self.num_local_experts, dtype=torch.float32), persistent=False)
        self._accum_steps: int = 0
        ids = list(range(self.num_local_experts)) if global_expert_ids is None else list(global_expert_ids)
        self.register_buffer("global_expert_ids", torch.tensor(ids, dtype=torch.long))

        # Optional frozen global key bank for Phase-2 subset-vs-global contrastive repulsion
        self.register_buffer("global_keys", None, persistent=False)

    def step_load_balance(self) -> None:
        """Applies accumulated DeepSeek-V3 bias update once per optimizer step (100% grad-checkpoint safe)."""
        if self._accum_steps <= 0 or self.num_local_experts <= 1 or self.balance_gamma <= 0.0:
            self._accum_load.zero_()
            self._accum_steps = 0
            return
        with torch.no_grad():
            mean_load = self._accum_load / float(self._accum_steps)
            target_load = float(min(self.top_k, self.num_local_experts)) / float(self.num_local_experts)
            delta_b = self.balance_gamma * torch.sign(target_load - mean_load)
            self.load_bias.add_(delta_b).clamp_(-2.0, 2.0)
            self._accum_load.zero_()
            self._accum_steps = 0

    def set_global_keys(self, global_keys: torch.Tensor | None) -> None:
        """Attaches the full global router matrix `[N_global, D]` (kept frozen for repulsion checks)."""
        if global_keys is None:
            self.global_keys = None
        else:
            self.global_keys = global_keys.detach().to(device=self.keys.device, dtype=torch.float32)

    def forward(
        self,
        h_flat: torch.Tensor,
        domain_targets: torch.Tensor | None = None,
        single_expert_gate_mode: str = "router",
        update_load_bias: bool = True,
        collect_stats: bool = True,
    ) -> RoutingOutput:
        """Routes flattened normalized tokens `[N, D]` to local experts `[0..M-1]`."""
        n_tok = h_flat.shape[0]
        h_norm = F.normalize(h_flat.float(), p=2, dim=-1, eps=1e-6)
        k_norm = F.normalize(self.keys.float(), p=2, dim=-1, eps=1e-6)
        cos_sim = torch.matmul(h_norm, k_norm.transpose(0, 1))  # [N, M]
        logits = cos_sim * self.temperature + self.bias.float().unsqueeze(0)

        aux_losses: list[torch.Tensor] = []

        # 1. Supervised contrastive domain routing loss (Option A 80/20 & Phase-2 Affinity Subsets)
        if domain_targets is not None:
            # domain_targets: [N] binary in {0.0, 1.0} (1 = target domain/cluster, 0 = general replay)
            tgt = domain_targets.float().to(logits.device)
            if tgt.ndim == 1 and self.num_local_experts == 1:
                bce = F.binary_cross_entropy_with_logits(logits, tgt.unsqueeze(-1))
                aux_losses.append(bce)
            elif tgt.ndim == 1 and self.num_local_experts > 1:
                # For multi-expert affinity subsets:
                #   - Replay tokens (tgt=0): suppress ALL local experts (clean Null-Gate on general text)
                #   - Domain tokens (tgt=1): activate ONLY Top-k chosen experts per token so experts
                #     specialize on distinct sub-patterns instead of collapsing into clones!
                k_sup = min(self.top_k, self.num_local_experts)
                sel_for_sup = logits + self.load_bias.unsqueeze(0)
                _, sup_idx = torch.topk(sel_for_sup, k=k_sup, dim=-1)
                topk_logits = torch.gather(logits, dim=-1, index=sup_idx)

                pos_mask = tgt > 0.5
                neg_mask = ~pos_mask
                n_pos = int(pos_mask.sum().item())
                n_neg = int(neg_mask.sum().item())
                n_tot = max(1, n_pos + n_neg)
                weighted_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
                if n_pos > 0:
                    pos_bce = F.binary_cross_entropy_with_logits(
                        topk_logits[pos_mask], torch.ones_like(topk_logits[pos_mask])
                    )
                    weighted_loss = weighted_loss + (float(n_pos) / float(n_tot)) * pos_bce
                if n_neg > 0:
                    # Suppress ONLY top-k hardest-negative logits weighted by true replay fraction (20%),
                    # preserving exact 4:1 pos/neg balance so all Top-k slots fire on domain tokens!
                    neg_topk = torch.topk(logits[neg_mask], k=k_sup, dim=-1).values
                    neg_bce = F.binary_cross_entropy_with_logits(neg_topk, torch.zeros_like(neg_topk))
                    weighted_loss = weighted_loss + (float(n_neg) / float(n_tot)) * neg_bce
                if n_pos > 0 or n_neg > 0:
                    aux_losses.append(weighted_loss)
            else:
                pw = (
                    torch.full((logits.shape[-1],), float(self.multi_label_pos_weight), device=logits.device, dtype=torch.float32)
                    if self.multi_label_pos_weight is not None
                    else None
                )
                bce = F.binary_cross_entropy_with_logits(logits, tgt, pos_weight=pw)
                aux_losses.append(bce)

        # 2. Optional Phase-2 repulsion against non-local global keys (keeps global geometry clean!)
        if self.training and self.global_keys is not None and self.repulsion_weight > 0.0:
            gk_norm = F.normalize(self.global_keys.to(device=k_norm.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
            sim_mat = torch.matmul(k_norm, gk_norm.transpose(0, 1))  # [M_local, N_global]
            # Mask out self / local expert IDs
            local_mask = torch.zeros(gk_norm.shape[0], dtype=torch.bool, device=k_norm.device)
            valid_ids = self.global_expert_ids.clamp(0, gk_norm.shape[0] - 1)
            local_mask[valid_ids] = True
            non_local_sim = sim_mat[:, ~local_mask]
            if non_local_sim.numel() > 0:
                rep = F.relu(non_local_sim - self.repulsion_margin).pow(2).mean()
                aux_losses.append(self.repulsion_weight * rep)

        # 3. Compute routing weights + Top-k selection
        if self.routing_mode == "cosine_sigmoid":
            scores = torch.sigmoid(logits)  # [N, M] in (0, 1)
            if self.num_local_experts == 1 and single_expert_gate_mode == "always_on":
                topk_idx = torch.zeros((n_tok, 1), dtype=torch.long, device=h_flat.device)
                topk_w = torch.ones((n_tok, 1), dtype=torch.float32, device=h_flat.device)
            else:
                sel_scores = scores + self.load_bias.unsqueeze(0) if self.num_local_experts > 1 else scores
                k_eff = min(self.top_k, self.num_local_experts)
                _, topk_idx = torch.topk(sel_scores, k=k_eff, dim=-1)
                topk_w = torch.gather(scores, dim=-1, index=topk_idx)

                # Apply Null-Gate threshold during eval (or during multi-expert sparse routing)
                # During single-expert Option A training, keep smooth sigmoid gradient flow!
                apply_null = (not self.training) or (self.num_local_experts > 1)
                if apply_null and self.null_threshold > 0.0:
                    topk_w = torch.where(topk_w >= self.null_threshold, topk_w, torch.zeros_like(topk_w))

                if self.renormalize_topk and k_eff > 1:
                    denom = topk_w.sum(dim=-1, keepdim=True)
                    topk_w = torch.where(denom > 0.0, topk_w / denom.clamp_min(1e-6), topk_w)
                elif self.max_gate_sum is not None and self.max_gate_sum > 0.0 and k_eff > 1:
                    denom = topk_w.sum(dim=-1, keepdim=True)
                    cap_scale = torch.where(
                        denom > self.max_gate_sum,
                        self.max_gate_sum / denom.clamp_min(1e-6),
                        torch.ones_like(denom),
                    )
                    topk_w = topk_w * cap_scale
        else:
            # Masked Softmax baseline (explicitly included to ablate logit drift in Phase 2)
            probs = F.softmax(logits, dim=-1)
            sel_scores = probs + self.load_bias.unsqueeze(0) if self.num_local_experts > 1 else probs
            k_eff = min(self.top_k, self.num_local_experts)
            _, topk_idx = torch.topk(sel_scores, k=k_eff, dim=-1)
            topk_w = torch.gather(probs, dim=-1, index=topk_idx)
            if self.renormalize_topk and k_eff > 1:
                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # 4. Compute routing telemetry & accumulate DeepSeek-V3 bias load balance (zero-sync when collect_stats=False)
        need_load = self.training and update_load_bias and self.num_local_experts > 1 and self.balance_gamma > 0.0
        active_frac = 0.0
        null_frac = 0.0
        per_expert_load: torch.Tensor | None = None
        if collect_stats or need_load:
            with torch.no_grad():
                active_mask = topk_w > 0.0  # [N, K]
                counts = torch.zeros(self.num_local_experts, device=h_flat.device, dtype=torch.float32)
                if n_tok > 0:
                    counts.scatter_add_(0, topk_idx.reshape(-1), active_mask.float().reshape(-1))
                    per_expert_load = counts / float(n_tok)
                else:
                    per_expert_load = counts

                if collect_stats:
                    tok_active = active_mask.any(dim=-1)
                    active_frac = float(tok_active.float().mean().item()) if n_tok > 0 else 0.0
                    null_frac = 1.0 - active_frac

                if need_load:
                    # Record load stats without mutating `load_bias` mid-forward (preserves grad-checkpoint determinism!)
                    self._accum_load.add_(per_expert_load)
                    self._accum_steps += 1
        else:
            per_expert_load = torch.empty(0, device=h_flat.device, dtype=torch.float32)

        aux_loss = torch.stack(aux_losses).sum() if aux_losses else None
        return RoutingOutput(
            topk_indices=topk_idx,
            topk_weights=topk_w,
            aux_loss=aux_loss,
            active_fraction=active_frac,
            null_fraction=null_frac,
            per_expert_load=per_expert_load,
        )
