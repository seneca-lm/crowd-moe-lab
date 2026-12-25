"""High-level `CrowdV17DeltaMoE` wrapper combining a Frozen Crowd-v1.7 Anchor + DeltaExpertBanks."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .delta_expert import DeltaExpertBank, DeltaExpertConfig
from .v17_core import CrowdV17Anchor, CrowdV17Cache, CrowdV17Config, CrowdV17Output


class CrowdV17DeltaMoE(nn.Module):
    """Frozen Crowd-v1.7 Shared Anchor + Plug-and-Play / Affinity-Subset Delta Experts."""

    def __init__(
        self,
        anchor: CrowdV17Anchor,
        delta_config: DeltaExpertConfig | None = None,
        freeze_anchor: bool = True,
        global_expert_ids: list[int] | None = None,
        use_attn_film: bool = False,
        use_domain_engram: bool = False,
        domain_engram_buckets: int = 65537,
        domain_engram_dim: int = 256,
    ):
        super().__init__()
        self.anchor = anchor
        self.delta_config = delta_config or DeltaExpertConfig()
        self.freeze_anchor_flag = bool(freeze_anchor)

        if self.freeze_anchor_flag:
            self.freeze_anchor()

        self.delta_banks = nn.ModuleDict()
        self.attn_film_banks: nn.ModuleDict | None = nn.ModuleDict() if use_attn_film else None
        self.domain_engram: nn.Module | None = None
        if use_domain_engram:
            from .innovations import RoutedDomainEngram

            self.domain_engram = RoutedDomainEngram(
                hidden_size=self.anchor.config.hidden_size,
                buckets=domain_engram_buckets,
                engram_dim=domain_engram_dim,
                temperature=self.delta_config.temperature,
                null_threshold=self.delta_config.null_threshold,
                eps=self.anchor.config.rms_norm_eps,
            )

        cfg = self.anchor.config
        zones = set(self.delta_config.target_zones)

        if use_attn_film:
            from .innovations import RoutedAttnFiLM

        if "entry" in zones:
            for i in range(cfg.num_entry_layers):
                self.delta_banks[f"entry_{i}"] = DeltaExpertBank(
                    cfg.hidden_size, self.delta_config, is_core=False, max_loops=cfg.max_loops,
                    global_expert_ids=global_expert_ids,
                )
                if self.attn_film_banks is not None:
                    self.attn_film_banks[f"entry_{i}"] = RoutedAttnFiLM(
                        cfg.hidden_size, max_loops=cfg.max_loops, is_core=False,
                        temperature=self.delta_config.temperature, null_threshold=self.delta_config.null_threshold,
                    )
        if "core" in zones:
            for i in range(cfg.num_core_layers):
                self.delta_banks[f"core_{i}"] = DeltaExpertBank(
                    cfg.hidden_size, self.delta_config, is_core=True, max_loops=cfg.max_loops,
                    global_expert_ids=global_expert_ids,
                )
                if self.attn_film_banks is not None:
                    self.attn_film_banks[f"core_{i}"] = RoutedAttnFiLM(
                        cfg.hidden_size, max_loops=cfg.max_loops, is_core=True,
                        temperature=self.delta_config.temperature, null_threshold=self.delta_config.null_threshold,
                    )
        if "exit" in zones:
            for i in range(cfg.num_exit_layers):
                self.delta_banks[f"exit_{i}"] = DeltaExpertBank(
                    cfg.hidden_size, self.delta_config, is_core=False, max_loops=cfg.max_loops,
                    global_expert_ids=global_expert_ids,
                )
                if self.attn_film_banks is not None:
                    self.attn_film_banks[f"exit_{i}"] = RoutedAttnFiLM(
                        cfg.hidden_size, max_loops=cfg.max_loops, is_core=False,
                        temperature=self.delta_config.temperature, null_threshold=self.delta_config.null_threshold,
                    )

    def freeze_anchor(self) -> None:
        self.anchor.eval()
        for p in self.anchor.parameters():
            p.requires_grad = False

    def set_router_only_mode(self, enabled: bool) -> None:
        """Freezes all expert MLPs & alphas so only router keys/biases train (fast calibration ablation)."""
        for bank in self.delta_banks.values():
            bank.gate_proj.requires_grad = not enabled
            bank.up_proj.requires_grad = not enabled
            bank.down_proj.requires_grad = not enabled
            bank.alpha.requires_grad = not enabled
            bank.router.keys.requires_grad = True
            bank.router.bias.requires_grad = True

    def set_engram_cpu_offload(self, enabled: bool) -> None:
        self.anchor.set_engram_cpu_offload(enabled)

    def set_collect_stats(self, enabled: bool) -> None:
        """Disable routing telemetry during fast `T=1` inference to eliminate GPU->CPU syncs."""
        for bank in self.delta_banks.values():
            bank.collect_stats = bool(enabled)

    def step_load_balance(self) -> None:
        """Applies DeepSeek-V3 bias load-balancing updates across all router banks after `opt.step()`."""
        for bank in self.delta_banks.values():
            bank.router.step_load_balance()

    def gradient_checkpointing_enable(self) -> None:
        self.anchor.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        self.anchor.gradient_checkpointing_disable()

    def train(self, mode: bool = True) -> "CrowdV17DeltaMoE":
        super().train(mode)
        # Keep frozen anchor in eval mode (disables training-only MTP/Z-loss inside frozen anchor
        # unless labels are handled cleanly — wait: keep anchor.training synced for checkpointing,
        # while MTP is controlled via `run_mtp=False` in forward!)
        return self

    def forward(
        self,
        input_ids: torch.LongTensor,
        past_key_values: CrowdV17Cache | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool = False,
        num_loops: int | None = None,
        return_logits: bool = True,
        domain_targets: torch.Tensor | None = None,
        router_loss_weight: float = 0.25,
        disable_experts: bool = False,
    ) -> CrowdV17Output:
        out = self.anchor(
            input_ids=input_ids,
            past_key_values=past_key_values,
            labels=labels,
            use_cache=use_cache,
            num_loops=num_loops,
            run_mtp=False,  # Train Delta Experts strictly on pure autoregressive CE + router loss
            return_logits=return_logits,
            delta_banks=None if disable_experts else self.delta_banks,
            attn_film_banks=None if disable_experts else self.attn_film_banks,
            domain_engram=None if disable_experts else self.domain_engram,
            domain_targets=domain_targets,
        )
        if out.loss is not None and out.router_aux_loss is not None and router_loss_weight > 0.0 and self.training:
            out.loss = out.loss + float(router_loss_weight) * out.router_aux_loss
        return out

    def load_merged_tensors(
        self,
        tensors: dict[str, torch.Tensor],
        global_expert_ids: list[int] | None = None,
    ) -> None:
        """Loads weights from `load_expert_package` or `merge_expert_packages` into `delta_banks`."""
        with torch.no_grad():
            for blk_name, bank in self.delta_banks.items():
                dev = bank.gate_proj.device
                dt = bank.gate_proj.dtype
                bank.gate_proj.copy_(tensors[f"{blk_name}.gate_proj"].to(device=dev, dtype=dt))
                bank.up_proj.copy_(tensors[f"{blk_name}.up_proj"].to(device=dev, dtype=dt))
                bank.down_proj.copy_(tensors[f"{blk_name}.down_proj"].to(device=dev, dtype=dt))
                bank.alpha.copy_(tensors[f"{blk_name}.alpha"].to(device=dev, dtype=bank.alpha.dtype))
                bank.router.keys.copy_(tensors[f"{blk_name}.router.keys"].to(device=dev, dtype=bank.router.keys.dtype))
                bank.router.bias.copy_(tensors[f"{blk_name}.router.bias"].to(device=dev, dtype=bank.router.bias.dtype))
                if f"{blk_name}.router.load_bias" in tensors:
                    bank.router.load_bias.copy_(tensors[f"{blk_name}.router.load_bias"].to(device=dev, dtype=torch.float32))
                if global_expert_ids is not None:
                    bank.router.global_expert_ids.copy_(torch.tensor(global_expert_ids, dtype=torch.long, device=dev))

    @classmethod
    def from_merged_packages(
        cls,
        anchor: CrowdV17Anchor,
        package_paths: Sequence[str | Path],
        top_k: int = 2,
        null_threshold: float | None = None,
        anchor_dropout_p: float = 0.0,
        max_gate_sum: float | None = None,
    ) -> "CrowdV17DeltaMoE":
        """Instantiates a Plug-and-Play MoE directly from independently trained `.safetensors` files."""
        from .merge import merge_expert_packages

        meta, tensors = merge_expert_packages(package_paths, top_k=top_k, null_threshold=null_threshold)
        zones = tuple(sorted({b.split("_")[0] for b in meta.target_blocks}))
        dcfg = DeltaExpertConfig(
            expert_dim=meta.expert_dim,
            num_local_experts=len(meta.expert_names),
            top_k=min(int(top_k), len(meta.expert_names)),
            target_zones=zones,
            routing_mode=meta.routing_mode,
            temperature=meta.temperature,
            null_threshold=meta.null_threshold,
            max_gate_sum=max_gate_sum,
            per_loop_alpha=meta.per_loop_alpha,
            anchor_dropout_p=anchor_dropout_p,
        )
        # Match device & dtype of anchor
        ref_p = next(anchor.parameters())
        model = cls(anchor, dcfg, freeze_anchor=True, global_expert_ids=meta.global_expert_ids)
        model.delta_banks.to(device=ref_p.device, dtype=ref_p.dtype)
        # Keep router keys/biases and alpha in fp32 for numeric stability
        for bank in model.delta_banks.values():
            bank.alpha.data = bank.alpha.data.float()
            bank.router.keys.data = bank.router.keys.data.float()
            bank.router.bias.data = bank.router.bias.data.float()
        model.load_merged_tensors(tensors, global_expert_ids=meta.global_expert_ids)
        return model

    def get_expert_optimizer_groups(
        self,
        weight_lr: float = 3e-4,
        gate_lr: float = 1e-3,
        router_lr: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Separates expert MLP weights (decay) from alpha gates & router keys (wd=0.0)."""
        mlp_params: list[nn.Parameter] = []
        gate_params: list[nn.Parameter] = []
        router_params: list[nn.Parameter] = []

        for bank in self.delta_banks.values():
            for p in (bank.gate_proj, bank.up_proj, bank.down_proj):
                if p.requires_grad:
                    mlp_params.append(p)
            if bank.alpha.requires_grad:
                gate_params.append(bank.alpha)
            for p in (bank.router.keys, bank.router.bias):
                if p.requires_grad:
                    router_params.append(p)

        if self.attn_film_banks is not None:
            for fb in self.attn_film_banks.values():
                for p in (fb.film_scale, fb.film_shift):
                    if p.requires_grad:
                        gate_params.append(p)
                for p in (fb.router_key, fb.router_bias):
                    if p.requires_grad:
                        router_params.append(p)

        if self.domain_engram is not None:
            # Always keep weight_decay=0.0 on sparse Engram table & projection/norm/gate!
            for n, p in self.domain_engram.named_parameters():
                if not p.requires_grad:
                    continue
                if "router" in n:
                    router_params.append(p)
                else:
                    gate_params.append(p)

        groups: list[dict[str, Any]] = []
        if mlp_params:
            groups.append({"params": mlp_params, "lr": weight_lr, "weight_decay": weight_decay, "name": "expert_mlp"})
        if gate_params:
            groups.append({"params": gate_params, "lr": gate_lr, "weight_decay": 0.0, "name": "expert_alpha"})
        if router_params:
            groups.append({"params": router_params, "lr": router_lr, "weight_decay": 0.0, "name": "expert_router"})
        return groups

    def routing_stats(self) -> dict[str, Any]:
        if not self.delta_banks:
            return {}
        stats = [b.last_stats for b in self.delta_banks.values() if b.last_stats]
        if not stats:
            return {}
        n = len(stats)
        avg_active = sum(s["active_fraction"] for s in stats) / n
        avg_null = sum(s["null_fraction"] for s in stats) / n
        avg_alpha = sum(s["mean_abs_tanh_alpha"] for s in stats) / n
        n_exp = len(stats[0]["per_expert_load"])
        avg_load = [sum(s["per_expert_load"][i] for s in stats) / n for i in range(n_exp)]
        return {
            "blocks": n,
            "avg_active_fraction": avg_active,
            "avg_null_fraction": avg_null,
            "avg_abs_tanh_alpha": avg_alpha,
            "avg_per_expert_load": avg_load,
        }

    def param_and_vram_summary(self, total_global_experts: int | None = None) -> dict[str, Any]:
        bd = self.anchor.param_breakdown()
        local_delta_params = sum(p.numel() for p in self.delta_banks.parameters())
        n_local = max(1, self.delta_config.num_local_experts)
        per_expert_params = local_delta_params // n_local
        n_global = int(total_global_experts) if total_global_experts is not None else n_local
        active_k = min(self.delta_config.top_k, n_global)

        return {
            "anchor_core_params": bd["core_total"],
            "anchor_engram_params": bd["engram_table"],
            "anchor_total_params": bd["grand_total"],
            "num_target_blocks": len(self.delta_banks),
            "per_expert_params": int(per_expert_params),
            "per_expert_mb_bf16": round(per_expert_params * 2 / 1e6, 2),
            "local_experts_loaded": n_local,
            "local_delta_params": int(local_delta_params),
            "global_experts_total": n_global,
            "total_model_params": int(bd["grand_total"] + n_global * per_expert_params),
            "active_extra_params_topk": int(active_k * per_expert_params),
            "active_extra_core_pct": round(100.0 * (active_k * per_expert_params) / max(1, bd["core_total"]), 2),
        }
