"""Plug-and-Play `.safetensors` Export, Zero-Coord Merging, and Phase-2 Subset DiLoCo Averaging."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

from safetensors.torch import load_file, save_file
from safetensors import safe_open
import torch

from .delta_expert import DeltaExpertConfig
from .wrapper import CrowdV17DeltaMoE


@dataclass
class ExpertPackageMeta:
    format_version: str = "crowd-moe-v1"
    anchor_hidden_size: int = 1536
    anchor_num_core_layers: int = 8
    anchor_num_exit_layers: int = 6
    anchor_max_loops: int = 3
    expert_dim: int = 512
    per_loop_alpha: bool = True
    target_blocks: list[str] = field(default_factory=list)
    expert_names: list[str] = field(default_factory=list)
    global_expert_ids: list[int] = field(default_factory=list)
    domain_tag: str = "general"
    routing_mode: str = "cosine_sigmoid"
    temperature: float = 10.0
    null_threshold: float = 0.5
    training_steps: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata_strings(self) -> dict[str, str]:
        return {"crowd_moe_meta": json.dumps(asdict(self), sort_keys=True)}

    @classmethod
    def from_metadata_strings(cls, meta: dict[str, str] | None) -> "ExpertPackageMeta":
        if not meta or "crowd_moe_meta" not in meta:
            raise ValueError("Missing `crowd_moe_meta` header inside safetensors package.")
        raw = json.loads(meta["crowd_moe_meta"])
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in raw.items() if k in valid})


def save_expert_package(
    model: CrowdV17DeltaMoE,
    path: str | Path,
    expert_names: Sequence[str] | None = None,
    domain_tag: str = "general",
    training_steps: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Exports ONLY the Delta Expert weights + router keys (~66 MB for 1B d=512) as `.safetensors`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    target_blocks = list(model.delta_banks.keys())
    first_bank = model.delta_banks[target_blocks[0]]
    n_exp = first_bank.num_local_experts
    global_ids = [int(x) for x in first_bank.router.global_expert_ids.cpu().tolist()]
    names = list(expert_names) if expert_names is not None else [f"{domain_tag}_{i}" for i in range(n_exp)]
    if len(names) != n_exp:
        raise ValueError(f"expert_names length ({len(names)}) != num_local_experts ({n_exp})")

    for blk_name, bank in model.delta_banks.items():
        tensors[f"{blk_name}.gate_proj"] = bank.gate_proj.detach().to(device="cpu", dtype=dtype).contiguous()
        tensors[f"{blk_name}.up_proj"] = bank.up_proj.detach().to(device="cpu", dtype=dtype).contiguous()
        tensors[f"{blk_name}.down_proj"] = bank.down_proj.detach().to(device="cpu", dtype=dtype).contiguous()
        # Keep tiny sensitive gates/keys in float32 for precision!
        tensors[f"{blk_name}.alpha"] = bank.alpha.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"{blk_name}.router.keys"] = bank.router.keys.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"{blk_name}.router.bias"] = bank.router.bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"{blk_name}.router.load_bias"] = bank.router.load_bias.detach().to(device="cpu", dtype=torch.float32).contiguous()

    meta = ExpertPackageMeta(
        anchor_hidden_size=model.anchor.config.hidden_size,
        anchor_num_core_layers=model.anchor.config.num_core_layers,
        anchor_num_exit_layers=model.anchor.config.num_exit_layers,
        anchor_max_loops=model.anchor.config.max_loops,
        expert_dim=model.delta_config.expert_dim,
        per_loop_alpha=model.delta_config.per_loop_alpha,
        target_blocks=target_blocks,
        expert_names=names,
        global_expert_ids=global_ids,
        domain_tag=domain_tag,
        routing_mode=model.delta_config.routing_mode,
        temperature=model.delta_config.temperature,
        null_threshold=model.delta_config.null_threshold,
        training_steps=int(training_steps),
        extra=dict(extra or {}),
    )
    save_file(tensors, str(out_path), metadata=meta.to_metadata_strings())
    return out_path


def load_expert_package(path: str | Path) -> tuple[ExpertPackageMeta, dict[str, torch.Tensor]]:
    p = Path(path)
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = ExpertPackageMeta.from_metadata_strings(f.metadata())
    tensors = load_file(str(p), device="cpu")
    return meta, tensors


def merge_expert_packages(
    package_paths: Sequence[str | Path],
    out_path: str | Path | None = None,
    top_k: int = 2,
    null_threshold: float | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[ExpertPackageMeta, dict[str, torch.Tensor]]:
    """Zero-Coordination Plug-and-Play Merge: stacks independently trained experts along dim 0.

    Requires ZERO retraining — works directly because every expert shares the frozen Anchor space
    and unit-normalized Cosine-Sigmoid router keys.
    """
    if not package_paths:
        raise ValueError("package_paths must contain at least one expert package")

    loaded = [load_expert_package(p) for p in package_paths]
    ref_meta = loaded[0][0]
    for idx, (m, _) in enumerate(loaded[1:], start=1):
        if (
            m.anchor_hidden_size != ref_meta.anchor_hidden_size
            or m.expert_dim != ref_meta.expert_dim
            or m.target_blocks != ref_meta.target_blocks
            or m.per_loop_alpha != ref_meta.per_loop_alpha
        ):
            raise ValueError(
                f"Incompatible expert package #{idx}: expected hidden={ref_meta.anchor_hidden_size}, "
                f"d_exp={ref_meta.expert_dim}, blocks={ref_meta.target_blocks}, per_loop={ref_meta.per_loop_alpha}"
            )

    merged_tensors: dict[str, torch.Tensor] = {}
    all_names: list[str] = []
    all_global_ids: list[int] = []
    next_id = 0
    for m, _ in loaded:
        all_names.extend(m.expert_names)
        for _ in m.expert_names:
            all_global_ids.append(next_id)
            next_id += 1

    suffixes = ("gate_proj", "up_proj", "down_proj", "alpha", "router.keys", "router.bias", "router.load_bias")
    for blk_name in ref_meta.target_blocks:
        for suf in suffixes:
            key = f"{blk_name}.{suf}"
            parts = [t[key] for _, t in loaded]
            cat = torch.cat(parts, dim=0).contiguous()
            if dtype is not None and suf in ("gate_proj", "up_proj", "down_proj"):
                cat = cat.to(dtype=dtype)
            merged_tensors[key] = cat

    merged_meta = ExpertPackageMeta(
        anchor_hidden_size=ref_meta.anchor_hidden_size,
        anchor_num_core_layers=ref_meta.anchor_num_core_layers,
        anchor_num_exit_layers=ref_meta.anchor_num_exit_layers,
        anchor_max_loops=ref_meta.anchor_max_loops,
        expert_dim=ref_meta.expert_dim,
        per_loop_alpha=ref_meta.per_loop_alpha,
        target_blocks=list(ref_meta.target_blocks),
        expert_names=all_names,
        global_expert_ids=all_global_ids,
        domain_tag="merged:" + "+".join(m.domain_tag for m, _ in loaded),
        routing_mode=ref_meta.routing_mode,
        temperature=ref_meta.temperature,
        null_threshold=ref_meta.null_threshold if null_threshold is None else float(null_threshold),
        training_steps=sum(m.training_steps for m, _ in loaded),
        extra={"source_packages": [str(p) for p in package_paths], "default_top_k": int(top_k)},
    )
    if out_path is not None:
        p_out = Path(out_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        save_file(merged_tensors, str(p_out), metadata=merged_meta.to_metadata_strings())
    return merged_meta, merged_tensors


def average_subset_packages(
    package_paths: Sequence[str | Path],
    out_path: str | Path | None = None,
    weights: Sequence[float] | None = None,
) -> tuple[ExpertPackageMeta, dict[str, torch.Tensor]]:
    """Phase-2 DiLoCo/FedAvg Subset Aggregator for overlapping global expert IDs.

    If multiple contributors trained overlapping affinity subsets (e.g. Worker 1 trained
    global IDs [0..63] and Worker 2 trained [48..111]), overlapping experts [48..63] are
    weighted-averaged cleanly while non-overlapping experts are preserved intact!
    """
    if not package_paths:
        raise ValueError("package_paths must not be empty")
    loaded = [load_expert_package(p) for p in package_paths]
    ref_meta = loaded[0][0]
    w_list = [1.0] * len(loaded) if weights is None else [float(w) for w in weights]
    if len(w_list) != len(loaded):
        raise ValueError("weights length must match package_paths length")

    # Collect union of global expert IDs sorted ascending
    union_ids = sorted({gid for m, _ in loaded for gid in m.global_expert_ids})
    id_to_pos = {gid: i for i, gid in enumerate(union_ids)}
    id_to_name: dict[int, str] = {}
    for m, _ in loaded:
        for gid, name in zip(m.global_expert_ids, m.expert_names):
            id_to_name.setdefault(gid, name)

    suffixes = ("gate_proj", "up_proj", "down_proj", "alpha", "router.keys", "router.bias", "router.load_bias")
    merged_tensors: dict[str, torch.Tensor] = {}

    for blk_name in ref_meta.target_blocks:
        for suf in suffixes:
            key = f"{blk_name}.{suf}"
            sample_t = loaded[0][1][key]
            out_shape = (len(union_ids),) + tuple(sample_t.shape[1:])
            acc = torch.zeros(out_shape, dtype=torch.float32)
            w_acc = torch.zeros(len(union_ids), dtype=torch.float32)

            for (m, t_dict), pkg_w in zip(loaded, w_list):
                t = t_dict[key].float()
                for local_idx, gid in enumerate(m.global_expert_ids):
                    pos = id_to_pos[gid]
                    acc[pos].add_(t[local_idx], alpha=pkg_w)
                    w_acc[pos] += pkg_w

            w_view = w_acc.clamp_min(1e-8).view(-1, *([1] * (acc.ndim - 1)))
            avg = acc / w_view
            merged_tensors[key] = avg.to(dtype=sample_t.dtype).contiguous()

    merged_meta = ExpertPackageMeta(
        anchor_hidden_size=ref_meta.anchor_hidden_size,
        anchor_num_core_layers=ref_meta.anchor_num_core_layers,
        anchor_num_exit_layers=ref_meta.anchor_num_exit_layers,
        anchor_max_loops=ref_meta.anchor_max_loops,
        expert_dim=ref_meta.expert_dim,
        per_loop_alpha=ref_meta.per_loop_alpha,
        target_blocks=list(ref_meta.target_blocks),
        expert_names=[id_to_name[gid] for gid in union_ids],
        global_expert_ids=union_ids,
        domain_tag="subset_avg",
        routing_mode=ref_meta.routing_mode,
        temperature=ref_meta.temperature,
        null_threshold=ref_meta.null_threshold,
        training_steps=max(m.training_steps for m, _ in loaded),
        extra={"averaged_packages": [str(p) for p in package_paths]},
    )
    if out_path is not None:
        p_out = Path(out_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        save_file(merged_tensors, str(p_out), metadata=merged_meta.to_metadata_strings())
    return merged_meta, merged_tensors
