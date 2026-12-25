"""crowd_moe — Asynchronous Plug-and-Play & Affinity-Subset MoE on Crowd-v1.7."""

from .v17_core import CrowdV17Anchor, CrowdV17Block, CrowdV17Cache, CrowdV17Config
from .delta_expert import DeltaExpertBank, DeltaExpertConfig
from .router import CosineSigmoidRouter, RoutingOutput
from .wrapper import CrowdV17DeltaMoE
from .merge import (
    ExpertPackageMeta,
    average_subset_packages,
    load_expert_package,
    merge_expert_packages,
    save_expert_package,
)
from .gpu_lock import GpuFileLock, acquire_any_free_gpu

__all__ = [
    "CrowdV17Anchor",
    "CrowdV17Block",
    "CrowdV17Cache",
    "CrowdV17Config",
    "DeltaExpertBank",
    "DeltaExpertConfig",
    "CosineSigmoidRouter",
    "RoutingOutput",
    "CrowdV17DeltaMoE",
    "ExpertPackageMeta",
    "save_expert_package",
    "load_expert_package",
    "merge_expert_packages",
    "average_subset_packages",
    "GpuFileLock",
    "acquire_any_free_gpu",
]
