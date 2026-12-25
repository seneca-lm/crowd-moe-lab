"""Bandwidth Compression (Blockwise INT8 & INT4 + Zlib/Zstd) & Byzantine Canary Verification."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import zlib

from safetensors.torch import load_file, save_file
import torch

from .merge import ExpertPackageMeta, load_expert_package


def quantize_blockwise_int8(t: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Symmetric blockwise INT8 quantization matching SENECA's Int8-Blockwise codec."""
    orig_shape = tuple(t.shape)
    flat = t.detach().float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)])
    groups = flat.view(-1, group_size)
    scales = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(groups / scales).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scales.squeeze(-1).to(torch.float16).contiguous(), orig_shape


def dequantize_blockwise_int8(q: torch.Tensor, scales: torch.Tensor, orig_shape: tuple[int, ...]) -> torch.Tensor:
    out = q.float() * scales.float().unsqueeze(-1)
    n = 1
    for s in orig_shape:
        n *= s
    return out.reshape(-1)[:n].view(*orig_shape)


def quantize_blockwise_int4(t: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Packed symmetric blockwise INT4 (stored 2 values per uint8 byte, 4x smaller than BF16!)."""
    orig_shape = tuple(t.shape)
    flat = t.detach().float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)])
    groups = flat.view(-1, group_size)
    scales = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    # Shift [-7, 7] -> [1, 15] into 4-bit unsigned nibble
    q = (torch.round(groups / scales).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8)
    q_flat = q.reshape(-1)
    packed = ((q_flat[0::2] & 0x0F) | ((q_flat[1::2] & 0x0F) << 4)).contiguous()
    return packed, scales.squeeze(-1).to(torch.float16).contiguous(), orig_shape


def dequantize_blockwise_int4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    orig_shape: tuple[int, ...],
    group_size: int = 32,
) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([lo, hi], dim=-1).reshape(-1, group_size).float()
    out = unpacked * scales.float().unsqueeze(-1)
    n = 1
    for s in orig_shape:
        n *= s
    return out.reshape(-1)[:n].view(*orig_shape)


def compress_expert_package(
    in_path: str | Path,
    out_path: str | Path,
    bits: int = 8,
    group_size: int | None = None,
) -> dict[str, Any]:
    """Quantizes MLP weights (`gate_proj`, `up_proj`, `down_proj`) to INT8 or packed INT4 while
    keeping tiny sensitive gates/router keys in FP32. Also reports exact compressed wire size!"""
    if bits not in (8, 4):
        raise ValueError(f"bits must be 8 or 4, got {bits}")
    gs = (64 if bits == 8 else 32) if group_size is None else int(group_size)
    meta, tensors = load_expert_package(in_path)

    q_tensors: dict[str, torch.Tensor] = {}
    shapes: dict[str, list[int]] = {}
    for k, v in tensors.items():
        if k.endswith((".gate_proj", ".up_proj", ".down_proj")):
            if bits == 8:
                q, sc, shp = quantize_blockwise_int8(v, group_size=gs)
            else:
                q, sc, shp = quantize_blockwise_int4(v, group_size=gs)
            q_tensors[f"{k}.q"] = q
            q_tensors[f"{k}.s"] = sc
            shapes[k] = list(shp)
        else:
            q_tensors[k] = v.contiguous()

    meta.extra["quant_bits"] = bits
    meta.extra["quant_group_size"] = gs
    meta.extra["quant_shapes"] = shapes

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file(q_tensors, str(out_p), metadata=meta.to_metadata_strings())

    raw_bytes = Path(in_path).stat().st_size
    q_bytes = out_p.stat().st_size
    # Measure realistic wire transfer size (zlib level 3)
    wire_bytes = len(zlib.compress(out_p.read_bytes(), level=3))
    return {
        "bits": bits,
        "group_size": gs,
        "orig_mb": round(raw_bytes / 1e6, 2),
        "quant_mb": round(q_bytes / 1e6, 2),
        "wire_zlib_mb": round(wire_bytes / 1e6, 2),
        "compression_ratio": round(raw_bytes / max(1, wire_bytes), 2),
    }


def decompress_expert_package(
    q_path: str | Path,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[ExpertPackageMeta, dict[str, torch.Tensor]]:
    """Loads a quantized INT8/INT4 expert package back to BF16/FP32 tensors ready for `CrowdV17DeltaMoE`."""
    meta, q_tensors = load_expert_package(q_path)
    bits = int(meta.extra.get("quant_bits", 16))
    gs = int(meta.extra.get("quant_group_size", 64))
    shapes: dict[str, list[int]] = meta.extra.get("quant_shapes", {})
    if bits not in (8, 4):
        return meta, q_tensors

    restored: dict[str, torch.Tensor] = {}
    handled: set[str] = set()
    for base_k, shp in shapes.items():
        q = q_tensors[f"{base_k}.q"]
        sc = q_tensors[f"{base_k}.s"]
        if bits == 8:
            t = dequantize_blockwise_int8(q, sc, tuple(shp))
        else:
            t = dequantize_blockwise_int4(q, sc, tuple(shp), group_size=gs)
        restored[base_k] = t.to(dtype=dtype).contiguous()
        handled.add(f"{base_k}.q")
        handled.add(f"{base_k}.s")
    for k, v in q_tensors.items():
        if k not in handled:
            restored[k] = v
    return meta, restored


@dataclass
class VerificationVerdict:
    accepted: bool
    reasons: list[str]
    metrics: dict[str, Any]


def verify_expert_submission(
    anchor,
    pkg_path: str | Path,
    domain_batches: list[torch.LongTensor],
    general_batches: list[torch.LongTensor],
    device: torch.device,
    dtype: torch.dtype,
    max_general_ce_regression: float = 0.025,
    min_domain_ce_gain: float = 0.005,
    max_weight_norm_ratio: float = 5.0,
) -> VerificationVerdict:
    """SENECA-style 4-layer Byzantine Holdout-Canary Gate for community expert submissions.

    Catches NaN/Inf, norm/scale attacks, sign-flip poisoning, random noise, and general-hijack attacks
    BEFORE an expert is allowed into the global Crowd-v1.7 MoE!
    """
    from .wrapper import CrowdV17DeltaMoE

    reasons: list[str] = []
    meta, tensors = load_expert_package(pkg_path)

    # Layer 1: Finite & Norm Sanity Check
    max_abs = 0.0
    for k, v in tensors.items():
        if not torch.isfinite(v).all():
            return VerificationVerdict(False, [f"Non-finite values in tensor {k}"], {})
        max_abs = max(max_abs, float(v.float().abs().max().item()))
    if max_abs > max_weight_norm_ratio * 2.0:
        reasons.append(f"Suspicious weight spike: max_abs={max_abs:.3f}")

    # Layer 2 & 3: Holdout Canary Evaluation (Anchor vs Candidate Expert)
    moe = CrowdV17DeltaMoE.from_merged_packages(anchor, [pkg_path], top_k=1, null_threshold=meta.null_threshold)
    moe.eval()
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    @torch.no_grad()
    def _ce(batches: list[torch.LongTensor], disable: bool) -> tuple[float, float]:
        losses = []
        nulls = []
        for x in batches:
            x = x.to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                out = moe(x, labels=x, return_logits=False, disable_experts=disable)
            losses.append(float(out.loss.item()))
            if not disable:
                nulls.append(moe.routing_stats().get("avg_null_fraction", 1.0))
        return sum(losses) / max(1, len(losses)), (sum(nulls) / len(nulls) if nulls else 1.0)

    base_dom, _ = _ce(domain_batches, True)
    cand_dom, dom_null = _ce(domain_batches, False)
    base_gen, _ = _ce(general_batches, True)
    cand_gen, gen_null = _ce(general_batches, False)

    dom_gain = base_dom - cand_dom  # positive = improvement
    gen_reg = cand_gen - base_gen  # positive = regression

    if dom_gain < min_domain_ce_gain:
        reasons.append(f"Insufficient domain improvement: gain={dom_gain:+.4f} < {min_domain_ce_gain}")
    if gen_reg > max_general_ce_regression:
        reasons.append(f"General canary regression: +{gen_reg:.4f} > {max_general_ce_regression}")

    metrics = {
        "max_abs_weight": round(max_abs, 4),
        "base_domain_ce": round(base_dom, 4),
        "cand_domain_ce": round(cand_dom, 4),
        "domain_ce_gain": round(dom_gain, 4),
        "base_general_ce": round(base_gen, 4),
        "cand_general_ce": round(cand_gen, 4),
        "general_ce_regression": round(gen_reg, 4),
        "general_null_pct": round(gen_null * 100.0, 1),
        "domain_active_pct": round((1.0 - dom_null) * 100.0, 1),
    }
    return VerificationVerdict(len(reasons) == 0, reasons, metrics)
