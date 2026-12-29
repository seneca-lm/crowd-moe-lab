"""Muon, NorMuon, and Server-Side Outer-Muon Optimizers for Crowd-v1.8 & Decentralized Async MoE.

Implements:
  1. `zeropower_via_newtonschulz5`: Quintic Newton-Schulz polar orthogonalization (`U V^T`)
     with Moonlight/Kimi-K2 aspect-ratio RMS scaling (`0.2 * sqrt(max(m, n))`).
  2. `MuonHybridOptimizer`: Applies Muon or NorMuon (per-row second-moment variance-normalized
     Muon) to 2D/3D-batched matrix weights (`gate_proj`, `up_proj`, `down_proj`, `q/k/v/o_proj`)
     while applying standard AdamW to 1D/embedding/norm/router/alpha parameters!
  3. `outer_muon_orthogonalize`: Parameter-server Outer-Muon projection that orthogonalizes
     incoming/buffered async pseudo-gradients (`U V^T`), flattening stale singular-value spikes
     while boosting under-represented orthogonal directions from slow/diverse volunteers!
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Computes approximate polar factor `U V^T` of a 2D matrix `G` via 5 quintic Newton-Schulz steps."""
    assert G.ndim == 2, f"Expected 2D matrix, got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    # Run in bf16 on CUDA/ROCm for fast Tensor-Core throughput, fp32 on CPU for exactness
    work_dtype = torch.bfloat16 if G.device.type == "cuda" else torch.float32
    X = G.to(dtype=work_dtype)
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.transpose(0, 1)
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(0, 1)
    return X.to(dtype=orig_dtype)


def orthogonalize_matrix_or_batched(G: torch.Tensor, steps: int = 5, rms_match: bool = True) -> torch.Tensor:
    """Applies Newton-Schulz-5 to a 2D `[m, n]` matrix or 3D batched `[E, m, n]` expert tensor.
    If `rms_match=True`, multiplies by Moonlight/Kimi-K2 scaling `0.2 * sqrt(max(m, n))` so the
    update RMS matches AdamW (~0.2) regardless of aspect ratio!
    """
    if G.ndim == 2:
        m, n = G.shape
        out = zeropower_via_newtonschulz5(G, steps=steps)
        if rms_match:
            out = out * (0.2 * math.sqrt(float(max(m, n))))
        return out
    if G.ndim == 3:
        e_num, m, n = G.shape
        slices = [zeropower_via_newtonschulz5(G[e], steps=steps) for e in range(e_num)]
        out = torch.stack(slices, dim=0)
        if rms_match:
            out = out * (0.2 * math.sqrt(float(max(m, n))))
        return out
    return G


class MuonHybridOptimizer(Optimizer):
    """Unified Muon / NorMuon (2D/3D hidden matrices) + AdamW (1D/embeddings/norms/router/gates).

    Param group dict keys:
      - `use_muon`: bool (True -> Muon/NorMuon; False -> AdamW)
      - `lr`: float (for Muon groups, Moonlight RMS-matched scaling lets you use ~`3x-8x` AdamW lr, e.g. `2e-3..4e-3`)
      - `weight_decay`: float
      - `momentum`: float (default 0.95, Nesterov)
      - `normuon`: bool (default False; True enables per-row second-moment variance normalization!)
      - `normuon_beta2`: float (default 0.95)
      - `ns_steps`: int (default 5)
      - `betas`: tuple[float, float] (for AdamW groups, default (0.9, 0.95))
      - `eps`: float (default 1e-8)
    """

    def __init__(self, param_groups: Iterable[dict[str, Any]]):
        defaults = dict(
            lr=1e-3,
            weight_decay=0.01,
            use_muon=False,
            momentum=0.95,
            nesterov=True,
            normuon=False,
            normuon_beta2=0.95,
            ns_steps=5,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group["use_muon"])
            eps = float(group["eps"])

            if use_muon:
                mom = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                use_normuon = bool(group["normuon"])
                b2 = float(group["normuon_beta2"])
                ns_steps = int(group["ns_steps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(g)
                        if use_normuon and g.ndim in (2, 3):
                            # Compact 1D per-output-neuron variance tracker:
                            #   - Standard nn.Linear weight is [out, in] -> reduce over dim -1 -> shape [out, 1]
                            #   - Batched DeltaExpertBank weight is [E, in, out] -> reduce over dim -2 -> shape [E, 1, out]
                            v_shape = (g.shape[0], 1, g.shape[2]) if g.ndim == 3 else (g.shape[0], 1)
                            state["row_v"] = torch.zeros(v_shape, device=g.device, dtype=torch.float32)

                    state["step"] += 1
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g, alpha=1.0 - mom)
                    upd_in = g.lerp(buf, mom) if nesterov else buf

                    if upd_in.ndim in (2, 3) and min(upd_in.shape[-2], upd_in.shape[-1]) >= 2:
                        orth = orthogonalize_matrix_or_batched(upd_in, steps=ns_steps, rms_match=True)
                        if use_normuon and "row_v" in state:
                            # NorMuon: normalize per-output-neuron variance while preserving Frobenius norm!
                            reduce_dim = -2 if orth.ndim == 3 else -1
                            row_sq = orth.pow(2).mean(dim=reduce_dim, keepdim=True)
                            rv = state["row_v"]
                            rv.mul_(b2).add_(row_sq, alpha=1.0 - b2)
                            rv_hat = rv / (1.0 - b2 ** state["step"])
                            pre_norm = orth.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
                            orth = orth / (rv_hat.sqrt() + eps)
                            post_norm = orth.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
                            orth = orth * (pre_norm / post_norm)
                    else:
                        orth = upd_in

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr)
            else:
                b1, b2 = group["betas"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)

                    state["step"] += 1
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** state["step"])
                    v_hat = v / (1.0 - b2 ** state["step"])
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((m_hat / (v_hat.sqrt() + eps)).to(dtype=p.dtype), alpha=-lr)
        return loss


def build_muon_groups_for_dense(
    model: torch.nn.Module,
    muon_lr: float = 2.0e-3,
    adam_lr: float = 5.0e-4,
    engram_lr: float = 4.0e-3,
    weight_decay: float = 0.05,
    normuon: bool = False,
) -> list[dict[str, Any]]:
    """Splits a CrowdV17Anchor into Muon 2D matrix params vs AdamW (embeddings, norms, engram, 1D)."""
    muon_p, adam_decay_p, adam_nodecay_p, engram_p = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "engram.table" in name:
            engram_p.append(p)
        elif p.ndim == 2 and not any(k in name for k in ("embed_tokens", "lm_head", "engram", "norm", "alpha_proj", "beta_proj", "o_gate_proj")):
            muon_p.append(p)
        elif p.ndim >= 2 and not any(k in name for k in ("embed_tokens", "lm_head", "norm", "loop_film", "alpha_proj", "beta_proj", "o_gate_proj")):
            adam_decay_p.append(p)
        else:
            adam_nodecay_p.append(p)

    groups: list[dict[str, Any]] = []
    if muon_p:
        groups.append({"params": muon_p, "use_muon": True, "normuon": normuon, "lr": muon_lr, "weight_decay": weight_decay, "name": "muon_2d"})
    if adam_decay_p:
        groups.append({"params": adam_decay_p, "use_muon": False, "lr": adam_lr, "weight_decay": weight_decay, "name": "adam_decay"})
    if adam_nodecay_p:
        groups.append({"params": adam_nodecay_p, "use_muon": False, "lr": adam_lr, "weight_decay": 0.0, "name": "adam_nodecay"})
    if engram_p:
        groups.append({"params": engram_p, "use_muon": False, "lr": engram_lr, "weight_decay": 0.0, "name": "engram"})
    return groups


def build_muon_groups_for_moe(
    moe,
    muon_lr: float = 2.0e-3,
    gate_lr: float = 9.0e-4,
    router_lr: float = 1.8e-3,
    weight_decay: float = 0.01,
    normuon: bool = False,
) -> list[dict[str, Any]]:
    """Splits CrowdV17DeltaMoE expert params into Muon/NorMuon (3D SwiGLU matrices) vs AdamW (alpha, router)."""
    mlp_p, gate_p, router_p = [], [], []
    for bank in moe.delta_banks.values():
        for p in (bank.gate_proj, bank.up_proj, bank.down_proj):
            if p.requires_grad:
                mlp_p.append(p)
        if bank.alpha.requires_grad:
            gate_p.append(bank.alpha)
        for p in (bank.router.keys, bank.router.bias):
            if p.requires_grad:
                router_p.append(p)
    groups: list[dict[str, Any]] = []
    if mlp_p:
        groups.append({"params": mlp_p, "use_muon": True, "normuon": normuon, "lr": muon_lr, "weight_decay": weight_decay, "name": "expert_muon"})
    if gate_p:
        groups.append({"params": gate_p, "use_muon": False, "lr": gate_lr, "weight_decay": 0.0, "name": "expert_alpha"})
    if router_p:
        groups.append({"params": router_p, "use_muon": False, "lr": router_lr, "weight_decay": 0.0, "name": "expert_router"})
    return groups


def outer_muon_step(
    master: dict[str, torch.Tensor],
    vel: dict[str, torch.Tensor],
    clean_delta: dict[str, torch.Tensor],
    outer_lr: float = 0.75,
    beta: float = 0.55,
    use_outer_muon: bool = True,
    norm_match_momentum: bool = True,
    step_idx: int = 1,
    warmup_rounds: int = 4,
    device: torch.device | None = None,
) -> None:
    """Server-side Outer-Muon (or norm-matched β-momentum without NS5) step.

    Fixes all boundary edge cases audited in tandem:
      1. Warmup (`step_idx <= warmup_rounds`) disables BOTH outer momentum AND Newton-Schulz.
      2. Zero/inactive slices (`||d|| <= 1e-8`) are strictly skipped so stale server velocity
         can NEVER resurrect a zero packet or drift an inactive expert!
      3. For 3D batched expert tensors `[E, in, out]`, norm check, momentum & NS5 run per slice!
      4. `norm_match_momentum=True` normalizes the `use_outer_muon=False` matrix direction to the
         EXACT same clean per-slice norm `||d||` as the NS5 branch, eliminating the `0.75*d` vs
         `1.0*d` magnitude confound at β=0.5 (Astra #002 audit) and skipping degenerate zero dirs!
    """
    for k, d in clean_delta.items():
        if k not in master:
            continue
        is_matrix_cand = (
            step_idx > warmup_rounds
            and d.ndim in (2, 3)
            and min(d.shape[-2], d.shape[-1]) >= 8
            and not any(s in k for s in ("router", "alpha", "beta_proj", "norm", "embed", "lm_head", "engram", "o_gate_proj", "loop_film", "mtp"))
        )

        if d.ndim == 3:
            # Handle each expert slice independently so inactive experts stay strictly bitwise untouched!
            for e in range(d.shape[0]):
                de = d[e]
                de_norm = float(de.norm().item())
                if de_norm <= 1e-8:
                    continue
                ve = vel[k][e]
                if step_idx <= warmup_rounds or beta <= 0.0:
                    upd = de
                    ve.copy_(de)
                else:
                    ve.mul_(beta).add_(de, alpha=1.0 - beta)
                    upd = de.lerp(ve, beta)
                if is_matrix_cand:
                    u_norm = float(upd.norm().item())
                    if u_norm <= 1e-8:
                        continue
                    if use_outer_muon:
                        u_dev = upd.to(device) if device is not None else upd
                        orth = zeropower_via_newtonschulz5(u_dev, steps=5).float().cpu()
                        o_norm = float(orth.norm().item())
                        if o_norm <= 1e-8:
                            continue
                        upd = orth * (de_norm / o_norm)
                    elif norm_match_momentum:
                        upd = upd * (de_norm / u_norm)
                master[k][e].add_(upd, alpha=outer_lr)
        else:
            d_norm = float(d.norm().item())
            if d_norm <= 1e-8:
                continue
            v = vel[k]
            if step_idx <= warmup_rounds or beta <= 0.0:
                upd = d
                v.copy_(d)
            else:
                v.mul_(beta).add_(d, alpha=1.0 - beta)
                upd = d.lerp(v, beta)
            if is_matrix_cand:
                u_norm = float(upd.norm().item())
                if u_norm <= 1e-8:
                    continue
                if use_outer_muon:
                    u_dev = upd.to(device) if device is not None else upd
                    orth = zeropower_via_newtonschulz5(u_dev, steps=5).float().cpu()
                    o_norm = float(orth.norm().item())
                    if o_norm <= 1e-8:
                        continue
                    upd = orth * (d_norm / o_norm)
                elif norm_match_momentum:
                    upd = upd * (d_norm / u_norm)
            master[k].add_(upd, alpha=outer_lr)
