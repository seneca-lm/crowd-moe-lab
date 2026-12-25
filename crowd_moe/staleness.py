"""Anti-Staleness Aggregators for Decentralized Asynchronous MoE & DiLoCo Training.

Implements and compares:
  1. `naive_async`    — Raw undamped asynchronous weight delta application.
  2. `exp_damp`       — CrowdGPT exponential stale damping: w(tau) = 0.5^(tau / half_steps).
  3. `ortho_stale`    — Negative-Drift Orthogonal Projection: strips the component of a stale
                        delta opposing cumulative server drift D = theta_t - theta_{t-tau},
                        damps only redundant parallel overshoot, and preserves 100% of fresh
                        orthogonal information!
  4. `ortho_nesterov` — OrthoStale + decoupled outer Nesterov momentum + orthogonal-energy trust.
  5. `ties_stale`     — Sign-consensus / magnitude-trimmed stale delta filtering.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch


@dataclass
class StalenessConfig:
    method: str = "ortho_stale"  # naive_async | exp_damp | ortho_stale | ortho_nesterov | ties_stale | dc_asgd | neuron_cos_gate
    half_steps: float = 16.0  # Lag tau where parallel/exp weight decays to 0.5
    router_half_steps: float | None = None  # Steeper lag decay for router keys/biases (Router-Lag Shield!)
    outer_lr: float = 1.0
    outer_opt: str = "sgd"  # sgd | nesterov | adamw
    nesterov_beta: float = 0.65
    nesterov_warmup_rounds: int = 0  # Disable outer momentum on cold-start rounds to avoid early overshoot
    adam_beta1: float = 0.75
    adam_beta2: float = 0.95
    adam_eps: float = 1e-6
    adam_lr: float = 0.015  # Outer AdamW step size (used when outer_opt == 'adamw')
    dc_lambda: float = 2.0  # Diagonal Hessian Taylor compensation strength for dc_asgd
    neuron_cos_power: float = 2.0  # Exponent for per-neuron basis alignment gate
    ties_trim_frac: float = 0.20  # Trim smallest magnitude noise entries for ties_stale
    use_outer_nesterov: bool = False  # Legacy alias for outer_opt == 'nesterov'
    clip_stale_norm: bool = False  # Cap stale delta norm against EMA of fresh delta norms (kills Step-0 bombs!)
    stale_norm_mult: float = 1.25
    buffer_size: int = 1  # FedBuff micro-buffer (>1 averages B lag-weighted deltas before outer step)
    polyak_ema_decay: float | None = None  # Optional Polyak-Ruppert EMA master for lower-variance eval
    eps: float = 1e-8


def _clone_state_fp32(params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in params.items()}


def project_stale_delta(
    delta: torch.Tensor,
    drift: torch.Tensor,
    lag: int,
    cfg: StalenessConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Transforms a single stale parameter delta `delta = theta_local - theta_{t - lag}`
    given cumulative server drift `drift = theta_t - theta_{t - lag}`.

    Returns `(clean_delta, diagnostics)` where diagnostics track cosine alignment,
    removed conflict fraction, and preserved orthogonal energy.
    """
    d_f = delta.float()
    dr_f = drift.float()
    delta_norm = float(d_f.norm().item())
    drift_norm = float(dr_f.norm().item())

    if delta_norm < cfg.eps:
        return torch.zeros_like(d_f), {"cos": 0.0, "ortho_frac": 0.0, "eff_scale": 0.0}

    w_exp = 0.5 ** (float(max(0, lag)) / max(1e-6, cfg.half_steps))

    if cfg.method == "naive_async" or lag <= 0 or drift_norm < cfg.eps:
        return d_f, {"cos": 0.0, "ortho_frac": 1.0, "eff_scale": 1.0}

    cos = float(torch.sum(d_f * dr_f).item() / (delta_norm * drift_norm + cfg.eps))

    if cfg.method == "exp_damp":
        out = d_f * w_exp
        return out, {"cos": cos, "ortho_frac": math.sqrt(max(0.0, 1.0 - cos * cos)), "eff_scale": w_exp}

    if cfg.method in ("ortho_stale", "ortho_nesterov"):
        # Unit server drift direction u = D / ||D||
        u = dr_f / (drift_norm + cfg.eps)
        proj = torch.sum(d_f * u)  # scalar <Delta, u>
        d_para = proj * u
        d_ortho = d_f - d_para

        # Core geometric rule:
        #   - If proj < 0 (stale worker trying to UNDO recent server progress): drop parallel component completely!
        #   - If proj >= 0 (redundant already-taken direction): damp parallel component by w_exp!
        #   - ALWAYS keep 100% of d_ortho (fresh orthogonal information learned on worker's shard)!
        if float(proj.item()) < 0.0:
            clean = d_ortho
        else:
            clean = d_ortho + (w_exp * d_para)

        ortho_frac = float(d_ortho.norm().item() / (delta_norm + cfg.eps))
        if cfg.method == "ortho_nesterov":
            # Gently downweight updates that were almost purely opposing/redundant (low ortho_frac & high lag)
            trust = min(1.0, 0.5 + 0.5 * ortho_frac) if lag > 0 else 1.0
            clean = clean * trust
        eff_scale = float(clean.norm().item() / (delta_norm + cfg.eps))
        return clean, {"cos": cos, "ortho_frac": ortho_frac, "eff_scale": eff_scale}

    if cfg.method == "dc_asgd":
        # Zheng et al. (ICML) Delay-Compensated Async SGD adapted to DiLoCo weight deltas:
        #   delta_dc = delta - lambda * (delta^2 * drift) / (||delta||_rms^2 + eps)
        # Compensates first-order curvature when server moved `drift = theta_t - theta_{t-lag}`
        # while softly damping extreme-lag noise!
        rms2 = float(d_f.pow(2).mean().item()) + cfg.eps
        # Clamp per-element curvature correction so it cannot flip sign past 0
        corr = cfg.dc_lambda * (d_f.pow(2) / rms2).clamp_max(4.0) * dr_f
        corr_norm = float(corr.norm().item())
        max_corr = 0.5 * delta_norm
        if corr_norm > max_corr and corr_norm > cfg.eps:
            corr = corr * (max_corr / corr_norm)
        # Mild sqrt damping (much gentler than exp_damp so slow workers keep contributing!)
        w_mild = 1.0 / math.sqrt(1.0 + float(lag) / max(1.0, cfg.half_steps))
        clean = (d_f - corr) * w_mild
        eff_scale = float(clean.norm().item() / (delta_norm + cfg.eps))
        return clean, {"cos": cos, "ortho_frac": math.sqrt(max(0.0, 1.0 - cos * cos)), "eff_scale": eff_scale}

    if cfg.method == "neuron_cos_gate":
        # SwiGLU-aware Per-Neuron Basis-Alignment Gating:
        # Measure how much each hidden neuron rotated between base_snap and master;
        # keep 100% of updates on stable neurons, smoothly damp updates on rotated neurons!
        # Works elementwise-row/col on 2D/3D tensors; falls back to mild lag damping on 1D params.
        w_mild = 1.0 / math.sqrt(1.0 + float(lag) / max(1.0, cfg.half_steps))
        if d_f.ndim == 3 and d_f.shape[-1] > 1:
            # gate_proj / up_proj [M, D, d_e] or down_proj [M, d_e, D]: gate along neuron axis
            # Use local alignment between delta and drift per slice along dim -1
            dot_n = (d_f * dr_f).sum(dim=-2, keepdim=True)
            n_d = d_f.norm(dim=-2, keepdim=True).clamp_min(cfg.eps)
            n_dr = dr_f.norm(dim=-2, keepdim=True).clamp_min(cfg.eps)
            c_n = (dot_n / (n_d * n_dr)).clamp(-1.0, 1.0)
            # Neurons where delta directly fights drift (c_n < 0) get strongly suppressed;
            # orthogonal/aligned neurons keep high weight!
            gate_n = torch.where(c_n < 0.0, (1.0 + c_n).clamp_min(0.0).pow(cfg.neuron_cos_power), torch.ones_like(c_n))
            clean = d_f * gate_n * w_mild
        else:
            clean = d_f * w_exp
        eff_scale = float(clean.norm().item() / (delta_norm + cfg.eps))
        return clean, {"cos": cos, "ortho_frac": math.sqrt(max(0.0, 1.0 - cos * cos)), "eff_scale": eff_scale}

    if cfg.method == "ties_stale":
        # Keep only top-(1 - trim) magnitudes and zero entries whose sign conflicts with strong drift!
        flat = d_f.abs().reshape(-1)
        k_trim = int(flat.numel() * cfg.ties_trim_frac)
        if k_trim > 0 and k_trim < flat.numel():
            thresh = torch.kthvalue(flat, k_trim).values
            mag_mask = d_f.abs() >= thresh
        else:
            mag_mask = torch.ones_like(d_f, dtype=torch.bool)
        # Conflict mask: where drift is active (> median |drift|) and delta opposes its sign
        dr_med = dr_f.abs().median()
        conflict = (dr_f.abs() > dr_med) & ((d_f * dr_f) < 0.0)
        keep = mag_mask & (~conflict)
        clean = torch.where(keep, d_f, torch.zeros_like(d_f)) * (0.5 + 0.5 * w_exp)
        eff_scale = float(clean.norm().item() / (delta_norm + cfg.eps))
        return clean, {"cos": cos, "ortho_frac": float(keep.float().mean().item()), "eff_scale": eff_scale}

    raise ValueError(f"Unknown staleness method: {cfg.method!r}")


class AsyncServerAggregator:
    """Simulated CrowdGPT/SENECA Parameter Server tracking snapshot history for lag-aware updates."""

    def __init__(
        self,
        initial_params: dict[str, torch.Tensor],
        cfg: StalenessConfig,
        max_history: int = 128,
    ):
        self.cfg = cfg
        self.max_history = int(max_history)
        self.step: int = 0
        self.outer_step: int = 0
        self.master: dict[str, torch.Tensor] = _clone_state_fp32(initial_params)
        self.ema_master: dict[str, torch.Tensor] = _clone_state_fp32(initial_params)
        self.velocity: dict[str, torch.Tensor] = {k: torch.zeros_like(v) for k, v in self.master.items()}
        self.adam_v: dict[str, torch.Tensor] = {k: torch.zeros_like(v) for k, v in self.master.items()}
        self._ema_norm: dict[str, float] = {}
        self._buf_accum: dict[str, torch.Tensor] = {k: torch.zeros_like(v) for k, v in self.master.items()}
        self._buf_count: int = 0
        self.history: dict[int, dict[str, torch.Tensor]] = {0: _clone_state_fp32(self.master)}
        self.stats_log: list[dict[str, float]] = []

    def eval_weights(self) -> dict[str, torch.Tensor]:
        """Returns Polyak EMA weights if enabled, otherwise live `self.master`."""
        return self.ema_master if self.cfg.polyak_ema_decay is not None else self.master

    def _apply_outer_step(self, update_map: dict[str, torch.Tensor]) -> None:
        self.outer_step += 1
        opt_mode = self.cfg.outer_opt
        if opt_mode == "sgd" and (self.cfg.method == "ortho_nesterov" or self.cfg.use_outer_nesterov):
            opt_mode = "nesterov"

        for k, clean in update_map.items():
            if opt_mode == "adamw":
                b1, b2 = self.cfg.adam_beta1, self.cfg.adam_beta2
                self.velocity[k].mul_(b1).add_(clean, alpha=1.0 - b1)
                self.adam_v[k].mul_(b2).addcmul_(clean, clean, value=1.0 - b2)
                m_hat = self.velocity[k] / (1.0 - b1 ** self.outer_step)
                v_hat = self.adam_v[k] / (1.0 - b2 ** self.outer_step)
                # Scale adaptive step by RMS of incoming clean delta so adam_lr stays dimension-invariant!
                step_dir = m_hat / (v_hat.sqrt() + self.cfg.adam_eps)
                target_rms = float(clean.pow(2).mean().sqrt().item())
                cur_rms = float(step_dir.pow(2).mean().sqrt().item()) + self.cfg.eps
                # Blend normalized AdamW direction with clean RMS scale controlled by outer_lr
                step_vec = step_dir * (min(self.cfg.adam_lr, target_rms / cur_rms * self.cfg.outer_lr) if self.cfg.adam_lr > 0 else (target_rms / cur_rms * self.cfg.outer_lr))
                self.master[k].add_(step_vec)
            elif opt_mode == "nesterov" and self.outer_step > self.cfg.nesterov_warmup_rounds:
                beta = self.cfg.nesterov_beta
                self.velocity[k].mul_(beta).add_(clean)
                update = clean + beta * self.velocity[k]
                self.master[k].add_(update, alpha=self.cfg.outer_lr)
            else:
                self.master[k].add_(clean, alpha=self.cfg.outer_lr)

            if self.cfg.polyak_ema_decay is not None:
                d_ema = float(self.cfg.polyak_ema_decay)
                # Bias-free ramp so early EMA tracks master quickly instead of lagging at Step 0
                eff_d = min(d_ema, (self.outer_step - 1) / float(self.outer_step + 1))
                self.ema_master[k].mul_(eff_d).add_(self.master[k], alpha=1.0 - eff_d)

    def flush_buffer(self) -> None:
        """Flushes any partial FedBuff accumulation before final eval."""
        if self._buf_count > 0:
            avg_map = {k: v / float(self._buf_count) for k, v in self._buf_accum.items()}
            self._apply_outer_step(avg_map)
            for v in self._buf_accum.values():
                v.zero_()
            self._buf_count = 0

    def checkout(self) -> tuple[int, dict[str, torch.Tensor]]:
        """Worker pulls current master weights & round index."""
        return self.step, _clone_state_fp32(self.master)

    def apply_delta(
        self,
        base_step: int,
        delta: dict[str, torch.Tensor],
        per_expert_axis0: bool = False,
    ) -> dict[str, float]:
        """Applies an asynchronously computed delta `theta_local - theta_{base_step}` to `self.master`."""
        lag = max(0, self.step - int(base_step))
        # Find exact snapshot at base_step (or oldest available)
        snap_step = base_step if base_step in self.history else min(self.history.keys())
        base_snap = self.history[snap_step]

        cos_list: list[float] = []
        ortho_list: list[float] = []
        scale_list: list[float] = []

        clean_map: dict[str, torch.Tensor] = {}
        for k, d_raw in delta.items():
            if k not in self.master:
                continue
            d_cpu = d_raw.detach().float().cpu()
            drift = self.master[k] - base_snap[k]

            # Optional Stale-Bomb Norm Clipping (caps oversized θ_0 cold-start deltas against fresh EMA norm!)
            d_norm = float(d_cpu.norm().item())
            if self.cfg.clip_stale_norm and d_norm > self.cfg.eps:
                if lag <= 2 or k not in self._ema_norm:
                    prev = self._ema_norm.get(k, d_norm)
                    self._ema_norm[k] = 0.7 * prev + 0.3 * d_norm
                else:
                    cap = self.cfg.stale_norm_mult * self._ema_norm[k]
                    if d_norm > cap:
                        d_cpu = d_cpu * (cap / (d_norm + self.cfg.eps))

            # Optional Router-Lag Shield: steeper half-life for router keys/biases!
            eff_cfg = self.cfg
            if self.cfg.router_half_steps is not None and "router." in k:
                eff_cfg = StalenessConfig(**{**self.cfg.__dict__, "half_steps": self.cfg.router_half_steps})

            if per_expert_axis0 and d_cpu.ndim >= 2 and d_cpu.shape[0] > 1:
                slices = []
                for e in range(d_cpu.shape[0]):
                    c_e, diag = project_stale_delta(d_cpu[e], drift[e], lag, eff_cfg)
                    slices.append(c_e)
                    if d_cpu[e].norm().item() > 1e-8:
                        cos_list.append(diag["cos"])
                        ortho_list.append(diag["ortho_frac"])
                        scale_list.append(diag["eff_scale"])
                clean = torch.stack(slices, dim=0)
            else:
                clean, diag = project_stale_delta(d_cpu, drift, lag, eff_cfg)
                cos_list.append(diag["cos"])
                ortho_list.append(diag["ortho_frac"])
                scale_list.append(diag["eff_scale"])

            clean_map[k] = clean

        buf_sz = max(1, int(self.cfg.buffer_size))
        if buf_sz == 1:
            self._apply_outer_step(clean_map)
        else:
            for k, c in clean_map.items():
                self._buf_accum[k].add_(c)
            self._buf_count += 1
            if self._buf_count >= buf_sz:
                # FedBuff averages buffered deltas and scales by sqrt(buf_sz) to preserve effective progress!
                scale_b = 1.0 / math.sqrt(float(self._buf_count))
                avg_map = {k: v * scale_b for k, v in self._buf_accum.items()}
                self._apply_outer_step(avg_map)
                for v in self._buf_accum.values():
                    v.zero_()
                self._buf_count = 0

        self.step += 1
        self.history[self.step] = _clone_state_fp32(self.master)
        # Prune old snapshots beyond max_history
        if len(self.history) > self.max_history:
            oldest = min(self.history.keys())
            del self.history[oldest]

        summary = {
            "server_step": float(self.step),
            "lag": float(lag),
            "mean_cos": round(sum(cos_list) / max(1, len(cos_list)), 4),
            "mean_ortho_frac": round(sum(ortho_list) / max(1, len(ortho_list)), 4),
            "mean_eff_scale": round(sum(scale_list) / max(1, len(scale_list)), 4),
        }
        self.stats_log.append(summary)
        return summary
