"""Track 1A (Crowd-v1.8 Optimizer Lab): Muon & NorMuon vs. AdamW under Heterogeneous Async Staleness!

Tests the #1 open SOTA optimizer question for decentralized CrowdGPT training on TWO regimes:

Part 1 — Real 1B Crowd-v1.7 Frozen-Anchor Expert (EXACT Stage 2A CRN Schedule! 48 rounds x 8 steps = 1.573M
German/Replay tokens, 1x/4x/12x 6-GPU fleet, max_lag=31 — direct apples-to-apples against our verified
AdamW baselines: `sync_adamw = 194.73`, `async_exp_damp = 207.73`, `fixed_h_full_mv_carry = 207.57`!):
  1. `sync_muon_local`          — Synchronous Local Muon (lag=0 oracle: does Muon beat 194.73?!)
  2. `async_muon_local_exp`     — Heterogeneous Async Local Muon + exp_damp (no carry)
  3. `async_muon_full_carry`    — Heterogeneous Async Local Muon + persistent momentum carry + exp_damp
  4. `async_normuon_full_carry` — Heterogeneous Async Local NorMuon (per-row adaptive) + carry + exp_damp
  5. `async_adamw_outer_muon`   — Heterogeneous Async Local AdamW + Server-Side Outer-Muon (Newton-Schulz!)
  6. `async_muon_inner_outer`   — Heterogeneous Async Local Muon + Server-Side Outer-Muon!

Part 2 — Dense 85M Crowd-v1.7 Pretraining from Scratch (Sync vs 1x/4x/12x Async, max_lag=31):
  Compares `sync_adamw`, `sync_muon`, `async_adamw_exp`, `async_muon_exp`, `async_normuon_exp`,
  and `async_adamw_outer_muon` on full Dense v1.7 (Entry + Looped DeltaNet/GQA Core + Exit + Engram)!
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from crowd_moe import (
    CrowdV17Anchor,
    CrowdV17Config,
    CrowdV17DeltaMoE,
    DeltaExpertConfig,
    GpuFileLock,
)
from crowd_moe.muon import (
    MuonHybridOptimizer,
    build_muon_groups_for_dense,
    build_muon_groups_for_moe,
    outer_muon_step,
)
from crowd_moe.staleness import AsyncServerAggregator, StalenessConfig, project_stale_delta
from bench.data import Uint16ShardStream, sample_mixed_batch
from bench.run_v17_1b_test import evaluate_all, load_1b_anchor
from bench.run_staleness_lab import (
    _extract_delta_params,
    _load_delta_params,
    build_heterogeneous_schedule,
    run_local_worker_steps,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 1A: Async Muon / NorMuon vs AdamW Lab.")
    p.add_argument("--part", choices=["1b_moe", "85m_dense", "both"], default="1b_moe")
    p.add_argument("--anchor-model", type=str, default="/home/drluc/.local/share/seneca-lab/full-4.3/model/model_bf16.safetensors")
    p.add_argument("--anchor-engram", type=str, default="/home/drluc/.local/share/seneca-lab/full-4.3/model/engram_bf16.safetensors")
    p.add_argument("--data-dir", type=str, default="runs/domains_65k_big")
    p.add_argument("--domain", type=str, default="german")
    p.add_argument("--rounds", type=int, default=48)
    p.add_argument("--local-steps", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--muon-lr", type=float, default=1.5e-3, help="RMS-matched Muon LR (Moonlight 0.2*sqrt(max) scaling)")
    p.add_argument("--adam-lr", type=float, default=6e-4)
    p.add_argument("--outer-lr", type=float, default=0.75)
    p.add_argument("--half-steps", type=float, default=12.0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gpu-lock-dir", type=str, default="/home/drluc/seneca-v17-falcon")
    p.add_argument("--out-dir", type=str, default="runs/v18_track1a_async_muon")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _run_muon_moe_worker(
    moe: CrowdV17DeltaMoE,
    base_weights: dict[str, torch.Tensor],
    batches: list[tuple[torch.LongTensor, torch.Tensor]],
    muon_lr: float,
    adam_lr: float,
    device: torch.device,
    dtype: torch.dtype,
    normuon: bool = False,
    carry_store: dict[str, dict[str, Any]] | None = None,
    m_decay: float = 0.5,
) -> dict[str, torch.Tensor]:
    _load_delta_params(moe, base_weights)
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
    p_to_name = {p: n for n, p in moe.delta_banks.named_parameters()}
    groups = build_muon_groups_for_moe(
        moe, muon_lr=muon_lr, gate_lr=adam_lr * 1.5, router_lr=adam_lr * 3.0, weight_decay=0.01, normuon=normuon
    )
    opt = MuonHybridOptimizer(groups)

    if carry_store is not None and len(carry_store) > 0:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and name in carry_store:
                    saved = carry_store[name]
                    st: dict[str, Any] = {"step": saved["step"]}
                    if "momentum_buffer" in saved:
                        st["momentum_buffer"] = saved["momentum_buffer"].to(device=p.device, dtype=torch.float32) * m_decay
                    if "row_v" in saved:
                        st["row_v"] = saved["row_v"].to(device=p.device, dtype=torch.float32).clone()
                    if "exp_avg" in saved:
                        st["exp_avg"] = saved["exp_avg"].to(device=p.device, dtype=torch.float32) * m_decay
                    if "exp_avg_sq" in saved:
                        st["exp_avg_sq"] = saved["exp_avg_sq"].to(device=p.device, dtype=torch.float32).clone()
                    opt.state[p] = st

    moe.train()
    for bx, bmask in batches:
        bx, bmask = bx.to(device), bmask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            out = moe(bx, labels=bx, return_logits=False, domain_targets=bmask, router_loss_weight=0.35)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(moe.delta_banks.parameters(), 1.0)
        opt.step()

    if carry_store is not None:
        for group in opt.param_groups:
            for p in group["params"]:
                name = p_to_name.get(p)
                if name and p in opt.state:
                    st = opt.state[p]
                    pack: dict[str, Any] = {"step": st["step"]}
                    for key in ("momentum_buffer", "row_v", "exp_avg", "exp_avg_sq"):
                        if key in st:
                            pack[key] = st[key].detach().float().cpu().clone()
                    carry_store[name] = pack

    after = _extract_delta_params(moe)
    del opt
    return {k: (after[k] - base_weights[k]) for k in base_weights}


def run_part_1b_moe(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    schedule = build_heterogeneous_schedule(args.rounds, seed=args.seed)
    cfg = CrowdV17Config()
    anchor = load_1b_anchor(cfg, args.anchor_model, args.anchor_engram, device, dtype, engram_cpu_offload=False)

    # EXACT SAME CRN batches as Stage 2A (`sync_adamw=194.73`, `exp_damp=207.73`, `fixed_h_full_mv_carry=207.57`!)
    dom_stream = Uint16ShardStream(data_dir / f"{args.domain}_train.bin", seq_len=args.seq_len, seed=args.seed)
    gen_stream = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed + 99)
    round_batches = [
        [sample_mixed_batch(dom_stream, gen_stream, args.batch_size, domain_ratio=0.80) for _ in range(args.local_steps)]
        for _ in range(args.rounds)
    ]
    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=args.eval_batches)
        for d in (args.domain, "general")
    }

    torch.manual_seed(args.seed + 777)
    dcfg = DeltaExpertConfig(
        expert_dim=512, num_local_experts=1, top_k=1,
        routing_mode="cosine_sigmoid", null_threshold=0.5,
        per_loop_alpha=True, anchor_dropout_p=0.15, init_mode="zero_down", init_alpha=1.0,
    )
    moe = CrowdV17DeltaMoE(anchor, dcfg, freeze_anchor=True)
    moe.delta_banks.to(device=device, dtype=dtype)
    for b in moe.delta_banks.values():
        b.alpha.data = b.alpha.data.float()
        b.router.keys.data = b.router.keys.data.float()
        b.router.bias.data = b.router.bias.data.float()
    moe.gradient_checkpointing_enable()
    init_state = _extract_delta_params(moe)

    eval_ckpts = {args.rounds // 3, (2 * args.rounds) // 3, args.rounds}
    methods = [
        # (name, is_sync, inner_mode, carry, outer_muon)
        ("sync_muon_local", True, "muon", False, False),
        ("async_muon_local_exp", False, "muon", False, False),
        ("async_muon_full_carry", False, "muon", True, False),
        ("async_normuon_full_carry", False, "normuon", True, False),
        ("async_adamw_outer_muon", False, "adamw", False, True),
        ("async_muon_inner_outer", False, "muon", True, True),
    ]

    out_res: dict[str, Any] = {
        "reference_adamw": {"sync_adamw": 194.73, "async_exp_damp": 207.73, "fixed_h_full_mv_carry": 207.57},
        "methods": {},
    }

    for name, is_sync, inner_mode, use_carry, use_outer_m in methods:
        print(f"\n=== Track 1A (1B MoE): {name} ===", flush=True)
        master = {k: v.clone() for k, v in init_state.items()}
        vel = {k: torch.zeros_like(v) for k, v in init_state.items()}
        history: dict[int, dict[str, torch.Tensor]] = {0: {k: v.clone() for k, v in master.items()}}
        carries = {wid: {} for wid in range(6)} if use_carry else None
        scfg = StalenessConfig(method="naive_async" if is_sync else "exp_damp", half_steps=args.half_steps, outer_lr=args.outer_lr)
        curve = []
        t0 = time.perf_counter()

        for r_idx, ev_item in enumerate(schedule):
            wid = ev_item["worker_id"]
            co = r_idx if is_sync else ev_item["checkout_step"]
            lag = r_idx - co
            prog = r_idx / max(1, args.rounds)
            decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            cur_adam_lr = args.adam_lr * decay
            cur_muon_lr = args.muon_lr * decay

            base_w = history[co]
            if inner_mode == "adamw":
                delta = run_local_worker_steps(moe, base_w, round_batches[r_idx], cur_adam_lr, device, dtype)
            else:
                delta = _run_muon_moe_worker(
                    moe, base_w, round_batches[r_idx], cur_muon_lr, cur_adam_lr, device, dtype,
                    normuon=(inner_mode == "normuon"),
                    carry_store=(carries[wid] if carries is not None else None),
                )

            # Lag-damp delta cleanly
            clean_d: dict[str, torch.Tensor] = {}
            for k, d_t in delta.items():
                drift = master[k] - base_w[k]
                c_t, _ = project_stale_delta(d_t, drift, lag, scfg)
                clean_d[k] = c_t

            if use_outer_m:
                outer_muon_step(
                    master, vel, clean_d, outer_lr=args.outer_lr, beta=0.50,
                    use_outer_muon=True, step_idx=r_idx + 1, warmup_rounds=4, device=device,
                )
            else:
                for k, c_t in clean_d.items():
                    master[k].add_(c_t, alpha=args.outer_lr)

            step_num = r_idx + 1
            history[step_num] = {k: v.clone() for k, v in master.items()}

            if step_num in eval_ckpts:
                _load_delta_params(moe, master)
                ev = evaluate_all(moe, eval_sets, device, dtype)
                pt = {
                    "round": step_num,
                    "dom_ce": ev[args.domain]["ce"],
                    "dom_ppl": ev[args.domain]["ppl"],
                    "gen_ce": ev["general"]["ce"],
                    "gen_null_pct": ev["general"]["null_pct"],
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                curve.append(pt)
                print(
                    f"[{name:25s} r={step_num:2d}/{args.rounds}] {args.domain}: CE={pt['dom_ce']:.4f} (PPL {pt['dom_ppl']}) | "
                    f"gen: CE={pt['gen_ce']:.4f} (null={pt['gen_null_pct']}%)",
                    flush=True,
                )

        out_res["methods"][name] = {"curve": curve, "final": curve[-1]}

    return out_res


def _extract_full_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}


def _load_full_state(model: torch.nn.Module, st: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        sd = model.state_dict()
        for k, v in st.items():
            if k in sd:
                sd[k].copy_(v.to(device=sd[k].device, dtype=sd[k].dtype))


def run_part_85m_dense(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Dense 85M Crowd-v1.7 Pretraining from Scratch: Sync vs 1x/4x/12x Async (AdamW vs Muon vs NorMuon vs Outer-Muon)."""
    data_dir = Path(args.data_dir)
    n_rounds = 60  # 60 x 8 x 4 x 1024 = 1.97M tokens per full dense run (~2.5 min each on R9700!)
    schedule = build_heterogeneous_schedule(n_rounds, seed=args.seed)

    cfg = CrowdV17Config(
        vocab_size=65536, hidden_size=512, intermediate_size=1408,
        num_attention_heads=8, num_key_value_heads=2, head_dim=64,
        num_entry_layers=3, num_core_layers=4, num_exit_layers=3,
        num_loops=2, max_loops=3, deltanet_full_every=4,
        engram_buckets=65537, engram_dim=256, engram_layer=2,
    )
    torch.manual_seed(args.seed + 1000)
    model = CrowdV17Anchor(cfg).to(device=device, dtype=dtype)
    model.set_engram_cpu_offload(False)
    init_state = _extract_full_state(model)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Track 1A Part 2: Dense {n_params/1e6:.1f}M Crowd-v1.7 Pretraining ({n_rounds} rounds x 8 steps) ===", flush=True)

    gen_s = Uint16ShardStream(data_dir / "general_train.bin", seq_len=args.seq_len, seed=args.seed)
    code_s = Uint16ShardStream(data_dir / "code_train.bin", seq_len=args.seq_len, seed=args.seed + 5)
    round_batches = [
        [sample_mixed_batch(code_s, gen_s, args.batch_size, domain_ratio=0.35)[0] for _ in range(args.local_steps)]
        for _ in range(n_rounds)
    ]
    eval_sets = {
        d: Uint16ShardStream(data_dir / f"{d}_val.bin", seq_len=args.seq_len, seed=9999).sequential_batches(args.batch_size, max_batches=12)
        for d in ("general", "code")
    }
    use_amp = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)

    methods = [
        ("dense_sync_adamw", True, "adamw", False),
        ("dense_sync_muon", True, "muon", False),
        ("dense_sync_normuon", True, "normuon", False),
        ("dense_async_adamw_exp", False, "adamw", False),
        ("dense_async_muon_exp", False, "muon", False),
        ("dense_async_normuon_exp", False, "normuon", False),
        ("dense_async_adamw_outer_muon", False, "adamw", True),
    ]

    res: dict[str, Any] = {"params_m": round(n_params / 1e6, 2), "rounds": n_rounds, "methods": {}}
    eval_ckpts = {n_rounds // 2, n_rounds}

    for name, is_sync, inner_mode, use_outer_m in methods:
        print(f"\n--- Dense 85M Method: {name} ---", flush=True)
        master = {k: v.clone() for k, v in init_state.items()}
        vel = {k: torch.zeros_like(v) for k, v in init_state.items()}
        history = {0: {k: v.clone() for k, v in master.items()}}
        scfg = StalenessConfig(method="naive_async" if is_sync else "exp_damp", half_steps=12.0, outer_lr=0.80)
        t0 = time.perf_counter()
        curve = []

        for r_idx, ev_item in enumerate(schedule):
            co = r_idx if is_sync else ev_item["checkout_step"]
            lag = r_idx - co
            base_w = history[co]
            _load_full_state(model, base_w)

            prog = r_idx / float(n_rounds)
            mult = min(1.0, (r_idx + 1) / 6.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            if inner_mode == "adamw":
                opt = torch.optim.AdamW(model.parameters(), lr=8e-4 * mult, betas=(0.9, 0.95), weight_decay=0.05)
            else:
                groups = build_muon_groups_for_dense(
                    model, muon_lr=3.0e-3 * mult, adam_lr=8e-4 * mult, engram_lr=4e-3 * mult,
                    weight_decay=0.05, normuon=(inner_mode == "normuon"),
                )
                opt = MuonHybridOptimizer(groups)

            model.train()
            for bx in round_batches[r_idx]:
                bx = bx.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                    out = model(bx, labels=bx, return_logits=False, run_mtp=False)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            after = _extract_full_state(model)
            clean_d = {}
            for k in master:
                d_t = after[k] - base_w[k]
                drift = master[k] - base_w[k]
                c_t, _ = project_stale_delta(d_t, drift, lag, scfg)
                clean_d[k] = c_t

            if use_outer_m:
                outer_muon_step(master, vel, clean_d, outer_lr=0.80, beta=0.50, use_outer_muon=True, step_idx=r_idx + 1, warmup_rounds=4, device=device)
            else:
                for k, c_t in clean_d.items():
                    master[k].add_(c_t, alpha=0.80)

            step_num = r_idx + 1
            history[step_num] = {k: v.clone() for k, v in master.items()}
            del opt

            if step_num in eval_ckpts:
                _load_full_state(model, master)
                ev = evaluate_all(model, eval_sets, device, dtype)
                pt = {"round": step_num, "gen_ce": ev["general"]["ce"], "gen_ppl": ev["general"]["ppl"], "code_ce": ev["code"]["ce"], "code_ppl": ev["code"]["ppl"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                curve.append(pt)
                print(f"[{name:29s} r={step_num:2d}/{n_rounds}] gen: CE={pt['gen_ce']:.4f} (PPL {pt['gen_ppl']}) | code: CE={pt['code_ce']:.4f} (PPL {pt['code_ppl']})", flush=True)

        res["methods"][name] = {"curve": curve, "final": curve[-1]}

    return res


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    gpu_idx = (device.index or 0) if device.type == "cuda" else None
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = GpuFileLock(args.gpu_lock_dir, gpu_idx, wait=True) if (args.gpu_lock_dir and gpu_idx is not None) else nullcontext()

    out_all: dict[str, Any] = {"config": vars(args)}
    with lock_ctx:
        if args.part in ("1b_moe", "both"):
            out_all["part1_1b_moe"] = run_part_1b_moe(args, device, dtype)
        if args.part in ("85m_dense", "both"):
            out_all["part2_85m_dense"] = run_part_85m_dense(args, device, dtype)

    out_p = out_dir / f"track1a_async_muon_{args.part}.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\n=== SAVED TRACK 1A RESULTS TO {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
