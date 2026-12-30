# Crowd-v1.8 & Rust v2 Engine — Autonomous Tandem Sprint Report (Option D)

**Sprint Window:** 2026-12-29 22:05 CET → 2026-12-30 ~11:45 CET  
**Lead / Single-Writer:** Antigravity (Neon)  
**Advisor / Red-Team:** Astra 6.3 (`from_astra/001..010`, `idea_001..019`, `final_review_reply.md`; Decisions `#000–#016`)  
**Hardware:** `lucsaiserver` — Dual AMD Radeon AI PRO R9700 32 GB (ROCm 7.2.3), 48 CPU threads, 128 GB ECC RAM  
**Evaluated Code Revisions (`main` Untouched):**
- `crowd-moe-lab@research/v18-tandem`: **`6e7d4ca`** (**20/20 Python invariants PASS**)
- `crowdgpt-v2@research/tandem-v18-rust-v2`: **`dd51b43`** (**79 Rust workspace tests passed, 0 failed**, `ALL_DIAG_V18_GATES_PASS`, `ALL_CG_STRESS_R9700_PASS`)  
*(Report-publication commits are recorded separately from the evaluated code revisions.)*

---

## Executive Summary

Over one continuous dual-GPU autonomous tandem sprint, we investigated, implemented, red-teamed, and hardware-verified three tightly linked pillars for CrowdGPT's next generation (**Crowd-v1.8** + **Pure-Rust `crowdgpt-v2`**). The **research sprint is complete and verified**; live mixed-fleet production deployment remains gated on the four explicit release prerequisites in Section 5.

1. **Track 1A — Staleness-Resilient Async Optimizers (5 controlled studies across 85M Dense and Real 1B Crowd-v1.7 MoE, 2 seeds, 2 schedules):**
   - **Local Muon / NorMuon** consistently reduces the `async − fresh_damped` residual (`G_dir`) across every real 1B MoE run (**`-23.9%` to `-60.3%`** across `stress_31` & `rust_v2_8`, `seed=42` & `seed=137`) and improves absolute async German CE over matched `adamw_fresh`:
     - Stateless `muon_fresh` vs `adamw_fresh`: **`-55.49 mnat`** (`stress_31 s42`), **`-12.05 mnat`** (`rust_v2_8 s42`), **`-21.52 mnat`** (`rust_v2_8 s137`).
     - Stateless `normuon_fresh` vs `adamw_fresh`: **`-15.70 mnat`** (`rust_v2_8 s42`), **`-24.39 mnat`** (`rust_v2_8 s137`).
     - Carried `normuon_carried` vs matched `adamw_carried`: **`-108.83 mnat` (`-21.51 PPL`)** on `stress_31 s42` and **`-94.81 mnat` (`-19.80 PPL`)** on `rust_v2_8 s137`; vs `adamw_fresh` on `rust_v2_8 s42` (where no carried AdamW arm was run): **`-65.3 mnat` (`-13.34 PPL`)**.
   - **Schedule sensitivity (`rust_v2_8` vs `stress_31`):** Under `rust_v2_8`'s steeper exponential damping (`2^(-lag/3)`, unweighted `mean(w_r) = 0.5047 / 0.5370`, LR-weighted `0.5139 / 0.5416` vs `stress_31`'s `2^(-lag/12)` `0.8329 / 0.8431`), stateless Muon/NorMuon incur a larger `fresh_damped − sync` penalty (`G_step`) than AdamW, increasing `G_total` by `+10.1` to `+21.7 mnat` despite cutting `G_dir` by `-23.9%` to `-50.2%` and winning absolute async German CE.
   - **Server Outer-Muon (`NS5`) vs norm-matched Outer-Momentum (`O(N)`):** On Local AdamW, `outer_muon_ns` improves German CE under both sync and async on 1B MoE (`-23.7` to `-28.9 mnat`; lag interaction `-5.17 mnat` on `s42`, `+0.48 mnat` on `s137`), while on 85M Dense `rust_v2_8 s137` it shows **`+78.2 mnat` Gen / `+79.2 mnat` Code worse interaction under async** (Code benefits less under async and General is `+3.8 mnat` worse than outer momentum). Thus the data show **no consistent additional Server-NS benefit specific to staleness/lag**. For stateless `Layer3SpotAudit`-compatible research deployments, `normuon_fresh + outer_mom_no_ns` eliminates server NS5 compute completely (winning `-19.54 mnat` German / trading `+2.6 mnat` General vs `adamw_fresh + outer_muon_ns` on `s137`, while reversing to `+2.09 mnat` German / `+3.2 mnat` General behind on `s42`).

2. **Track 1B/1C — Crowd-v1.8 Architecture & Agentic Recall (7-arm `seed=42` sweep + held-out 6-arm `seed=137` factorial on disjoint 80-doc code panel):**
   - **`v18-gated` (`G = arm1_gqa_gate`, `+0.028%` 89M / `+0.052%` 1B core params):** Replicated cross-seed general-LM winner (`-54.1` to `-119.6 mnat` `seed=137`, weighted **`-66.615 mnat`** vs `v1.7`; `-73` to `-134 mnat` `seed=42`), crosses all four `v1.7` 20M CE targets at `17.0M` tokens (`1,588.6s` vs `1,921.8s` on the 20M LR schedule), and shows `+349 mnat` frozen-network CE collapse under MSE-optimal static `c*`. Strictly honoring Astra's pre-registered 3-gate rule (prospective for `G+3`, retrospective for `G+5`), **`v18-gated` is retained as the conservative default `Crowd-v1.8` LM reference** alongside `arm0_v17_base` control.
   - **`v18-gated-258` (`G+3 = arm1_gqa_gate + arm3_core_258`, `-0.64M` fewer 89M / `-5.58M` fewer 1B params, `-733 MiB` VRAM):** Top scaling-run LM replication candidate — improves every real split vs `v1.7` (`-101.9` Gen / `-125.7` Code / `-82.2` Math / `-188.3` DE mnat, weighted **`-114.520 mnat` vs `v1.7`, `-47.905 mnat` vs `G`**; interaction vs pure sum is **`+8.180 mnat`** diminishing returns overall, with `-15.3 mnat` super-additivity on Code only), crosses all four `v1.7` 20M targets at **`16.0M` tokens (`1,569.1s`)**, and saves **`2.59 GiB` VRAM** combined with GPU NorMuon (`17.20 GiB` total). Failed prospective Gate 2 retrieval limits (`Δ4k_NLL = +1.965 nat > +0.50`, higher `NONE` FPR) and Gate 1's `N=80` Code80 span noninferiority lower bound (`-0.260 < -0.10`), so it advances for larger-budget native-4k LM replication rather than replacing `G` today.
   - **`arm3_core_258` standalone (`A`, `-0.67M` 89M / `-5.95M` 1B params):** Highest observed on selected retrieval endpoints (`overwrite EM = 67.19%` vs `B` `37.50%`, exact two-sided McNemar `p = 0.000066`; `K32=40.62%`, `overwrite joint=45.31%`, `comp_all4=9/48`, real `Code80 dNLL=+2.3924`) while beating `v1.7` on all 4 CE splits (`-56.085 mnat` weighted) — retained as the ungated retrieval comparator.
   - **`arm5_loop_local_to_global` (`W=512→0`):** Did not replicate `seed=42` 1k recall on `seed=137`, hurt standalone CE (`+3.2` to `+20.1 mnat`), retained a `+11.20 pp CI [+3.12, +19.27]` residual window edge (6× smaller than `arm6`'s `+66.4 pp` cliff), and `G+5` failed Gates 1 & 2.

3. **Track 2 — `crowdgpt-v2` Pure-Rust Burn 0.22 + CubeCL 0.11 Engine (Real R9700 ROCm Verification):**
   - **All Option-A MoE P0 bugs fixed** (`FullAnchor` bitwise freeze incl. Engram, `CosineSigmoid` + `ZeroDown` + `CoreAndExit` + `per_loop_alpha` + `load_bias` + `max_gate_sum`, CoW `Arc` snapshots, `idea_002` stale-zero velocity guard, `deltanet_f64_ref` exact FP64 verifier).
   - **Full `Crowd-v1.8` kernel & optimizer suite verified on R9700 ROCm (`ALL_DIAG_V18_GATES_PASS`):**
     - Mixed BF16-WMMA / FP32-dest Newton-Schulz (`idea_012`): **`71.2×` lower rank-1 error** (`0.7318 → 0.0103`), **`6.52×` paired warm optimizer speedup** (`2,468.7 → 378.8 ms` on the paired `de5d9bc` bench; `382.04 ms` / `6.46×` on the later 3-cycle bench).
     - 3-kernel fused GPU NorMuon row-variance CustomOp + folded RMS scaling: `max_dW = 3.31e-8`, `0.00` BF16 diff, composed tall `4352×1536` 3-step `cos = 0.999970` + `row0+row1+row2=PASS`.
     - **Combined Real 1B R9700 3-cycle (`B=2, T=2048, BF16, accum=8, 0 overflows`):** `v1.8-gated + gpu-normuon-fp32` achieves **`5,415.0 true_cycle tok/s` (`92.55%` of `v1.7+AdamW`, `17.58 GiB` VRAM = `-2.21 GiB`)**; `v1.8-gated-258 + gpu-normuon-fp32` achieves **`5,464.3 true_cycle tok/s` (`93.39%`, `17.20 GiB` VRAM = `-2.59 GiB`)**.
     - Fused `v1.8` GQA output gate (`0.00` BF16 `dY/dA`) and tile-aligned sliding-window GQA (`eO=0.00`, `rel_dQ=0.0001` analytic GPU VJP; standalone `1×4096` step throughput `+1.25%` faster than `v1.7` even with GQA gate enabled).
   - **Security & Distributed Integrity Hardening (`idea_013`, `Layer3SpotAudit` bug catch, `idea_016`, 8-hop `audit-chain`):**
     - Caught a live bug on R9700 where `Layer3SpotAudit` rejected honest Muon work (`spot_audit_cosine = 0.50855 < 0.95`) because `cg-agg` replayed with default AdamW; wired `--optim` parity across `cg-agg`/`cg-client`/`cg-stress`, restoring forced Option-A end-to-end R9700 smoke cosines to **`0.96663` (Muon)** and **`0.97644` (NorMuon)** (`4/4` poisoning blocked; `global_step`, `embed_tokens.weight`, and `norm.weight` unchanged).
     - Implemented fail-closed selected Layer-3 deferral (`idea_016`: `Deferred` leaves the submission pending on that tick with zero merge, zero credit, and zero trust penalty) + 4× overflow-rewind parity (`cg-verify` 5/5 PASS) and strict worker/checkpoint `model_spec_sha256` binding (`idea_013`).
     - Reconstructed 8-hop `CGPT2` INT4 diff-chain vs full-BF16 checkout replay at `H=8` (`Option-A 100M`, `host-normuon-fp32` with R9700 model compute): `cos1 = 1.000000` (direction match to displayed precision), `cos2 = 0.97859` (upload INT4 compression), reconstructed Layer-3 score **`0.97425` (0 hops) / `0.96860` (8 hops, `+0.01860` headroom over `0.95`)**.

---

## 1. Track 1A — Async Muon / NorMuon / Server Outer-Muon (`crowd-moe-lab@research/v18-tandem`, `6e7d4ca`)

All runs use `fp32_master`, exact 1.0× matched router/alpha LRs across optimizers, paired RNG/batch streams, `fresh_damped` isolation (`G_total = G_step + G_dir`, where `G_dir = async − fresh_damped` is the exact residual difference), and norm-matched server outer momentum vs server Outer-Muon (`NS5`, normalizing eligible active matrix slices after warmup).

### 1.1 Exact Exponential Nominal Damping Table (Verified Against All 5 Archived JSONs)

Both `stress_31` and `rust_v2_8` use exponential nominal staleness damping `w_r = 2^(-lag_r / half_steps)` (with a negligible-drift bypass check in async `staleness.py`). Zero-based round LR weights are `a_r = 0.625 + 0.375 cos(πr/R)` for 1B MoE (`Σa = 30.375`) and `a_r = min(1, (r+1)/6) × (0.6 + 0.4 cos(πr/R))` for 85M Dense (`R = 48`):

| Run (`fp32_master`, `R=48`, `local_steps=8`) | Nominal `w_r` | `max_lag` / `mean_lag` / `dropped` | Unweighted `mean(w_r)` | LR-Weighted `Σa_r w_r / Σa_r` |
|---|---|---|---:|---:|
| `1b_moe_stress_31_s42` | `2^(-lag/12)` | `31` / `3.90` / `0` | `0.832912` | `0.843064` |
| `1b_moe_rust_v2_8_s42` (Bridge) | `2^(-lag/3)` (drop `lag>8`) | `7` / `3.02` / `8` | `0.536987` | `0.541551` |
| `1b_moe_rust_v2_8_s137` (Held-Out) | `2^(-lag/3)` (drop `lag>8`) | `8` / `3.42` / `6` | `0.504678` | `0.513909` |
| `85m_dense_stress_31_s42` | `2^(-lag/12)` | `31` / `3.90` / `0` | `0.832912` | `0.833120` |
| `85m_dense_rust_v2_8_s137` | `2^(-lag/3)` (drop `lag>8`) | `8` / `3.42` / `6` | `0.504678` | `0.489988` |

### 1.2 Real 1B Crowd-v1.7 MoE — Inner Arms (German Domain Val PPL / CE & Residual Decomposition)

| Run | Arm | Sync PPL (CE) | Fresh-Damped PPL (CE) | Async PPL (CE) | `G_tot` (nat) | `G_step` (nat) | `G_dir` (nat, Δ vs ref) | Async CE Δ vs ref (`mnat`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stress_31 s42` | `adamw_fresh` | 194.52 (5.2705) | 197.61 (5.2863) | 207.32 (5.3343) | +0.0638 | +0.0158 | +0.0480 (fresh ref) | ref |
| `stress_31 s42` | `adamw_carried` | 194.94 (5.2727) | 198.14 (5.2890) | 208.59 (5.3404) | +0.0677 | +0.0163 | +0.0514 (carried ref) | ref |
| `stress_31 s42` | `muon_fresh` | 188.18 (5.2374) | 192.04 (5.2577) | 196.13 (5.2788) | +0.0414 | +0.0203 | **+0.0211 (-56.0% vs fresh)** | **−55.49** vs fresh |
| `stress_31 s42` | `muon_carried` | 180.81 (5.1974) | 183.30 (5.2111) | 187.29 (5.2326) | +0.0352 | +0.0137 | **+0.0215 (-58.2% vs carried)** | **−107.77** vs carried |
| `stress_31 s42` | `normuon_carried` | **180.79 (5.1973)** | 183.32 (5.2112) | **187.08 (5.2316)** | **+0.0343** | +0.0139 | **+0.0204 (-60.3% vs carried)** | **−108.83 (−21.51 PPL)** vs carried |
| `rust_v2_8 s42` | `adamw_fresh` | 194.52 (5.2705) | 204.54 (5.3208) | 211.15 (5.3526) | +0.0821 | +0.0503 | +0.0318 (fresh ref) | ref |
| `rust_v2_8 s42` | `muon_fresh` | 188.04 (5.2367) | 203.63 (5.3163) | 208.62 (5.3405) | +0.1038 | +0.0796 | **+0.0242 (-23.9% vs fresh)** | **−12.05** vs fresh |
| `rust_v2_8 s42` | `normuon_fresh` | 188.11 (5.2370) | 203.36 (5.3150) | 207.86 (5.3369) | +0.0999 | +0.0780 | **+0.0219 (-31.1% vs fresh)** | **−15.70** vs fresh |
| `rust_v2_8 s42` | `muon_carried` | 181.68 (5.2022) | 193.52 (5.2654) | 197.78 (5.2872) | +0.0850 | +0.0632 | +0.0218 (-31.4% vs **fresh**) | −65.4 (−13.37 PPL) vs **fresh** |
| `rust_v2_8 s42` | `normuon_carried` | **181.60 (5.2018)** | 193.55 (5.2655) | **197.81 (5.2873)** | +0.0855 | +0.0637 | +0.0218 (-31.4% vs **fresh**) | −65.3 (−13.34 PPL) vs **fresh** |
| `rust_v2_8 s137` | `adamw_fresh` | 191.52 (5.2550) | 204.81 (5.3221) | 213.72 (5.3647) | +0.1097 | +0.0671 | +0.0426 (fresh ref) | ref |
| `rust_v2_8 s137` | `adamw_carried` | 193.31 (5.2643) | 209.40 (5.3442) | 218.90 (5.3886) | +0.1243 | +0.0799 | +0.0444 (carried ref) | ref |
| `rust_v2_8 s137` | `muon_fresh` | 185.16 (5.2212) | 204.62 (5.3212) | 209.17 (5.3432) | +0.1220 | +0.1000 | **+0.0220 (-48.4% vs fresh)** | **−21.52** vs fresh |
| `rust_v2_8 s137` | `normuon_fresh` | 185.02 (5.2205) | 204.19 (5.3191) | 208.57 (5.3403) | +0.1198 | +0.0986 | **+0.0212 (-50.2% vs fresh)** | **−24.39** vs fresh |
| `rust_v2_8 s137` | `muon_carried` | 179.54 (5.1904) | 194.51 (5.2705) | 199.51 (5.2959) | +0.1055 | +0.0801 | **+0.0254 (-42.8% vs carried)** | **−92.75** vs carried |
| `rust_v2_8 s137` | `normuon_carried` | **179.71 (5.1914)** | 194.30 (5.2694) | **199.10 (5.2938)** | **+0.1024** | +0.0780 | **+0.0244 (-45.0% vs carried)** | **−94.81 (−19.80 PPL)** vs carried |

- **Bridge falsifier (`s42`):** `adamw_fresh_sync` matched to reported precision (`194.52 / 5.2705` across `stress_31` and `rust_v2_8`); `muon_fresh_sync` was within `-0.74 mnat` (`188.04` vs `188.18`).
- **Pre-registered damping boundary (`idea_014`):** On `rust_v2_8 s137`, `muon_fresh` async (`209.17`) narrowly missed the `209.02` decision boundary for halving `G_dir` (`-48.4%`), while `normuon_fresh` crossed `-50.2%` (`208.57`). Both improve absolute async German CE (`-21.52 / -24.39 mnat`) while increasing `G_total` by `+12.3 / +10.1 mnat` vs `adamw_fresh` under `half_life=3.0`.
- **Replay Stale-vs-Fresh Geometry (`1b_moe rust_v2_8 s137`, 42 active expert matrices):**
  - Early `lag=1` (`r=7`): `adamw_fresh` `cos=0.350, rel_err=1.189` vs `normuon_fresh` `0.903 / 0.439` vs `normuon_carried` `0.926 / 0.382`.
  - Selected mid-run rounds `lag=1..2` (`r=23..24`): `adamw_fresh` `cos=0.854–0.867, rel_err=0.518–0.539` vs `normuon_fresh` `0.981–0.982 / 0.188–0.196` vs `normuon_carried` `0.987–0.988 / 0.157–0.161` (`3.4×` lower packet error comparing `normuon_carried` vs `adamw_fresh` at these two rounds; `2.7×` for stateless `normuon_fresh` vs `adamw_fresh`).
  - Selected mid-run rounds `lag=4..6` (`r=20..21`): `adamw_fresh` `cos=0.612–0.704, rel_err=0.775–0.882` vs `normuon_fresh` `0.895–0.934 / 0.362–0.455` vs `normuon_carried` `0.897–0.939 / 0.350–0.457`.

### 1.3 Norm-Matched Server Outer Arms (1B MoE)

| Outer Arm | `stress_31 s42` PPL (Gen CE) | `rust_v2_8 s42` PPL (Gen CE) | `rust_v2_8 s137` PPL (Gen CE) |
|---|---:|---:|---:|
| `sync_adamw_fresh_outer_mom_no_ns` | — | 192.85 (4.5687) | 190.16 (4.5704) |
| `sync_adamw_fresh_outer_muon_ns` | — | **188.32 (−23.7m)** (4.5591) | **184.80 (−28.6m)** (4.5607) |
| `adamw_fresh_outer_mom_no_ns` | 209.93 (4.5654) | 211.71 (4.5620) | 213.19 (4.5608) |
| `adamw_fresh_outer_muon_ns` | **196.31 (−67.1m)** (4.5567) | **205.67 (−28.9m)** (4.5542) | **207.28 (−28.1m)** (4.5533) |
| `muon_fresh_outer_mom_no_ns` | **192.18** (4.5592) | 206.73 (4.5591) | **204.31** (4.5573) |
| `muon_fresh_outer_muon_ns` | 193.78 (4.5569) | **205.28** (4.5549) | 205.79 (4.5541) |
| `normuon_fresh_outer_mom_no_ns` | — | 206.10 (4.5574) | **203.27** (4.5559) |
| `normuon_carried_outer_mom_no_ns` | — | **195.79** (4.5589) | **195.18** (4.5590) |
| `normuon_carried_outer_muon_ns` | 186.89 (4.5581) | 196.68 (4.5568) | 197.79 (4.5572) |

- **Exact Seed-42 vs Seed-137 Contrasts & Caveats:**
  - `adamw_fresh` Server-NS sync-vs-async interaction: **`-5.17 mnat`** on `rust_v2_8 s42`, **`+0.48 mnat`** on `rust_v2_8 s137`.
  - Stateless **`normuon_fresh + outer_mom_no_ns`** vs **`adamw_fresh + outer_muon_ns`**: on `rust_v2_8 s137` it gains **`-19.54 mnat`** German (`203.27` vs `207.28`) and loses `+2.6 mnat` General (`4.5559` vs `4.5533`); on **`rust_v2_8 s42` it reverses**, trailing by **`+2.09 mnat`** German (`206.10` vs `205.67`) and `+3.2 mnat` General (`4.5574` vs `4.5542`). We recommend `normuon_fresh + outer_mom_no_ns` as the cheaper server-compute stateless research candidate while keeping this seed reversal explicit.
  - `normuon_carried + outer_mom_no_ns` beats `normuon_carried + outer_muon_ns` on German across both seeds (`195.79 vs 196.68` on `s42`, `195.18 vs 197.79` on `s137`) while giving up `+2.1 / +1.8 mnat` General.
  - `normuon_fresh + outer_muon_ns` was omitted from the 9-arm table (`C:781–792`); we make no claim on that untested cell.
- **`cg-verify` Checkout-Weight Proxy Note:** On 1B MoE `s137`, the logged projection-subset maxima stayed at `0.0818–0.0859` (Muon/NorMuon) vs `0.1005–0.1172` (AdamW) against the `0.35` cap (this diagnostic logs projection-subset maxima and worst key per round rather than certifying every 2D/control tensor). The logged `0.669–0.698` worst-key ratios occurred on Python's `b=0` `router.bias` under the `max(||W||, 0.02*sqrt(n))` floor (already present in both Python and Rust). Rust initializes `router.bias = -1.0` (a counterfactual estimate holding `Δ` fixed gives ratio `~0.014`). **Layer 1 remains unchanged.**

### 1.4 85M Dense Replication (`stress_31 s42` vs `rust_v2_8 s137`) — Server-NS Interaction

| Run | Arm | Sync Gen / Code CE | FD Gen / Code CE | Async Gen / Code CE | `G_dir` Gen / Code |
|---|---|---:|---:|---:|---:|
| `stress_31 s42` | `grouped_adamw` | 7.7104 / 7.5713 | 7.7693 / 7.6150 | 7.9089 / 7.8107 | +0.1396 / +0.1957 |
| `stress_31 s42` | `muon_hybrid` | 7.1695 / 6.7596 | 7.2024 / 6.7753 | 7.3564 / 7.0269 | +0.1540 / +0.2516 |
| `stress_31 s42` | `normuon_hybrid` | **7.1701 / 6.7481** | 7.2005 / 6.7696 | **7.3555 / 7.0007** | +0.1550 / +0.2311 |
| `rust_v2_8 s137` | `grouped_adamw` | 7.7140 / 7.6464 | 7.7824 / 7.6940 | 7.9616 / 8.0118 | +0.1792 / +0.3178 |
| `rust_v2_8 s137` | `muon_hybrid` | 7.1735 / 6.8000 | 7.2926 / 6.9777 | 7.4366 / 7.2196 | **+0.1440 (-19.6%) / +0.2419 (-23.9%)** |
| `rust_v2_8 s137` | `normuon_hybrid` | **7.1740 / 6.8071** | 7.2940 / 6.9660 | **7.4236 / 7.2075** | **+0.1296 (-27.7%) / +0.2415 (-24.0%)** |

- Note: Dense `G_dir` vs `grouped_adamw` flipped sign between `stress_31 s42` (higher `G_dir` for Muon/NorMuon) and `rust_v2_8 s137` (lower `G_dir` for Muon/NorMuon), where both schedule and seed changed simultaneously; across both runs, `normuon_hybrid` async still beat `grouped_adamw` sync by `-290` to `-355 mnat` Gen and `-439` to `-571 mnat` Code.
- **85M Dense `rust_v2_8 s137` Outer-NS Sync-vs-Async Interaction:**
  - Sync Local AdamW: `outer_mom = 7.7390 / 7.6816` vs `outer_muon_ns = 7.6646 / 7.5149` (`-74.4 mnat` Gen / `-166.7 mnat` Code).
  - Async Local AdamW: `outer_mom = 8.0333 / 8.0197` vs `outer_muon_ns = 8.0371 / 7.9322` (`+3.8 mnat` Gen worse / `-87.5 mnat` Code, mid-run spike `8.94` at `r=24`).
  - **Interaction `(NS - mom)_async - (NS - mom)_sync = +78.2 mnat` Gen / `+79.2 mnat` Code** — Code benefits less under async and General is worse than outer momentum, showing **no consistent lag-specific advantage** from Server Outer-NS. Under Local NorMuon, `outer_muon_ns` (`7.4492 / 7.2359`) vs `outer_mom_no_ns` (`7.4603 / 7.2387`) differed by `-11.1 / -2.8 mnat`, with plain `normuon_hybrid async` (`7.4236 / 7.2075`) slightly ahead of both.

---

## 2. Track 1B/1C — Crowd-v1.8 Architecture & Agentic Recall (`crowd-moe-lab@research/v18-tandem`, `6e7d4ca`)

Exact 8-block Core (`2 Entry + 8 Core × 2 Loops + 2 Exit`, `d=512, H=8, KV=2, hd=64`, `vocab=65536`, NorMuon, 20M tokens, 2% packed anti-shortcut retrieval curriculum, 0 NaNs). `dev_calibrate` passed **7/7 Astra `#004` gates**.

**Metric Definitions:** `dNLL` = swapped minus original teacher-forced two-token NLL on natural code identifier probes (`spec` = `dNLL` minus matched-distance unrelated-edit control); `FPR` = rate of predicting `NONE` on present-key queries; `S` = same-body key-switch log-odds contrast.

### 2.1 Seed-42 7-Arm Sweep Summary (`Manifest e745940888aa`)
- `arm1_gqa_gate` (`+0.028%` params): #1 Val CE across all 4 splits (`-73..-134 mnat`), exploratory dev `256ks=89.1% (p=1.05e-5)` and `dev_c2x2=53.1% (p=0.0352)`.
- `arm3_core_258` (`-0.67M` fewer params, fastest `11,155 tok/s`): `-28.5 mnat` weighted Val CE, #1 `4k_NLL=9.042 (-2.13 nat)`.
- `arm5_loop_local_to_global` (`W=512→0`): #1 1k synthetic recall on `seed=42`, pooled window edge `D_5 - D_0 = +6.77 pp CI [-2.34, +15.89]` vs `arm6` (`0→512`) cliff `+66.41 pp CI [+58.07, +74.22]`.

### 2.2 Held-Out `seed=137` Complete 6-Arm Factorial (`Manifest 796aa083926a`, Disjoint 80-Doc Code Panel)

All cells extracted directly from verified JSON (`merged_tok20m_normuon_s137_confirm_s137_all6/results.json`, verified identical to `confirm_s137_2x2/results.json` for `B, G, P, G+5`):

| Arm | Params | Train Wall (`tok/s`) | Gen CE | Code CE | Math CE | DE CE | Joint `B`-Cross (20M grid) | Code80 (`ce` / `dNLL` / `spec`) | 1k `far8` (`fpr`) `n=64` | 1k `K32` `n=64` | 1k `ow` (`ks_both`) `n=64` | `comp_all4` `n=48` | `4k NLL` (`fpr`, `S`) `n=64` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `B = arm0_v17_base` | 88.83M | 1921.8s (10,405) | 5.0675 | 2.9276 | 3.3978 | 5.2345 | 20.0M @ 1921.8s | `2.9310 / +2.3448 / +2.3413` | 48.44% (51.56%) | 32.81% | 37.50% (31.25%) | 14.58% (7/48) | 8.8315 (89.06%, 2.781) |
| **`G = arm1_gqa_gate`** | 88.85M | 1862.7s (10,735) | 5.0033 | 2.8735 | 3.3396 | 5.1149 | 17.0M @ 1588.6s | `2.8650 / +2.3067 / +2.3055` | 21.88% (71.88%) | 12.50% | 34.38% (18.75%) | 4.17% (2/48) | **7.6371** (68.75%, 0.756) |
| `P = arm5_win512->0` | 88.83M | 1937.3s (10,322) | 5.0753 | 2.9477 | 3.4088 | 5.2377 | None | `2.9472 / +2.1522 / +2.1563` | 28.12% (65.62%) | 6.25% | 28.12% (18.75%) | 6.25% (3/48) | **7.5367** (87.50%, 1.332) |
| `G+5` | 88.85M | 1842.2s (10,855) | 4.9973 | 2.8657 | 3.3557 | 5.0923 | 17.0M @ 1566.3s | `2.8644 / +2.3743 / +2.3722` | 3.12% (95.31%) | 7.81% | 17.19% (10.94%) | 0.00% (0/48) | 10.9622 (100.0%, 1.806) |
| **`A = arm3_core_258`** | **88.16M** | 1952.9s (10,239) | 5.0169 | 2.8713 | 3.3485 | 5.1420 | 18.0M @ 1757.4s | `2.8700 / +2.3924 / +2.3824` | 39.06% (59.38%) | **40.62%** | **67.19% (45.31%)** | **18.75% (9/48)** | 9.5853 (96.88%, 1.265) |
| **`G+3 = G+arm3_258`** | **88.19M** | 1961.2s (10,196) | **4.9656** | **2.8019** | **3.3156** | **5.0462** | **16.0M @ 1569.1s** | **`2.8100`** `/ +2.2771 / +2.2770` | 14.06% (84.38%) | 12.50% | 29.69% (15.62%) | 0.00% (0/48) | 9.6018 (84.38%, 0.376) |

#### Exact Nominal-Weighted LM Contrasts (`0.55 Gen + 0.25 Code + 0.10 Math + 0.10 DE`, mnat; lower is better)

| Contrast | General | Code | Math | DE | Weighted mnat |
|---|---:|---:|---:|---:|---:|
| `G − B` | −64.2 | −54.1 | −58.2 | −119.6 | **−66.615** |
| `A − B` | −50.6 | −56.3 | −49.3 | −92.5 | **−56.085** |
| `G+3 − G` | −37.7 | −71.6 | −24.0 | −68.7 | **−47.905** |
| `G+3 − B` | −101.9 | −125.7 | −82.2 | −188.3 | **−114.520** |
| `(G+3 − G) − (A − B)` | +12.9 | **−15.3** | +25.3 | +23.8 | **+8.180** |

- **Interaction reading:** `G+3` reaches `-114.520 mnat` vs `B` (against `-122.700` pure sum), showing strong combined gains across all four splits with modest diminishing returns overall (`+8.180 mnat`) and super-additivity on Code only (`-15.3 mnat`). Single training seed (`seed=137`) point estimates for `G+3`.
- **Frozen-Network Gate Ablation (separate calibration batch indices `[16:22]` + MSE-optimal activation-weighted static `c*`):**
  - `G`: learned `5.0033` vs `all_ones=5.8992 (+896m)`, `cal_mean=5.3504 (+347m)`, `c_star_mse=5.3518 (+349m)`.
  - `G+5`: learned `4.9973` vs `all_ones=5.7496 (+752m)`, `cal_mean=5.2988 (+302m)`, `c_star_mse=5.2996 (+302m)`.
  - `G+3`: learned `4.9656` vs `all_ones=5.4955 (+530m)`, `cal_mean=5.1464 (+181m)`, `c_star_mse=5.1485 (+183m)`.
  - Demonstrates frozen-network reliance on input-dependent gating rather than static head scaling (does not compare against a retrained static-gate network).

### 2.3 Strict Pre-Registered Gate Evaluation (`009_reply.md` Sec 2: Prospective for `G+3`, Retrospective for `G+5`)

Gate limits (Candidate minus `G`): **Gate 1:** `ΔC ≤ −10.0 mnat`, every split & untouched `Code80 CE ≤ +10.0 mnat`, paired 95% lower bound for `ΔCode80_span ≥ −0.10 nat`. **Gate 2:** paired 95% upper bound for `Δ4k_NLL ≤ +0.50 nat`, paired 95% lower bounds for `Δfar8`, `ΔK32`, `Δcomp_all4`, and `Δow_ks ≥ −0.10` (proportion units), `ΔFPR_far8 ≤ +10 pp`, `ΔFPR_4k ≤ +10 pp`, `Δtrue_miss ≥ −10 pp`. **Gate 3:** single qualifying joint `B`-crossing wall time `≤ 1.02 × G (1,620.4s)`.

- **`G+5 minus G` (Retrospective): FAIL** — Gate 1 fails (`ΔC = -5.90 mnat`, `Math +16.1 mnat`, `ΔCode80_span CI [-0.146, +0.303]`); Gate 2 fails (`Δ4k_NLL = +3.325 CI [+2.68, +3.90]`, `Δfar8 = -18.8 pp`, `ΔFPR_far8 = +23.4 pp`, `ΔFPR_4k = +31.3 pp`); Gate 3 passes (`17.0M @ 1566.3s <= 1620.4s`).
- **`G+3 minus G` (Prospective): FAIL on Gates 1 & 2, PASS on Gate 3** —
  - Gate 1: Beats all CE targets (`ΔC = -47.905 mnat`, untouched `Code80 -55.0 mnat`), but paired `ΔCode80_span = -0.0296 CI [-0.2597, +0.2118]` crosses `-0.10` (noninferiority unresolved — interval permits both modest harm and benefit).
  - Gate 2: Fails (`Δ4k_NLL = +1.965 CI [+1.34, +2.56] > +0.50`, `ΔFPR_far8 = +12.50 pp > +10`, `ΔFPR_4k = +15.63 pp > +10`, `Δfar8 CI [-0.219, +0.062] < -0.10`, `Δcomp4 CI [-0.104, 0.0] < -0.10`, `Δow_ks CI [-0.141, +0.078] < -0.10`; `ΔK32 CI [-0.094, +0.094]` clears `-0.10`).
  - Gate 3: **PASS** — crosses all four `B` 20M targets at `16.0M @ 1569.1s <= 1620.4s` (`-18.35%` vs `B`'s `1921.8s`, `-1.23%` vs `G`'s `1588.6s` on the 20M LR grid; fixed 20M train wall time is `1961.2s`, `+98.5s` vs `G`).
- **Length-dependent `NONE` shift & `arm3` standalone comparator:** Adding `gqa_output_gate` raised 1k `far8` `NONE` FPR across all 3 pairs (`+20.3 / +29.7 / +25.0 pp`), while `4k` shifts were length-dependent (`-20.3 / +12.5 / -12.5 pp`); in `G+3 vs G` at `4k`, `nll_in_A` (`4.747` vs `2.902`) accounts for `93.9%` of the mean NLL increase while `S` also falls (`0.756 → 0.376`). Ungated `arm3_core_258` vs `B` (unadjusted two-sided exact paired McNemar, single seed): **`overwrite EM 67.19% vs 37.50%` (`disc=23, +21/-2, p = 0.000066`)** stands out; other contrasts are descriptive (`K32 40.62% vs 32.81%, disc=21, +13/-8, p=0.383`; `overwrite joint 45.31% vs 31.25%, disc=23, +16/-7, p=0.093`; `comp_all4 9/48 vs 7/48, disc=14, +8/-6, p=0.791`; `far8 39.06% vs 48.44%, disc=28, +11/-17, p=0.345`).
- **Decision:** Keep **`v18-gated` (`G`)** as conservative default LM reference alongside `B` control; advance **`v18-gated-258` (`G+3`)** as the #1 candidate for larger-budget, native-4k LM replication; retain ungated **`arm3_core_258`** as retrieval comparator; drop `arm5` (`W=512→0`) as default.

---

## 3. Track 2 — `crowdgpt-v2` Pure-Rust Burn 0.22 + CubeCL 0.11 Engine (`research/tandem-v18-rust-v2`, `dd51b43`)

### 3.1 Verification & Test Summary
- **CPU / FP64 Suite:** **79 Rust workspace tests passed, 0 failed** (`cg-agg` [2], `cg-client` [17], `cg-codec` [6], `cg-data` [1], `cg-engine` [8], `cg-model-burn` [31: 14 unit + 3 `deltanet_f64_ref` + 14 `gradcheck`], `cg-proto` [6], `cg-sharder` [1], `cg-storage` [2], `cg-verify` [5]) + **20 Python invariants PASS**.
- **R9700 ROCm Kernel Diagnostics (`cg-bench diag-v18 --device rocm:0` → `ALL_DIAG_V18_GATES_PASS`):**
  1. `idea_012` Mixed BF16-WMMA / FP32-Dest NS5 (`hipblasGemmEx R_16BF→R_32F`): `N16_r1` error `0.73176 → 0.01027` (**`71.2×`** reduction), `prod_1536x4352_r32` `0.07027 → 0.00866` (`cos=0.999962`). Paired warm GPU Muon step sped up **`6.52×`** (`2,468.7 → 378.8 ms` on `de5d9bc`; `382.04 ms` / `6.46×` on the later 3-cycle run).
  2. Fused `v1.8` GQA Output Gate: `reapply_diff=0.00`, `max_dY=0.00 (BF16) / 4.11e-7 (FP32)`, `max_dL/tol ≤ 0.006`.
  3. 3-Kernel Fused NorMuon Row-Variance CustomOp + Composed Tall `4352×1536` 3-Step Parity: `max_dW=3.31e-8`, `max_dRV=9.97e-8`, `max_dBF16=0.00`; composed 3-step (`row0` tiny `1e-6`, `row1` exact `0.0` decay-only, `row2` normal): `rel_err=0.00771`, `cos=0.999970`, `norm_ratio=1.000203`, `row0+row1+row2=PASS`, `ns_calls=3`.
  4. Analytic GPU VJP Sliding-Window GQA: `FP32 h=1/4 q=1536` `eO=0.00, eDV=0.00, eDK=7.88e-12/3.15e-11, eDQ=0.00, out_sup=0.00`; `overlap 1535+36` `max_eDV=0.00`; `signed-basis BF16` `O_err=0.00, rel_dQ=0.0001, rel_dK=0.0001, rel_dV=0.0000, sum_dK=0.00, leak=0.00`; `W=1 & odd T=131` PASS.

### 3.2 Real 1B R9700 Combined 3-Cycle Optimizer + Architecture Throughput (`B=2, T=2048, BF16, accum=8`)

Three timed optimizer cycles = `98,304` timed token positions on reused inputs (`0` overflow skips across all runs; single-run measurements, no run-to-run variance estimate):

| Full 1B Candidate (`2×2048 BF16, accum=8, 3 cycles`) | `warm_opt` (ms) | **`true_cycle_tok/s`** (% of `v1.7+AdamW`) | `ns_deltas` | Peak VRAM (`MiB` / `GiB`, Δ vs `v1.7+AdamW`) |
|---|---:|---:|---|---:|
| `crowd-v1.7-1b` + `gpu-adamw-fp32` | 83.97 | **5,850.8** (100.00%) | `[0,0,0]` | 20,263.6 MiB (19.79 GiB) |
| `crowd-v1.7-1b` + `gpu-muon-fp32` | 382.04 | 5,513.9 (94.24%) | `[147,147,147]` | 18,001.3 MiB (17.58 GiB, `-2.21 GiB`) |
| `crowd-v1.7-1b` + `gpu-normuon-fp32` | 404.80 | 5,496.2 (93.94%) | `[147,147,147]` | 18,001.6 MiB (17.58 GiB, `-2.21 GiB`) |
| **`crowd-v1.8-gated` + `gpu-normuon-fp32`** | 485.09 | **5,415.0** (92.55%) | `[147,147,147]` | **18,001.5 MiB (17.58 GiB, `-2.21 GiB`)** |
| **`crowd-v1.8-gated-258` + `gpu-normuon-fp32`** | 445.02 | **5,464.3** (93.39%) | `[146,146,146]` | **17,615.5 MiB (17.20 GiB, `-2.59 GiB`!)** |
| `crowd-v1.8-gated-win512` + `gpu-normuon-fp32` | 385.90 | 5,463.4 (93.38%) | `[147,147,147]` | 18,001.6 MiB (17.58 GiB, `-2.21 GiB`) |

- Note: `v1.8-gated-258 + gpu-normuon-fp32` requires `>6.61%` fewer tokens to break even on cycle wall time against `v1.7 + AdamW` (total `-2.59 GiB` VRAM saving includes the optimizer switch; vs `v1.8-gated + gpu-normuon-fp32` it saves `-386.0 MiB` at `+0.91%` throughput).

### 3.3 Real 1B R9700 Standalone Architecture Step Throughput (`tok_s`, Forward+Backward Only, BF16)

Strictly separate from `true_cycle_tok_s` above (no optimizer-cycle series measured at 4K):

| Preset | Core Params | `2×2048` ms (`tok/s`, Δ vs `v1.7`) | `2×2048` VRAM | `1×4096` ms (`tok/s`, Δ vs `v1.7`) | `1×4096` VRAM |
|---|---:|---:|---:|---:|---:|
| `crowd-v1.7-1b` | 661.05M | 693.97 (5,902.3) | 20,263 MiB | 765.76 (5,348.9) | 20,264 MiB |
| `crowd-v1.8-gated` | 661.39M (+0.05%) | 703.59 (5,821.6, `-1.37%`) | 19,917 MiB (-347) | 768.66 (5,328.7, `-0.38%`) | 20,302 MiB |
| `crowd-v1.8-258` | 655.10M (-5.95M) | 693.37 (5,907.4, `+0.09%`) | 19,491 MiB (-772) | 758.15 (5,402.6, `+1.00%`) | 19,491 MiB (-772) |
| `crowd-v1.8-gated-258` | 655.47M (-5.58M) | 697.73 (5,870.4, `-0.54%`) | 19,530 MiB (-733) | 770.50 (5,316.1, `-0.61%`) | 19,530 MiB (-733) |
| `crowd-v1.8-win512` | 661.05M | 688.36 (5,950.4, `+0.81%`) | 20,263 MiB | 750.74 (5,455.9, `+2.00%`) | 20,263 MiB |
| `crowd-v1.8-gated-win512` | 661.39M | 697.27 (5,874.3, `-0.47%`) | 19,916 MiB | 756.35 (5,415.5, `+1.25%`) | 20,302 MiB |

### 3.4 End-to-End R9700 `cg-stress` & Reconstructed 8-Hop `audit-chain` Verification

- **End-to-End Forced Layer-3 Spot-Audit Smoke (`cg-stress moe100m --option-a`, R9700 BF16, 2 rounds CoW, `host-muon-fp32` / `host-normuon-fp32`):**
  - Caught & fixed `Layer3SpotAudit` rejecting honest Muon work (`spot_audit_cosine = 0.50855 < 0.95`, `severe_attack: true`) when `cg-agg` ran default AdamW.
  - After `--optim` parity (`d85127a`) & `idea_016` fail-closed deferral (`dd51b43`):
    - `--option-a --optim muon`: `anchor/embed/engram_max_diff = 0.0`, `24/24` expert slices moved, `ns_calls_delta = 288`, `CoW = 1.55×`, upload `24.23 MiB` (`12.79×` all / `5.95×` trainable), **`spot_audit_cosine = 0.96663` (PASS)**.
    - `--option-a --optim normuon`: `anchor/embed/engram_max_diff = 0.0`, `24/24` slices, `ns_calls_delta = 288`, `CoW = 1.55×`, upload `26.59 MiB` (`11.65×` / `5.42×`), **`spot_audit_cosine = 0.97644` (PASS)**.
  - **`poisoning`:** **4/4 attacks blocked** (`sign_flip`, `gaussian_noise`, `scale_10x` at Layer 1; `backdoor_hijack` at Layer 2 Canary `+0.0839 > +0.015`); `pre == post = 5.11089`, `global_step` unchanged (`2`), and `max_abs_drift = 0.0` on checked `embed_tokens.weight` and `norm.weight`.
  - **`fleet` (36s simulated wall budget, accepted-only sync token accounting):** `rigid_sync` (`30,720` tok, `48.9%` idle, PPL `11.49`) vs `async_fixed_h` (`113,664` tok, `10` stale drops, `max_lag=12`, PPL `1.05`, `86.8/23.8 MiB`) vs **`semi_async_diloco_v2_ewc`** (`122,880` tok = **`4.00×` rigid sync / `1.081×` async fixed-H**, `0` drops, `max_lag=3`, PPL `1.03`, `47.5/12.0 MiB` = `-45%/-50%` BW vs `async_fixed_h`).
- **Reconstructed 8-Hop INT4 Diff-Chain Probe (`cg-stress audit-chain`, Option-A 100M, `H=8`, `grad_accum=2`, `host-normuon-fp32` with R9700 BF16 model compute, frozen `step_8` target after 8 `H=1` setup rounds):**

| Checkout Path | Hops | `base_rel_err` (all / trainable) | `base_max_abs` | `cos1` (raw vs same-start) | `cos2` (`CGPT2` vs raw) | `cos(raw vs master)` | Reconstructed Layer-3 `cos3` (`>=0.95`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_bf16_ckpt` | 0 | `0.00113` / `0.00166` | `4.88e-4` | `1.000000` | `0.97856` | `0.99559` | **`0.97425`** (PASS) |
| `diff_chain_int4` | 8 | `0.00337` / `0.00495` | `6.99e-4` | `1.000000` | `0.97859` | `0.98979` | **`0.96860`** (PASS, `+0.01860`) |

- Note: `cos1 = 1.000000` establishes direction match to displayed precision (not bitwise equality); upload `CGPT2` INT4 quantization (`-0.0214`) accounts for the larger angular discrepancy vs the 8-hop chain effect (`-0.00565`). This is a single-fixture reconstructed probe (not submitted through `cg-agg`, and not a fleet-wide failure-rate bound).

---

## 4. Honest Negative & Nuanced Results

1. **`arm5_loop_local_to_global` (`W=512→0`)** did not replicate `seed=42`'s 1k recall win on `seed=137`, hurt standalone Val CE (`+3.2` to `+20.1 mnat`), and retained a `+11.20 pp CI [+3.12, +19.27]` residual window edge.
2. **`G+3` (`v18-gated-258`)** won every real LM CE split (`-114.52 mnat` vs `B`, `-47.91 mnat` vs `G`), yet failed prospective Gate 2 (`Δ4k_NLL = +1.965 nat > +0.50`, higher `NONE` FPR) and Gate 1's `N=80` Code80 span noninferiority lower bound (`-0.260 < -0.10`).
3. **`L4096_K8_PRIMARY` EM was `0/64` (`0.0%`)** across all 6 arms in this 20M-token 1k-trained evaluation; whether longer training or native 4k context resolves this remains untested.
4. **Under `rust_v2_8` (`half_life=3.0`, `mean_w = 0.505 / 0.537`),** stateless Muon/NorMuon pay a larger `fresh_damped − sync` step-size penalty than AdamW (increasing `G_total` despite cutting `G_dir` by `-23.9%` to `-50.2%` and improving absolute async German CE). On `rust_v2_8 s42`, `normuon_fresh + outer_mom_no_ns` reversed against `adamw_fresh + outer_muon_ns` (`+2.09 mnat` German / `+3.2 mnat` General behind vs `-19.54` / `+2.6` on `s137`).
5. **Server `outer_muon_ns` on Local AdamW** showed `+78.2 / +79.2 mnat` worse async-vs-sync interaction on 85M Dense (`rust_v2_8 s137`) and `-5.17 / +0.48 mnat` on 1B MoE (`rust_v2_8 s42 / s137`), showing no consistent lag-specific advantage. Note `normuon_fresh + outer_muon_ns` was not tested.
6. **RDNA4 FP32 `hipBLAS` runs at `2.53 TFLOP/s`** vs BF16 WMMA — making `idea_012` mixed BF16-WMMA / FP32-dest essential for GPU Muon/NorMuon speed.

---

## 5. Blocking Release Prerequisites Before Live Distributed Rollout

The research branches are verified and ready for review and scaling runs, while **live mixed-fleet non-Adam / `v1.8` production deployment** remains gated on four explicit engineering items (surfaced during Astra red-team reviews `#009–#010`, `idea_017–019`, and `final_review_reply.md`):

1. **Signed, Versioned Inner-Optimizer Profile & Coordinator Presets:** Add an optional signed recipe ID (e.g., `normuon_ns5_fresh_v1`, `serde(default, skip_serializing_if = "Option::is_none")`) to `JobTicket` / `cg-coord` binding optimizer mode, eligibility, LRs, NS steps/precision, accumulation, and retry/reset policy (keep carried state research-only). Add `v1.8` presets to `cg-coord/src/main.rs` and verify independently launched `cg-coord` + `cg-agg` + `cg-client` processes agree end-to-end.
2. **Cumulative Diff-Chain Depth Cap:** Stock `cg-coord/src/main.rs:119` sets `max_diff_hops = 6` (`cg-stress` sets `8`), bounding only the per-lease step gap while `cg-client` advances `cached_step` in place; enforce a cumulative diff depth limit since full checkpoint refresh before rollout.
3. **Durable Audit Recovery, Idempotent Commits & Divisible Lease Accounting (`idea_017`, `idea_019`):** Persist `replay_required` once selected so volunteer trust changes cannot drop an audit across polls; add neutral lag-expiry for infra-delayed audits (distinguishing Layer-2/fetch infra failures from attacks) and idempotent `handle_commit` guarded on `status = 'pending'` + expected `global_step`; let `M = micro_batch × seq_len > 0` and `T = tokens_per_step`, and enforce `T >= M && T % M == 0` in `cg-coord` so credited tokens exactly match consumed target positions.
4. **FineWeb2-HQ Dataset Audit Admission (`idea_018` + `AGENTS.md`):** Before any new `epfml/FineWeb2-HQ` (`fineweb2hq_*`) dataset build, complete `D:\CrowdGPT Fix\CrowdGPT-Dataset-Builder\RUNBOOK.md` (vulgarity/erotica full-document exclusion incl. poor-grammar German, per-language field validation with stratified FNR/FPR) and bind `nutrition.json`'s `dataset_filter_audited` dynamically to verified shard provenance rather than a constant `true`. (No new FineWeb2-HQ build was performed in this sprint; existing `runs/domains_65k_big` was reused.)

---

## 6. Server Hygiene & Reproducibility Checklist

- **GPU Locks:** `gpu0.lock` (`GPU0_LOCK_FREE`) & `gpu1.lock` (`GPU1_LOCK_FREE`) — zero locks held.
- **Disk Space:** `/` has **`36 GB` free** (`>30 GB` floor respected).
- **Pre-existing Daemons:** All 14 pre-existing server daemons (`seneca.*`, `crowdgpt-client` GPU0/GPU1, `lab_replay_worker`, `crowd_eval_watcher`, `hf_public_publisher`, `server-manager-web`, `open_webui`, `radiance`, etc.) verified running untouched.
- **Evaluated Code Revisions (`main` Untouched):**
  - `crowd-moe-lab@research/v18-tandem`: `6e7d4ca`
  - `crowdgpt-v2@research/tandem-v18-rust-v2`: `dd51b43`
