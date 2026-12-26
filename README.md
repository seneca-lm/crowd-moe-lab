# Crowd-MoE Lab (`seneca-lm/crowd-moe-lab`)

**SOTA Decentralized Asynchronous Plug-and-Play & Affinity-Subset Mixture-of-Experts on top of [Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7).**

Zero-bloat PyTorch research & cross-GPU verification lab (`torch` + `safetensors` only — no `transformers` required at runtime) built to design, stress-test, and ship **`Crowd-v1.7 (1B) → 4B-A1B`** community-trained MoE models for **CrowdGPT** and **SENECA Lab**.

> **Full Research Report (Stages 1–6, 20+ Staleness Strategies, End-to-End 4B-A1B Spec):**  
> Read [`REPORTS/SOTA_COMMUNITY_MOE_REPORT.md`](REPORTS/SOTA_COMMUNITY_MOE_REPORT.md)

---

## Core Architecture & Verified SOTA Innovations

1. **Frozen `Crowd-v1.7` Anchor (`1.01B`) + Additive SwiGLU Delta Experts (`14` physical Core + Exit blocks):**
   - Locks the residual coordinate system (`d=1536`) and preserves `CrowdV17Cache` (KV + O(1) Gated DeltaNet + 350M CPU-offloadable Engram) **100% untouched**.
   - **LoRA-Style `zero_down` Init (`down_proj = 0.0`, `scale = 2*tanh(0.5*alpha)` at `alpha=1.0`):** Exact `0.0` Step-0 bit-identity + immediate `O(1)` Step-0 gradient flow.
   - **Per-Loop Alpha (`loop_film_mlp[lp]`):** 16 effective Core expert layers for the memory cost of 8.
2. **Zero-Coordination Cosine-Sigmoid Router + Budget-Capped Top-k (`max_gate_sum`) + Null-Gate:**
   - Unit-normalized router keys immune to masked-softmax logit drift; trivial tokens stay Anchor-only.
   - **Budget-Capped Top-k (`max_gate_sum`):** 4-line fix that eliminates multi-expert residual overshoot with **zero retraining** (`-13.95` PPL on 5-domain Top-2, **`-65.89` PPL** on 208-expert Top-16!).
   - **90-Second Class-Balanced Contrastive Calibration (`multi_label_pos_weight`):** Separates competing siblings (`code_python` vs `code_other`, `math` vs `science`) while preserving General English (`<= Anchor PPL`).
3. **3-Path Zero-Sync Vectorized MoE Dispatcher (`crowd_moe/delta_expert.py`):**
   - **Path A (`N <= 8` decode):** Batched `bmm` over Top-k active slices only + Null-Gate fast-skip.
   - **Path B (`M * d_e <= 8192`):** Fused 3-GEMM Sparse-Masked SwiGLU (**`9.33×` faster training** on `64×d=64`: `439 → 4,095 tok/s`).
   - **Path C (`M * d_e > 8192`, full `4B` prefill):** Chunked Unique-Active 3-GEMM (**`32.8×` faster prefill** on `720×d=64`: `51.1 → 1,675.6 tok/s`).
4. **4× Bandwidth Compression & 4-Layer Byzantine Defense (`crowd_moe/compress.py`):**
   - Blockwise **INT8 (`2.04×`, `+0.000/+0.010` PPL)** and packed **INT4 (`4.02×`, `49.3 MB` for a `99M` expert, `+0.00/+0.01` PPL on Code/Math!)**.
   - **4-Layer Holdout-Canary Gate:** 100% rejection of `sign_flip`, `gaussian_noise`, `scale_10x`, `general_hijack`, and small-shard overfitting.
5. **Anti-Staleness & Decentralized Fleet Suite (`crowd_moe/staleness.py`):**
   - Implements `exp_damp`, `dc_asgd`, `neuron_cos_gate`, `ortho_stale`, `outer_adamw`, `FedBuff`, `Router-Lag Shield`, `Warm-Fork LMC Soup`, `Adaptive-H Cohort DiLoCo`, and `Anchor-Hypersphere Voronoi Sharding`.

---

## Verified `4.00B-A1B` Production Blueprints (Live AMD Radeon AI PRO R9700, BF16)

| Blueprint | Total / Active Params | Client Upload (BF16 / **INT4**) | Full 4B Infer VRAM | Client Train VRAM | Prefill / Decode (`T=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1B Dense Anchor (`Crowd-v1.7`)** | `1.011B / 1.011B` | — | `2.02 GiB` | — | `4,481` / `20.5 tok/s` |
| **Phase 1 Coarse: `30 × d=1536` (Top-2)** | **`3.984B / 1.209B`** | `198 MB` / **`49.3 MB`** (`1` exp) | `7.94 GiB` | **`4.47 GiB`** (`6,350 tok/s`) | `1,329` / `14.1–14.9 tok/s` |
| **Hybrid Mid: `90 × d=512` (Top-2)** | **`3.986B / 1.077B`** | `529 MB` / `148 MB` (`8` exp) | `7.95 GiB` | `~4.3 GiB` | `1,449` / `14.4–15.5 tok/s` |
| **Phase 2 Fine: `720 × d=64` (Top-8)** | **`3.999B / 1.044B`** | `531 MB` / `149 MB` (`64` exp) | **`7.76 GiB`** | **`4.42 GiB`** (`4,500 tok/s`) | **`1,676`** / `14.2–15.3 tok/s` |

---

## Headline Verified 1B `Crowd-v1.7` Benchmark Results (Real 65k-BPE Held-Out Eval)

| Experiment | Configuration | Key Measured Result |
| :--- | :--- | :--- |
| **Stage 6 Finale (`4B-A1B`-Spec End-to-End)** | `3 × d=1536 (99.1M)` (`Code/Math/German`), **INT4 Wire `49.3 MB` (`4.02×`)** → Byzantine Gate → **`+89s` Balanced Calib Top-2** | **German `258.1 → 168.38` (`-34.8%`, beats BF16 solo!)**, **Math `27.44 → 25.38` (`-7.5%`, beats solo!)**, **Code `15.56 → 14.57` (`99.0%` hit)**, **Cross `109.87 → 96.14` (`-13.7` PPL)**, General `95.12 → 95.94` |
| **Stage 4 + 4B (5-Domain Competing Siblings)** | `code_python / code_other / math / science / german` (`d=512`), `max_gate_sum=1.0` + `96.6s` Calib | **7/7 beat Anchor**, **4/5 beat solo oracle** (`py 16.48`, `math 31.72`, `sci 69.44`, `de 215.40`), **General `86.61 < Anchor 86.65`** |
| **Stage 5 (4-Cluster `208`-Expert `1.87B` Phase-2)** | `4 × 64` overlapping `d=64` clusters (`25%` bridge overlap), Gate-Filtered `176`-expert unmask | **`code 15.58`**, **`math 28.46` (`-1.07` < solo!)**, **`german 187.34` (`-28.9%`)**, **`cross 99.49`**; Budget-Capped `Top-16` saved **`-65.9` PPL** |
| **Stage 3 (Width Sweep + Byzantine + INT4)** | `d=512 / 1024 / 1536` (`2.62M` DE tok) + 4 attacks | `199.2 → 185.5 → 178.2` PPL (`+487 MiB` VRAM, 0 speed drop); **4/4 attacks rejected**, INT8 `+0.000/+0.010` PPL |
| **Stages 2A–2G (20-Method Staleness Lab)** | `1×/4×/12×` 6-GPU fleet (`max_lag=31`, CRN `1.573M` tok) | **`fixed_h_full_mv_carry` `207.57`**, `dc_asgd_nesterov 207.62`, **`warm_fork LMC Soup` `208.93` (`max_lag=4`)** — **`-13.5` PPL ahead of `sync` at equal wall-clock (`T=20.35`)**; Disjoint MoE beats Shared-Async by **`3.5×` Code gain** at half active FLOPs |

---

## Quickstart

```bash
pip install -e .

# 1. Run all 15 CPU invariant tests (0 GPU required)
python tests/test_invariants.py

# 2. Hardware probe (consumer 6-8 GB GPU check or full 4B-A1B blueprint probe)
python -m bench.hw_probe --preset v17_1b --mode option_a_single --seq-len 2048 --engram-cpu-offload --grad-ckpt
python -m bench.run_4b_a1b_probe --device cuda:0

# 3. End-to-End 4B-A1B-spec (d=1536, 99M/expert) INT4 + Byzantine Gate + Calib Pipeline
python -m bench.run_production_4b_candidate \
  --anchor-model /path/to/model_bf16.safetensors \
  --anchor-engram /path/to/engram_bf16.safetensors \
  --data-dir runs/domains_65k_big --expert-dim 1536 \
  --gpu-lock-dir /home/drluc/seneca-v17-falcon
```

### SENECA-LM GPU Lock Safety
Every benchmark accepts `--gpu-lock-dir /home/drluc/seneca-v17-falcon`, acquiring the exact POSIX `flock` (`gpu0.lock` / `gpu1.lock`) used by `seneca.coordinator.lab_replay_worker` so lab experiments never collide with live SENECA verification runs.

## License
Apache 2.0
