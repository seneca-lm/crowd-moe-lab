# Crowd-MoE Lab (`seneca-lm/crowd-moe-lab`)

**Asynchronous Plug-and-Play & Affinity-Subset Mixture-of-Experts on top of [Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7).**

Designed as a lightweight, zero-bloat research & cross-GPU lab (`torch` + `safetensors` only — no `transformers` required at runtime) to validate decentralized asynchronous MoE training before integrating into **CrowdGPT** and **SENECA Lab**.

---

## Core Architecture

### Phase 1: Shared-Anchor + Async Plug-and-Play Delta Experts (*Option A*)
- **Frozen Crowd-v1.7 Anchor (`1.01B`):** Keeps Embeddings, Entry (`6× GQA` + `v0` Value Residual + `350M` CPU-offloadable Engram), Attention/DeltaNet, and dense Anchor MLPs **100% frozen**.
  - Locks the residual stream coordinate system (`d=1536`) so asynchronously trained experts never suffer representation drift.
  - Preserves `CrowdV17Cache` (KV cache + O(1) Gated DeltaNet state + 2-token Engram history) with **zero changes**.
- **Additive Delta Experts on Core (`8×2` looped) + Exit (`6`) = `14` physical blocks:**
  $$x_{\text{out}} = x + \text{MLP}_{\text{anchor}}(h_2) + \sum_{i \in \text{Top-}k} g_i(h_2)\,\tanh(\alpha_{i,\text{loop}})\,\text{SwiGLU}_i(h_2)$$
  - **Zero-Init `tanh(alpha)` (`alpha = 0.0`):** Exact Step-0 identity to Crowd-v1.7 (same active-init invariant as `CompactEngramTable.gate`) with bounded output scale.
  - **Per-Loop Alpha:** Inside the 2× looped Core, `norm2` already applies `loop_film_mlp[lp]`; separate `alpha[lp]` slots give 16 effective Core expert layers for the size of 8.
  - **Zero-Coordination Cosine-Sigmoid Router + Null-Gate:** Unit-normalized keys `r_i` trained contrastively on an **80% domain / 20% base replay** mix prevent masked-softmax logit drift and let trivial tokens stay Anchor-only (`0` extra FLOPs).
  - **Stochastic Anchor Dropout (`p = 0.3`):** Randomly disables the delta branch per layer during isolated training (without `1/(1-p)` rescaling) so independently trained experts compose cleanly on cross-domain prompts.

### Phase 2: Hybrid Frozen Anchor + Affinity-Subset Fine-Grained MoE
Combines the Frozen Crowd-v1.7 Anchor with affinity-sharded ultra-fine-grained experts (e.g., **`1024` experts at `d_expert = 64`**, clients download only `64–128` local experts by data affinity):
- **Global Router Matrix (`14 × 1024 × 1536` BF16 = ~44 MB):** Small enough for every client to hold locally for non-local key repulsion & global calibration while downloading only `64–128` expert MLPs.
- **DeepSeek-V3 Bias Load Balancing:** Auxiliary-loss-free selection bias inside the local subset.
- **Overlapping-ID Subset Averaging (`average_subset_packages`):** DiLoCo-averages overlapping expert IDs across contributors cleanly without collisions across unrelated domains.

---

## Exact Parameter & Memory Breakdown on Crowd-v1.7 (`1.01B`)

| Configuration | Target Blocks | Size / Expert (BF16) | Total Model | Active Extra / Token | Client Train Download | Est. Train VRAM* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Crowd-v1.7 Anchor** | — | — | `1.01B` | — | `2.02 GB` (once) | — |
| **Phase 1: Option A (`d=512`, 16 exp, Top-2)** | `14` (8 Core + 6 Exit) | **`66.1 MB`** (`33.1M`) | `1.54B` | `+66.1M` (`+10.0%` core) | **`66 MB`** | **`~3.8–5.0 GB`** |
| **Phase 2: Hybrid (`d=64`, 1024 exp, 64 local, Top-16)** | `14` (8 Core + 6 Exit) | **`8.3 MB`** (`4.15M`) | **`5.26B`** | `+66.4M` (`+10.05%` core) | **`528 MB`** | **`~5.5–6.5 GB`** |
| **Phase 2: Hybrid (`d=64`, 1024 exp, 128 local, Top-32)** | `14` (8 Core + 6 Exit) | **`8.3 MB`** (`4.15M`) | **`5.26B`** | `+132.8M` (`+20.1%` core) | **`1.05 GB`** | **`~8–10 GB`** |

*\*With frozen BF16 anchor, CPU-offloaded Engram (`--engram-cpu-offload`), and `--grad-ckpt`.*

---

## Quickstart

### 1. Install
```bash
pip install -e .
```

### 2. Run the 10-Point CPU Invariant & Smoke Suite (Zero GPU Required)
```bash
python tests/test_invariants.py
```
Verifies exact 1B parameter parity, Step-0 bit-identity (`max_diff == 0.0`), strict causality, `CrowdV17Cache` decode parity, frozen-anchor gradient isolation under gradient checkpointing, end-to-end 2-expert async training + Zero-Coord `.safetensors` merge, and Phase-2 overlapping subset averaging.

### 3. Cross-GPU Hardware Probe (ROCm / CUDA / MPS / CPU)
Ideal for testing new volunteer GPUs (VRAM peak, `tok/s`, Step-0 parity):
```bash
# Option A single expert on full 1B Crowd-v1.7 (fits 6–8 GB consumer GPUs!)
python -m bench.hw_probe --preset v17_1b --mode option_a_single --seq-len 2048 --engram-cpu-offload --grad-ckpt

# Phase 2 Affinity-Subset (64 local d=64 experts)
python -m bench.hw_probe --preset v17_1b --mode phase2_subset64 --seq-len 2048 --engram-cpu-offload --grad-ckpt
```

### 4. Phase-1 Async Expert Training & Zero-Coord Merge
```bash
# Train Expert A (e.g. GPU 0) & Expert B (e.g. GPU 1) completely independently!
python -m bench.train_expert --preset mini_85m --domain-name code \
  --domain-shard data/code.bin --replay-shard data/general.bin \
  --expert-dim 128 --steps 500 --device cuda:0 \
  --gpu-lock-dir /home/drluc/seneca-v17-falcon \
  --out runs/expert_code.safetensors

python -m bench.train_expert --preset mini_85m --domain-name math \
  --domain-shard data/math.bin --replay-shard data/general.bin \
  --expert-dim 128 --steps 500 --device cuda:1 \
  --gpu-lock-dir /home/drluc/seneca-v17-falcon \
  --out runs/expert_math.safetensors

# Plug-and-Play Evaluate Merged MoE (ZERO retraining!)
python -m bench.eval_moe --preset mini_85m \
  --experts runs/expert_code.safetensors runs/expert_math.safetensors \
  --eval-shards code=data/val_code.bin math=data/val_math.bin cross=data/val_cross.bin
```

### SENECA-LM GPU Lock Safety
Passing `--gpu-lock-dir /home/drluc/seneca-v17-falcon` acquires the exact same POSIX `flock` (`gpu0.lock` / `gpu1.lock`) used by `seneca.coordinator.lab_replay_worker`, so lab runs wait politely and never collide with active SENECA cross-checks.

---

## Verified 1B Crowd-v1.7 Benchmark Results (AMD Radeon AI PRO R9700, BF16)

Measured on the live 1B `Crowd-v1.7` checkpoint (`model_bf16.safetensors` + `engram_bf16.safetensors`) using held-out 65k-BPE shards (`Code`, `German`, `General`, `Cross-Domain`):

| Benchmark | Hardware / Mode | Throughput | Peak VRAM (Alloc / Res) | Key Quality Result |
| :--- | :--- | :---: | :---: | :--- |
| **1B Option A Probe (`d=512`, `66.1 MB`)** | `seq=2048, bs=1`, CPU Engram + Grad Ckpt | **`5,004 tok/s`** | **`3.12 GB` / `3.72 GB`** | `step0_max_diff = 0.0` (fits 6–8 GB GPUs) |
| **1B Phase-2 Hybrid (`64` of `1024× d=64`, Top-16)** | `seq=2048, bs=1`, Fused 3-GEMM | **`4,095 tok/s`** (`9.33×` vs loop) | **`4.42 GB` / `5.27 GB`** | `5.26B` total model, fits 6–8 GB GPUs |
| **1B Option A Zero-Coord Merge (`3.93M` tok/exp)** | Code + German (`66 MB` each), **0 retrain** | `~6,400 tok/s` | `3.1–4.5 GB` | **Code `15.56→14.73`** (`99.3%` hit), **DE `258.1→183.6`** (`98.9%` hit), **Cross `109.9→99.8`**, **General `95.1→95.5`** |
| **1B Phase-2 Overlapping Subsets (`112× d=64`, 25% overlap)** | Worker A `0..63`, Worker B `48..111`, DiLoCo bridge avg | `~4,500 tok/s` | `4.4–5.3 GB` | **`~1.5×` faster convergence** (`14.74` / `184.0` at `2.62M` tok), **`<1.2%`** foreign leakage unmasked, **General `95.17`** |

---

## License
Apache 2.0
