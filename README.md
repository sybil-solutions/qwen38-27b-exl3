# qwen38-27b-exl3

Standalone, zero-PyTorch dual-backend Blackwell (`sm_120`) EXL3 + official **DFlash-2** (`BLK=8`, non-causal SWA-2048) inference engine and OpenAI-compatible server for **`Qwen/Qwen3.8-27B`** (`turboderp/Qwen3.8-27B-exl3@SCP_3.00bpw` + `incoai/Qwen3.8-27B-DFlash2`) with a full **262,144-token (256K) Paged Hadamard-32 Tensor-Core KV cache** (`K4V3` / `Q4` / `K3V2` / `Q8` / `FP16`) in **15.1 GiB VRAM** — fitting on a single **16 GB GPU**.

Works out of the box on **both**:
1. **Native Linux / Windows-WSL2 PCIe NVIDIA GPUs** via direct `libcuda.so.1` driver FFI (**zero PyTorch, zero tinygrad, zero CUDA runtime wrapper** — only `numpy`, `tokenizers`, and precompiled `sm_120` cubins). On `>= 20 GB` GPUs, 100% of BF16 token embeddings stay GPU-resident automatically.
2. **Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4** via bare-metal tinygrad `USB+NV` (no NVIDIA macOS kernel driver).

## Verified Speed-Climb Results (Single RTX 5060 Ti 16GB, USB4, 262,144 / 256K Context)

Measured live on **PNY GeForce RTX 5060 Ti 16GB** (`GB206`, `sm_120`, 36 SMs, `432.7 GB/s` measured GDDR7 = 96.6% of spec, `15.55 GiB` usable VRAM) attached to a **Mac mini M4 (16 GB RAM)** via Chestnut ASM2464 USB4, with the full **262,144-token `K4V3` KV cache** allocated (`14.93 GiB` engine + `189.6 MiB` GPU prefix cache = `15.11 GiB / 15.55 GiB`):

### Decode Speed Progression (Wave 0 -> Wave 4, 100% Bit-Exact Greedy Parity)

| Benchmark (256K KV Allocated) | Wave 0 (Bring-up) | Wave 1 (Coalesced W4 + TopK16 + USB DMA) | Wave 3 (36-SM Wave-Aligned + FP16-TC PF) | **Wave 4 (1-RT Fused VCD + 48K GPU Emb + TC SWA)** |
|---|---:|---:|---:|---:|
| **Base M=1 (no spec)** | `24.9 tok/s` | `29.1 tok/s` | `29.5 tok/s` | **`30.5 tok/s`** |
| **Verify + Draft Round (wall)** | `79.76 ms` | `45.69 ms` | `43.87 ms` | **`40.03 ms`** (`305 GB/s` sustained) |
| **Reasoning Math (`AL=6.48–6.92`)** | — | `150.7 tok/s` | `157.1 tok/s` | **`159.5 tok/s`** (512t) / **`172.7 tok/s`** (256t) |
| **Python Code (`AL=5.82–6.10`)** | — | `132.7 tok/s` | `131.8 tok/s` | **`114.8–132+ tok/s`** |
| **Math + Code (`think`, `AL=4.65–4.92`)** | `56.9 tok/s` | `105.3 tok/s` | `111.7 tok/s` | **`114.8 tok/s`** (`256/256` bit-exact) |
| **Prose Story (`think`, `AL=2.71`)** | — | `48.8 tok/s` | `53.3 tok/s` | **`67.1 tok/s`** |
| **Lighthouse Keeper (`lab.py` 30s stream)** | — | — | `55.1 tok/s` | **`58.6 tok/s`** (`1,045` tok in `17.8s`) |

### Cold Prefill & Long-Context Needle-in-a-Haystack (`K4V3` Paged Hadamard-32 KV)

| Context Length | Prefill Throughput (`m128` EXL3 + 2x FP16-TC KV256, `M=384`) | Notes |
|---|---:|---|
| **Single `M=384` Chunk (Peak)** | **`1,044.0 tok/s`** (`367.8 ms`) | `2.01×` vs Wave 0 (`520.2 tok/s`) |
| **4,096 tokens (cold)** | **`932.1 tok/s`** (`4.39 s`) | End-to-end incl. host embed + DFlash-2 tap capture |
| **16,384 tokens (cold)** | **`897.5 tok/s`** (`18.26 s`) | `+41.6%` vs Wave 1 (`633.9 tok/s`) |
| **32,768 tokens (cold)** | **`830.2 tok/s`** (`39.47 s`) | Full 64L hybrid + 16L HD=256 causal attention |
| **120,816 tokens (128K NIAH, cold)** | **`585.0 tok/s`** (`206.5 s`) | **`PASS`** — retrieved `58213` verbatim from 55% depth |

### Lossless Parity & Native Linux Verification
- **Bit-exact speculative parity:** `EXACT=True, first_diff=None` over 256 tokens comparing `Base M=1` (`prehad_m16`) against 1-roundtrip `Fused VCD` (`DFlash-2` INT4 `BLK=8`).
- **Native Linux CUDA (`libcuda.so.1`):** All 19 kernel unit tests in [`tests/smoke_cuda.py`](./tests/smoke_cuda.py) pass on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, zero PyTorch / zero tinygrad), and `host/qwen38_host.cpp` compiles cleanly with both `g++ -O3 -mavx2 -mf16c -mfma` (x86-64 Linux) and `clang++ -O3` (Apple Silicon ARM64 NEON).

## Architecture & Key Kernels (`0 bytes stack frame`, `0 bytes spill`)

All 5 `sm_120` cubins ship precompiled in [`cubins/`](./cubins/) alongside full CUDA sources in [`kernels/`](./kernels/):

- **`qwen38_dense_m64_sm120.cu` — Pre-Hadamarded EXL3 Mixed-Bit Dense Suite:**
  - Supports every `SCP_3.00bpw` bitwidth including `2.5` & `3.5` half-K (`2, 2.5, 3, 3.5, 4, 5 bpw`).
  - `q38_had128_suh_f16`: 1-pass input Hadamard eliminating redundant per-CTA Hadamards.
  - `q38_dense_prehad_m128_kernel`: Double-buffered `FragA` `M_TILE=128` Tensor-Core prefill (`SH_STAGES=3`, `1,044 tok/s` @ `M=384`).
  - `q38_dense_prehad_m16_splitk_kernel`: 36-SM wave-aligned Split-K for `M<=16` (`gate+up tn=256 ks=1 -> 356.9 GB/s`, `down tn=256 ks=9 -> 344.7 GB/s`, `GDN z tn=256 ks=3 -> 305.3 GB/s`, `lm_head tn=256 ks=1 -> 397.3 GB/s`).
- **`qwen38_kv256_tc_sm120.cu` — 256K Paged Hadamard-32 HD=256 Tensor-Core KV Cache:**
  - Supports `FP16`, `Q8`, `Q4`, `K4V3`, `K3V2`, `K2V2` with 4 FP16 attention sinks and `compand_a=0.15` nonlinear quantization.
  - `q38_kv256_attn_w8_ind`: Zero-spill decode/verify attention (`sh_q[8][6][264]`, `cos=0.999974` Q8, `1.000000` FP16).
  - `q38_kv256_prefill_m128_ind`: 128-query/CTA 2x-rate FP16-acc Tensor-Core FlashAttention folded into FP32 `o_frag` per page with `if (m_new > max)` rescale skipping (`0 bytes spill`, `pf_splits=3` = exact 2.00 waves on 36 SMs).
- **`qwen38_ops_sm120.cu` — 48L Gated DeltaNet + Non-Causal SWA-2048 DFlash-2 + 1-Roundtrip Fused VCD:**
  - Register-resident FP32 Gated DeltaNet scan (`48` heads × `4` col-blocks = 192 CTAs) + 2-launch fused all-48-layer commit (`q38_gdn_conv_commit_all48` + `q38_gdn_delta_commit_all48`, `0.89 ms`).
  - Warp-coalesced W4A16 Group-128 INT4 GEMM (`[N/32, K/128, 4, 8, 8, 2]` `uint2` layout) with 2-instruction IEEE-754 FP16 magic-constant (`0x64006400u - 1032.0h`) nibble dequantization.
  - GQA-4 fused Tensor-Core non-causal SWA-2048 attention (`q38_df2_attn_tc_split_ind_f16`, 16 keys/iter via `m16n8k16`, `0 spill`, `116 regs`).
  - 2-stage zero-rescan Top-16 logits (`7×248,320` in `0.12 ms`, 100% exact).
  - **1-Roundtrip Fused `verify + match + 48L GDN commit + DF2 ctx append + 5L DF2 draft` CUDA graph** with `48K–248K` GPU-resident BF16 embedding cache (`q38_ingress_cached_bf16_to_f32` + `q38_vcd_match_and_df2_ingress`) — cuts USB4 roundtrip + H2D overhead by `4.1 ms/round`.
- **`host/qwen38_host.cpp` — Cross-Platform C++17 SIMD Host Library:**
  - Parallel `pread_gather` NVMe weight streaming, ARM64 NEON / x86-64 AVX2+F16C BF16 embedding gather, on-the-fly coalesced INT4/INT8 DFlash-2 quantization, and rank-256 bilinear candidate selector walk (`~0.015 ms`).

## Quick Start

### 1. Native Linux / Windows-WSL2 PCIe NVIDIA GPU (Zero PyTorch, Zero Tinygrad)

```bash
git clone https://github.com/sybil-solutions/qwen38-27b-exl3
cd qwen38-27b-exl3
./scripts/setup.sh
source .venv/bin/activate

# Download pinned weights (12.16 GiB target + 3.6 GiB DFlash-2)
./scripts/download.sh ~/models

# Optional: run standalone native CUDA kernel verification (<25 MiB VRAM)
python3 tests/smoke_cuda.py --backend cuda --device 0

# Start OpenAI-compatible server on :8080 (auto-detects native libcuda.so.1)
python3 serve.py \
  --model-dir ~/models/qwen38-27b-exl3-scp3.0bpw \
  --draft-dir ~/models/qwen38-27b-dflash2 \
  --served-name qwen3.8-27b \
  --kv k4v3 \
  --max-ctx 262144 \
  --host 0.0.0.0 \
  --port 8080
```

> **Note for `>= 24 GB` GPUs:** Add `--kv q8` (near-lossless 8-bit 256K KV) or `--kv fp16` — `serve.py` automatically caches 100% of all `248,320` BF16 token embeddings on GPU when VRAM `>= 20 GiB`. For Ada (`sm_89`) or Ampere (`sm_86`) GPUs, rebuild cubins once via `./scripts/build_kernels.sh sm_89` (or `sm_86`).

### 2. Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4

```bash
git clone https://github.com/sybil-solutions/qwen38-27b-exl3
cd qwen38-27b-exl3
./scripts/setup.sh --usb
source .venv/bin/activate
./scripts/download.sh ~/models

DEV=USB+NV TGCU_CODE_MIB=24 TGCU_MAPPED_MIB=4 TGCU_POKE1=15 TGCU_TS_G=64 TGCU_TS_C=64 \
PYTHONPATH=./tinygrad:.:./usb \
python3 serve.py \
  --backend usb \
  --model-dir ~/models/qwen38-27b-exl3-scp3.0bpw \
  --draft-dir ~/models/qwen38-27b-dflash2 \
  --served-name qwen3.8-27b \
  --kv k4v3 \
  --max-ctx 262144 \
  --prefix-slots 1 \
  --embed-cache 49152 \
  --host 127.0.0.1 \
  --port 8080
```

### 3. CLI Parity & Prefill Benchmarks

```bash
# Bit-exact parity check (Base M=1 vs DFlash-2)
python3 run_qwen38.py --verify-parity --max-tokens 256

# Cold prefill throughput benchmark
python3 run_qwen38.py --bench-prefill 16384
```

## Pinned Model Checkpoints
- **Target:** `turboderp/Qwen3.8-27B-exl3` @ `SCP_3.00bpw` (`550c12cf3cad8d787c70ec7db38a5682fee8c886`, `12.16 GiB`)
- **Drafter:** `incoai/Qwen3.8-27B-DFlash2` (`d66211060e653c1629d7570274dc1460eff0a71f`, quantized on-the-fly to `926.5 MiB` INT4 in VRAM)

## Licenses
See [LICENSE](./LICENSE) and [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) (MIT / ExLlamaV3 / tinygrad attributions).
