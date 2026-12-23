# Supraq — Extreme Sub-1.5-Bit GGUF Quantizer & Inference Engine in Pure C

**Supraq** is a standalone, zero-dependency C11 quantization suite and Transformer inference runtime that compresses **any GGUF model** (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K–Q8_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0) into ultra-compact **Supraq (`SQ`) GGUF** files — shrinking a standard Q4 GGUF by **>70%** — and runs them natively at high speed on CPU with AVX2/FMA and L1-hot LUT matrix-vector kernels.

---

## Key Innovations

1. **Incoherence Processing via Orthogonal 256-Point Fast Walsh-Hadamard Transform (FWHT-256)**
   - Every 256-weight super-block is rotated by $R = \frac{1}{16} H_{256} \operatorname{diag}(s)$ where $s \in \{\pm 1\}^{256}$ is a deterministic Rademacher sign vector.
   - Heavy-tailed LLM weight outliers are spread isotropically across 256 coordinates into near-Gaussian $\mathcal{N}(0, \sigma^2)$ blocks before quantization.
   - Because $R^T R = I$, **zero inverse weight transform is ever needed during inference**: activations are rotated once ($x' = R x$) in nanoseconds and dotted directly against compressed rotated weights ($\langle R w, R x \rangle = \langle w, x \rangle$).

2. **Built-In Self-Calibrating Hessian Activation Scaling (`AWQ / imatrix`)**
   - Before quantizing, `supraq quantize` runs a fast forward pass on the source model to record per-channel RMS activation magnitudes $a_j = \sqrt{\mathbb{E}[x_j^2]}$ at every attention and FFN projection.
   - Smooth diagonal scaling $s_j = \operatorname{clamp}((a_j / \bar{a})^{0.5}, 0.25, 6.0)$ protects salient activation channels during quantization, saving tiny `F16` inverse scales (`sq.inv_scale.*`, ~0.1% overhead) that are applied to activations at runtime with zero speed loss.

3. **Multi-Shell 8D Antipodal Spherical VQ (`SQ1_S`, `SQ1_M`, `SQ1_L`) & Gaussian Lloyd-Max (`SQ2_S`, `SQ3_S`)**
   - Codebooks (`SQ_CB128`, `SQ_CB256`, `SQ_CB512`) are seeded from $E_8$ lattice shells and trained via multi-shell antipodal K-means on $\mathcal{N}(0, I_8)$ with AVX2-accelerated coordinate-descent refinement.
   - Sensitivity-aware **`sq1_auto`** *(default)* protects `token_embd`, `output.weight`, first/last layers, `attn_v`, and `ffn_down` at higher precision (`SQ2_S`/`SQ3_S`/`SQ1_M`) while guaranteeing **≥ 70% size reduction vs Q4**.

3. **Zero-Unpack L1-Cache LUT Inference Kernels + Persistent Thread Pool**
   - During inference, Supraq precomputes an L1-hot dot-product table `lut[g][c] = dot8(x_rot[8g..8g+7], CB[c])` once per shared projection group (`Q/K/V` and `Gate/Up`).
   - Every 256-weight super-block in `SQ1_M` requires only **32 byte-indexed table lookups** with zero index bit-unpacking, executed across a persistent Win32/POSIX thread pool.

---

## Quantization Formats

| Format | Block Layout (256 weights, FWHT-256) | Size / Block | Bits / Weight | vs Q4_K_M (4.99 bpw) | Heavy-Tail CosSim | SNR (dB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SQ1_AUTO`** *(default)* | Sensitivity-aware mixed SQ + Hessian calibration | Adaptive | **≤ 1.49 bpw** | **≥ -70.0%** | Adaptive | Adaptive |
| **`SQ1_S`** | FP16 `d` + 64×5b 4D VQ (`SQ4_CB16` + sign) | 42 B | **1.313 bpw** | **-73.7%** | 0.869 | 6.12 dB |
| **`SQ1_M`** | FP16 `d` + 32×(6b+5b) 8D Beam-4 RVQ (`32+16`) | 46 B | **1.438 bpw** | **-71.2%** | 0.890 | 6.80 dB |
| **`SQ1_L`** | FP16 `d` + 64×6b 4D VQ (`SQ4_CB32` + sign) | 50 B | **1.563 bpw** | **-68.7%** | 0.908 | 7.54 dB |
| **`SQ1_XL`** | FP16 `d` + 64×7b 4D VQ (`SQ4_CB64` + sign) | 58 B | **1.813 bpw** | **-63.7%** | 0.934 | 8.95 dB |
| **`SQ2_S`** | FP16 `d` + 256×2b Gaussian Lloyd-Max | 66 B | **2.063 bpw** | **-58.6%** | 0.945 | 9.67 dB |
| **`SQ3_S`** | FP16 `d` + 256×3b Gaussian Lloyd-Max | 98 B | **3.063 bpw** | **-38.6%** | 0.984 | 15.05 dB |

---

## Building

Requires only a C11 compiler (`gcc` or `clang`). Zero external libraries.

### Windows (MSYS2 / MinGW-w64 GCC)
```bat
build.bat
```
Or directly:
```bash
gcc -std=c11 -O3 -march=native -ffast-math -Wall -Wextra -Wno-unused-function -Iinclude ^
    src/main.c src/sq_math.c src/sq_codebook.c src/sq_quant.c ^
    src/gguf.c src/tokenizer.c src/llm.c src/selftest.c -o supraq.exe -lm
```

### Linux / macOS
```bash
make
```

---

## Usage

### 1. Quantize any GGUF to a 70%-smaller SQ GGUF
```bash
# Default SQ1_M (~1.25 bpw, ~72% smaller than Q4)
./supraq quantize model-Q4_K_M.gguf model-SQ1_M.gguf

# Ultra-compact SQ1_S (~1.125 bpw, ~75% smaller than Q4)
./supraq quantize model-Q4_K_M.gguf model-SQ1_S.gguf -t sq1_s

# Sensitivity-aware mixed precision targeting exactly <=30% of Q4 size (>=70% smaller)
./supraq quantize model-Q4_K_M.gguf model-SQ1_AUTO.gguf -t sq1_auto --target-ratio 0.30

# Higher accuracy presets
./supraq quantize model-F16.gguf model-SQ1_L.gguf -t sq1_l --refine 4
./supraq quantize model-F16.gguf model-SQ2_S.gguf -t sq2_s
```

### 2. Run Inference on an SQ GGUF (or standard GGUF)
```bash
./supraq run model-SQ1_M.gguf -p "The universe is" -n 200 --temp 0.7 --top-p 0.9 --min-p 0.05
```

### 3. Interactive Multi-Turn Chat
```bash
./supraq chat model-SQ1_M.gguf --ctx 2048 --temp 0.7
```

### 4. Inspect a GGUF File
```bash
./supraq inspect model-SQ1_M.gguf
```

### 5. Benchmark Speed & Compare Accuracy Against Original GGUF
```bash
./supraq bench model-SQ1_M.gguf --ref model-Q4_K_M.gguf --tokens 64
```

### 6. Run Built-in Validation & Self-Test Suite
```bash
./supraq selftest
```

---

## Supported Input Quantizations & Model Architectures

- **Input GGUF Formats**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, and all `SQ*` formats.
- **Inference Architectures**: LLaMA 1/2/3, Mistral, TinyLlama, SmolLM, Qwen2/2.5 (with QKV biases & NeoX RoPE), Qwen3 (with Q/K RMSNorm), Gemma/Gemma2 (GeGLU & embed scaling), tied or untied embeddings, GQA/MQA/MHA, SentencePiece & GPT-2 Byte-Level BPE tokenizers.

---

## Project Layout

```
include/
  supraq.h       Core types, packed SQ block structs, static size assertions
  sq_math.h      FP16/BF16 LUTs, AVX2 FWHT-64, RMSNorm, RoPE, activations
  sq_codebook.h  8D E8-initialized multi-shell spherical codebooks (128/256/512)
  sq_quant.h     SQ1_S/SQ1_M/SQ1_L/SQ2_S quantizers, dequantizers, LUT matvec
  gguf.h         GGUF v2/v3 mmap reader, writer, universal GGML dequantizer
  tokenizer.h    SentencePiece + GPT-2 Byte-BPE tokenizer
  llm.h          Multithreaded Transformer runtime, FP16 KV cache, sampler
src/
  main.c         CLI entrypoint (quantize, run, chat, inspect, bench, selftest)
  sq_math.c      AVX2/scalar FWHT-64 & math kernels
  sq_codebook.c  Pre-trained 8D codebook tables
  sq_quant.c     Coordinate-descent quantizer & LUT-accelerated matvec kernels
  gguf.c         GGUF parser/writer, Win32/POSIX mmap, multithreaded pipeline
  tokenizer.c    Hash-table-backed BPE/SPM encoder & decoder
  llm.c          Persistent thread pool, forward pass, sampler, chat loop
  selftest.c     End-to-end validation suite
tools/
  gen_codebooks.py  Reproducible 8D spherical codebook trainer
```
