<h1 align="center">varlen_convolution</h1>

<p align="center"><em>Dense 2D Variable-Length Convolution in CUDA and CuTe for NVIDIA Tesla T4 (sm_75)</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<details>
<summary>Table of contents</summary>

- [Overview](#overview)
- [Kernel architecture](#kernel-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Benchmarks and verification](#benchmarks-and-verification)

</details>

---

## Overview

`varlen_convolution` implements dense 2D convolution over packed variable-length image batches (`L_total, D`) using CUDA and CuTe (CUTLASS 4.x), tuned for NVIDIA Tesla T4 (`sm_75`) Tensor Cores (`SM75_16x8x8_F32F16F16F32_TN`).

- **Native resolution preservation:** Processes images at their original aspect ratios and resolutions without CPU-side resizing or cropping that distorts spatial features.
- **Zero padding waste:** Packs multi-resolution feature maps contiguously (`cu_seqlens`, `grid_hw`) without inter-image padding or `im2col` materialization.
- **Zero extra VRAM in forward and dgrad:** Computes implicit GEMM directly in registers and shared memory (`<= 32 KB` SMEM per CTA), with optional deterministic FP32 Split-K reduction for `wgrad`.
- **Autograd and `torch.compile` ready:** Registered via `TORCH_LIBRARY(varlen_convolution, ...)` with `@torch.library.register_fake` metadata support.

---

## Kernel architecture

- **Meta scheduler (`varlen_conv_meta`):** Computes output sequence offsets (`cu_out`), output spatial grids (`hw_out`), forward tile schedules, and 4-parity dgrad tile schedules.
- **Kernel K1 (Implicit GEMM, `stride = 1`, `k in {3, 5, 7}`):** Dual-stage shared memory pipeline (`32 KB` SMEM) shared between forward (`x * W`) and stride-1 backward dgrad (`dy * W^T`, `FLIP_TAP = true`).
- **Kernel K2 (Implicit GEMM, `stride = 2`, `k = 3`):** Output-aligned implicit GEMM for downsampling (`ceil(H/2) x ceil(W/2)`), paired with a 4-parity non-atomic kernel for stride-2 dgrad.
- **Kernel K3 (Wgrad Split-K & deterministic reduce):** Split-K accumulation along `L_out` followed by fixed-order `s = 0 .. splits - 1` FP32 reduction for bit-exact gradients.

---

## Installation

### Prerequisites

- **GPU:** NVIDIA Tesla T4 (`sm_75`) or compatible CUDA architecture
- **Software:** Python `>= 3.10`, PyTorch `>= 2.0` (CUDA), CUDA Toolkit `>= 11.8`, CUTLASS 4.x (`Third_party/cutlass` or `CUTLASS_PATH`)

### Option 1: Install from pre-built wheel (`Wheels/`)

If a matching wheel exists in `Wheels/`, `setup.py` automatically extracts and reuses the pre-compiled `_C*.so` extension:

```bash
pip install --no-build-isolation --no-deps Wheels/varlen_convolution-*.whl
```

Or install in editable/standard mode while reusing `Wheels/`:

```bash
pip install --no-build-isolation .
```

### Option 2: Build from source

Clone CUTLASS into `Third_party/cutlass` (or set `CUTLASS_PATH`), then build and package a wheel:

```bash
git clone --depth 1 https://github.com/NVIDIA/cutlass.git Third_party/cutlass
FORCE_REBUILD=1 pip wheel --no-build-isolation -w Wheels/ .
pip install --no-build-isolation Wheels/varlen_convolution-*.whl
```

---

## Usage

```python
import torch
from varlen_convolution import VarlenConv2d

conv = VarlenConv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1).cuda().half()
# x: (L_total, 64) FP16, cu_seqlens: (B + 1,) int32, grid_hw: (B, 2) int32
# y, cu_out, hw_out = conv(x, cu_seqlens, grid_hw)
```

---

## Benchmarks and verification

> [!NOTE]
> Benchmark metrics, Nsight Compute (`ncu`) profiles, and comparison plots will be populated after running `Tests/` and `Benchmark/` on Google Colab T4 via `demo.ipynb`.
