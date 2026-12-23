<h1 align="center">
  <img src="Assets/title.svg" alt="Varlen-Convolution" width="720">
</h1>

<p align="center"><em>Dense 2D variable-length convolution and sub-pixel upscaling benchmarks for packed multi-resolution image batches on NVIDIA GPUs</em></p>

<p align="center">
  <img src="https://img.shields.io/github/license/CBG6682/Varlen-Convolution?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=454545&color=E91E63" alt="license">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Varlen-Convolution?style=flat&logo=git&logoColor=white&labelColor=454545&color=E91E63" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Varlen-Convolution?style=flat&logoColor=white&labelColor=454545&color=E91E63" alt="top language">
  <img src="https://img.shields.io/github/languages/count/CBG6682/Varlen-Convolution?style=flat&logoColor=white&labelColor=454545&color=E91E63" alt="languages">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/C%2B%2B-00599C.svg?style=flat&logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **10.82x** | **29.63 TFLOPs** | **218.7 GB/s (96.4%)** | **223 / 223** |
|:---:|:---:|:---:|:---:|
| Faster Conv vs Loop E2E (`B=128`) | Peak Conv Forward Throughput (`B=32`) | Peak K4 BW vs Memcpy Ceiling | Correctness & Integration Tests |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview](#overview)
- [Convolution benchmarks](#convolution-benchmarks)
- [Pixel shuffle benchmarks](#pixel-shuffle-benchmarks)
- [Performance analysis and limitations](#performance-analysis-and-limitations)
- [Installation and quick start](#installation-and-quick-start)
- [License](#license)

</details>

---

## Overview

`Varlen-Convolution` (`varlen_convolution`) is a CUDA/PyTorch library for dense 2D convolution (`VarlenConv2d`) and sub-pixel upscaling (`VarlenPixelShuffle`) operating directly on packed multi-resolution image batches `(L_total, D)`. It preserves the native resolution and aspect ratio of every image without resizing or inter-image padding.

The packed `(L_total, D)` layout is directly compatible with two companion repositories:

- **[Varlen-Attention](https://github.com/CBG6682/Varlen-Attention):** `VarlenCrossAttention1D` over variable-length packed sequences.
- **[Vision-Gated-DeltaNet](https://github.com/CBG6682/Vision-Gated-DeltaNet):** `VisionDeltaBlock` for 2D linear recurrence over packed images.

### Supported formats and benchmark scope

| Component | Supported specification | Notes |
| :--- | :--- | :--- |
| **Input tensor `x`** | `(L_total, D_in)`, `torch.float16`, contiguous, 16-byte aligned | Packed sequentially in row-major order `(y * W_i + x)` |
| **Batch metadata** | `cu_seqlens: (B + 1,) int32`, `grid_hw: (B, 2) int32` | `cu[i+1] - cu[i] == H_i * W_i`; supports `B = 0`, `L = 0` |
| **Weights `weight`** | `(k^2 * D_in, D_out)`, `torch.float16` (or `float32` in `nn.Module`) | No bias; `weight_from_torch` / `weight_to_torch` conversion helpers |
| **Channel widths (`D_in`, `D_out`)** | `> 0` and divisible by `16` | Stem `D_in = 48` supported via `PatchEmbed` |
| **Kernel and stride (K1–K3)** | `stride = 1`: `k in {3, 5, 7}`; `stride = 2`: `k = 3` | Symmetric padding `k // 2`; `s=2` outputs `ceil(H/2) × ceil(W/2)` |
| **Pixel shuffle (K4)** | `x: (N_in, r^2 * C) -> y: (N_out, C)`, `(r, r, C)` order, `C % 16 == 0` | `r in {2, 4}` and generic `r >= 2`; optional `target_hw (B, 2)` crop |
| **Resolutions and aspect ratios** | Arbitrary odd/even shapes and extreme aspect ratios | Verified on `1×1`, `1×64`, `64×1`, `3×127`, `16×256`, `256×16`, `17×19` |
| **PyTorch integration** | Autograd (`Fwd`, `Dgrad`, `Wgrad`, `Unshuffle`), `MetaTensor`, `torch.compile` | Reusable `ConvMeta` (`build_meta`) and `PixelShuffleMeta` (`build_pixel_shuffle_meta`) |

> [!NOTE]
> `VarlenConv2d` and `PatchEmbed` automatically cast `x` to contiguous `torch.float16` when needed and return `(y, cu_out, hw_out)` for direct chaining across layers.

---

## Convolution benchmarks

All convolution measurements were collected in `demo.ipynb` on an **NVIDIA Tesla T4 (15 GB, CUDA 13.0, PyTorch `2.14.1+cu130`)** using CUDA events (`warmup = 10`, `iters = 30`, reporting median latency) with pre-allocated contiguous `dy` gradients across all baselines:

- **`VarlenConv`:** Executes directly on packed `(L_total, D)` tensors.
- **`Loop (NCHW)`:** Pre-splits the batch into `B` independent `(1, C, H_i, W_i)` tensors outside the timed region and loops over `F.conv2d`.
- **`Loop (Packed E2E)`:** Takes packed `(L_total, D)` input, unpacks each slice to `NCHW`, runs `F.conv2d` in a loop, and concatenates back to `(L_total, D)`.
- **`Resize-256` and `Resize-Max`:** Bilinearly interpolates every image to `256×256` (or the batch maximum `H_max × W_max`) and runs batched `F.conv2d`.

### Channel sweep (`k = 3, stride = 1, B = 8` mixed images `64×96` to `448×320`)

<p align="center">
  <img src="Assets/bench_latency.png" alt="Forward and Fwd+Bwd Latency across Channels and Kernel Sizes" width="82%">
</p>

<p align="center">
  <img src="Assets/bench_tflops.png" alt="Compute Throughput in TFLOPs across Channels and Ablation Configs" width="82%">
</p>

<p align="center">
  <img src="Assets/bench_vram.png" alt="Forward and Fwd+Bwd Peak VRAM across Channels" width="82%">
</p>

**Forward pass (`D = 64..256`):**

| `D` | Varlen (ms ↓) | Varlen (TFLOPs ↑) | Loop NCHW (ms ↓) | Loop E2E (ms ↓) | Resize-256 (ms ↓) | Resize-Max (ms ↓) | Varlen VRAM (MB ↓) | Loop NCHW VRAM (MB ↓) | Resize-Max VRAM (MB ↓) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 3.181 | 12.51 | **3.172** | 13.101 | 4.160 | 10.616 | **66.0** | 93.8 | 672.1 |
| 96 | **7.515** | **11.91** | 7.638 | 25.085 | 8.088 | 20.085 | **98.8** | 140.0 | 1010.0 |
| 128 | **8.167** | **19.49** | 8.836 | 32.597 | 10.894 | 28.125 | **131.8** | 187.9 | 1344.3 |
| 192 | 25.406 | 14.09 | 24.429 | 78.254 | **24.397** | 63.813 | **197.6** | 279.6 | 2016.6 |
| 256 | 34.896 | 18.24 | **32.517** | 117.843 | 36.026 | 93.899 | **263.5** | 373.1 | 2690.1 |

**Forward + Backward pass (`D = 64..256`):**

| `D` | Varlen (ms ↓) | Varlen (TFLOPs ↑) | Loop NCHW (ms ↓) | Loop E2E (ms ↓) | Resize-256 (ms ↓) | Resize-Max (ms ↓) | Varlen VRAM (MB ↓) | Loop E2E VRAM (MB ↓) | Resize-Max VRAM (MB ↓) | Speedup vs E2E (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | **7.954** | **15.01** | 10.399 | 37.889 | 14.077 | 39.529 | **133.3** | 341.4 | 840.2 | **4.76x** |
| 96 | 26.070 | 10.30 | **23.098** | 67.568 | 27.021 | 78.810 | **200.5** | 498.5 | 1286.6 | 2.59x |
| 128 | 29.111 | 16.40 | **27.979** | 88.576 | 35.505 | 101.354 | **268.6** | 664.9 | 1714.3 | 3.04x |
| 192 | 81.221 | 13.23 | **77.917** | 192.697 | 80.848 | 242.956 | **407.0** | 995.9 | 2523.0 | 2.37x |
| 256 | 138.380 | 13.80 | **103.911** | 271.176 | 121.174 | 330.545 | **547.2** | 1331.8 | 3364.3 | 1.96x |

- **Key finding:** At `B = 8` with large images (`64×96` to `448×320`), pre-split `Loop (NCHW)` matches Forward latency and is faster in Backward at `D = 256` (`103.911 ms` vs `138.380 ms`). Against end-to-end packed baselines (`Loop Packed E2E`), `VarlenConv` is **`1.96x – 4.76x`** faster while cutting peak VRAM to **`0.16x`** of `Resize-Max` (`547.2 MB` vs `3,364.3 MB` at `D = 256`) and **`0.41x`** of `Loop E2E`.

### Kernel size sweep (`D = 128, stride = 1, B = 8` mixed images)

| `k` | Varlen Fwd (ms ↓) | Varlen Fwd (TFLOPs ↑) | Loop NCHW Fwd (ms ↓) | Loop E2E Fwd (ms ↓) | Varlen Fwd+Bwd (ms ↓) | Loop NCHW Fwd+Bwd (ms ↓) | Loop E2E Fwd+Bwd (ms ↓) | Varlen VRAM (MB ↓) | Loop E2E VRAM (MB ↓) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | **9.158** | 17.38 | 9.901 | 34.040 | 33.518 | **31.117** | 91.750 | **268.6** | 664.9 |
| 5 | **22.772** | 19.41 | 22.854 | 45.192 | 84.827 | **67.240** | 123.351 | **277.8** | 667.7 |
| 7 | **42.817** | **20.24** | 61.835 | 86.295 | 176.662 | **141.291** | 200.683 | **291.5** | 671.7 |

- **Key finding:** In Forward, `VarlenConv` peaks at **`20.24 TFLOPs`** at `k = 7`, outperforming `Loop (NCHW)` by **`1.44x`** (`42.817 ms` vs `61.835 ms`) and `Loop E2E` by **`2.02x`**. In `Fwd+Bwd` at `k = 5, 7`, pre-split `Loop (NCHW)` is faster (`67.240 ms` vs `84.827 ms`; `141.291 ms` vs `176.662 ms`), while `VarlenConv` remains faster than `Loop E2E` (`1.45x` at `k = 5`, `1.14x` at `k = 7`) using less than half the VRAM (`291.5 MB` vs `671.7 MB`).

### Batch-size scaling (`B = 8..128, D = 128, k = 3, stride = 1`)

<p align="center">
  <img src="Assets/bench_batch_scaling.png" alt="VarlenConv Latency and Speedup Scaling from Batch Size 8 to 128" width="82%">
</p>

| `B` | Varlen Fwd (ms ↓) | Varlen Fwd (TFLOPs ↑) | Loop NCHW Fwd (ms ↓) | Loop E2E Fwd (ms ↓) | Fwd Speedup vs NCHW / E2E (↑) | Varlen Fwd+Bwd (ms ↓) | Loop NCHW Fwd+Bwd (ms ↓) | Loop E2E Fwd+Bwd (ms ↓) | Varlen VRAM (MB ↓) | Loop E2E VRAM (MB ↓) | Fwd+Bwd Speedup vs NCHW / E2E (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | **0.213** | 22.49 | 0.526 | 0.869 | 2.47x / 4.08x | **0.694** | 1.677 | 3.076 | **13.0** | 20.9 | **2.42x** / 4.43x |
| 16 | **0.354** | 27.07 | 1.141 | 1.496 | **3.22x** / 4.23x | **1.779** | 3.132 | 6.061 | **21.1** | 40.1 | 1.76x / 3.41x |
| 32 | **0.647** | **29.63** | 1.985 | 3.013 | 3.07x / 4.66x | **3.913** | 6.307 | 16.293 | **36.8** | 79.7 | 1.61x / 4.16x |
| 64 | **1.535** | 24.98 | 3.640 | 9.210 | 2.37x / **6.00x** | **7.570** | 13.426 | 49.916 | **68.6** | 159.0 | 1.77x / 6.59x |
| 128 | **4.804** | 15.97 | 7.162 | 11.406 | 1.49x / 2.37x | **15.611** | 25.389 | 168.880 | **132.1** | 317.8 | 1.63x / **10.82x** |

- **Key finding:** On vision feature-map resolutions (`16×24` to `64×64`), `VarlenConv` peaks at **`29.63 TFLOPs`** at `B = 32` (`3.07x` faster than `Loop NCHW`) and reaches **`10.82x`** Fwd+Bwd speedup over `Loop (Packed E2E)` at `B = 128` while reducing VRAM by **`58.4%`** (`132.1 MB` vs `317.8 MB`). Relative to pre-split `Loop (NCHW)`, `VarlenConv` adds `2–3 MB` of VRAM (`132.1 MB` vs `129.2 MB` at `B = 128`).

### Vision stages and extreme aspect ratios

<p align="center">
  <img src="Assets/bench_scenarios.png" alt="Speedup and Peak VRAM across 6 Vision Backbone and Extreme Aspect-Ratio Scenarios" width="82%">
</p>

| Scenario | Varlen Fwd (ms / TFLOPs ↑) | Loop E2E Fwd (ms ↓) | Varlen Fwd+Bwd (ms / TFLOPs ↑) | Loop NCHW Fwd+Bwd (ms ↓) | Loop E2E Fwd+Bwd (ms ↓) | Resize-Max Fwd+Bwd (ms ↓) | Varlen VRAM (MB ↓) | Resize-Max VRAM (MB ↓) | Speedup vs NCHW / E2E (↑) | VRAM vs Resize-Max (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `extreme_aspect_b16` | **5.472** / 15.75 | 18.446 | **18.223** / 14.19 | 18.491 | 60.832 | 413.225 | **147.8** | 2881.1 | 1.01x / 3.34x | **0.05x** |
| `stage0_stem_b16` | **1.042** / 22.27 | 5.543 | **6.632** / 10.50 | 9.800 | 26.269 | 25.958 | **90.6** | 477.0 | 1.48x / 3.96x | 0.19x |
| `stage1_k5_b16` | **6.025** / 14.27 | 12.433 | **17.839** / 14.46 | 20.394 | 41.825 | 53.974 | **106.5** | 560.6 | 1.14x / 2.34x | 0.19x |
| `stage1to2_down_b32` | **0.383** / **25.04** | 2.926 | **2.987** / 9.63 | 5.703 | 24.778 | 12.436 | **50.3** | 256.4 | **1.91x** / **8.29x** | 0.20x |
| `stage2_k7_b32` | **11.150** / 19.32 | 14.358 | **37.575** / **17.20** | 45.290 | 64.698 | 70.652 | **94.0** | 366.2 | 1.21x / 1.72x | 0.26x |
| `stage3_deep_b64` | **5.195** / 15.23 | 9.227 | **16.335** / 14.53 | 22.325 | 59.689 | 40.287 | **86.2** | 366.8 | 1.37x / 3.65x | 0.24x |

- **Key finding:** On `extreme_aspect_b16` (mixing `16×256`, `256×16`, and `384×384`), `VarlenConv` uses **`147.8 MB`** vs `2,881.1 MB` for `Resize-Max` (**`0.05x`**, **94.9%** memory reduction) and runs **`22.68x`** faster (`18.223 ms` vs `413.225 ms`). Across all 6 stages, `VarlenConv` outperforms both `Loop (NCHW)` (`1.01x – 1.91x`) and `Loop (Packed E2E)` (`1.72x – 8.29x`).

### Stem, downscale, and configuration sweeps (`B = 8` mixed images)

| Config | Varlen Fwd (ms / TFLOPs ↑) | Loop NCHW Fwd (ms / TFLOPs) | Loop E2E Fwd (ms / TFLOPs) | Varlen Fwd+Bwd (ms / TFLOPs / MB ↓) | Loop NCHW Fwd+Bwd (ms / TFLOPs / MB) | Loop E2E Fwd+Bwd (ms / TFLOPs / MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stem_bk16` | **1.948** / 15.32 | 3.269 / 9.13 | 10.920 / 2.73 | **8.556** / 10.46 / **116.4** | 11.412 / 7.84 / 131.2 | 34.424 / 2.60 / 294.2 |
| `stem_bk64` | 3.022 / 9.87 | 3.337 / 8.94 | 10.950 / 2.73 | 8.838 / 10.13 / **116.4** | 11.214 / 7.98 / 131.2 | 34.395 / 2.60 / 294.2 |
| `downscale_s2` | **0.768** / **25.90** | 2.743 / 7.25 | 12.097 / 1.64 | **5.794** / 10.30 / **101.5** | 9.126 / 6.54 / 106.0 | 29.007 / 2.06 / 265.2 |
| `tile_2d_8x8` | **10.018** / 15.89 | 10.593 / 15.02 | 34.559 / 4.61 | 37.577 / 12.71 / **268.6** | **33.974** / 14.05 / 292.1 | 93.733 / 5.09 / 664.9 |
| `tile_linear_64` | 10.024 / 15.88 | 10.596 / 15.02 | 34.665 / 4.59 | 37.268 / 12.81 / **268.6** | **33.875** / **14.09** / 292.1 | 93.976 / 5.08 / 664.9 |

- **Key finding:** `stem_bk16` (`15.32 TFLOPs`, `1.948 ms`) is **`1.55x`** faster in Forward than `stem_bk64` (`9.87 TFLOPs`, `3.022 ms`). `downscale_s2` reaches **`25.90 TFLOPs`** in Forward (**`3.57x`** faster than `Loop NCHW`, **`15.75x`** faster than `Loop E2E`). `tile_2d_8x8` and `tile_linear_64` measure nearly identically (`15.89` vs `15.88 TFLOPs` Forward).

---

## Pixel shuffle benchmarks

All K4 (`VarlenPixelShuffle`) measurements were collected in `demo.ipynb` on an **NVIDIA Tesla T4 (15 GB, CUDA 13.0, Python 3.13)** using CUDA events (`warmup = 5`, `runs = 20`, reporting median latency). K4 is compared against `PyTorch Loop` (`view + permute + reshape`), `Batch Resize-Avg (64×64)`, `Batch Pad-Max`, and the empirical device-to-device `memcpy ceiling` (`torch.clone` on identical byte counts).

<p align="center">
  <img src="Assets/bench_k4_latency.png" alt="K4 VarlenPixelShuffle Latency vs Channels for r=2 and r=4" width="82%">
</p>

<p align="center">
  <img src="Assets/bench_k4_bandwidth.png" alt="K4 Effective Bandwidth vs Memcpy Ceiling for r=2 and r=4" width="82%">
</p>

<p align="center">
  <img src="Assets/bench_k4_vram.png" alt="K4 Peak VRAM Scaling across Mixed-Resolution Batch Sizes" width="82%">
</p>

<p align="center">
  <img src="Assets/bench_k4_ablation.png" alt="K4 Mode 0 vs 1, target_hw Cropping, and Upscale Block Ablations" width="82%">
</p>

### Channel and upscale factor sweep (FP16)

| `r` | `C` | Memcpy ceiling (GB/s) | K4 Fwd (ms ↓) | K4 Eff. BW (GB/s ↑) | % Ceiling (↑) | Loop Fwd (ms ↓) | Speedup (↑) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 210.1 | **0.215** | 192.4 | 91.6% | 0.561 | **2.60x** |
| 2 | 32 | 214.0 | **0.436** | 190.1 | 88.8% | 1.111 | 2.55x |
| 2 | 48 | 229.3 | **0.607** | 204.6 | 89.2% | 1.273 | 2.10x |
| 2 | 64 | 217.7 | **0.635** | 200.8 | 92.2% | 1.235 | 1.94x |
| 2 | 96 | 223.9 | **0.622** | 202.1 | 90.3% | 1.239 | 1.99x |
| 2 | 128 | 225.4 | **0.610** | 210.5 | 93.4% | 1.240 | 2.03x |
| 2 | 192 | 223.1 | **0.592** | 209.8 | 94.0% | 1.222 | 2.06x |
| 2 | 256 | 226.9 | **0.569** | **218.7** | **96.4%** | 1.186 | 2.08x |
| 4 | 16 | 228.1 | **0.651** | 195.8 | 85.8% | 1.239 | 1.90x |
| 4 | 32 | 228.1 | **0.614** | 209.3 | 91.8% | 1.229 | 2.00x |
| 4 | 48 | 227.3 | **0.613** | 202.7 | 89.2% | 1.213 | 1.98x |
| 4 | 64 | 227.6 | **0.584** | 213.1 | 93.6% | 1.200 | 2.05x |
| 4 | 96 | 226.7 | **0.537** | 212.5 | 93.7% | 1.096 | 2.04x |
| 4 | 128 | 227.2 | **0.577** | 215.4 | 94.8% | 1.195 | 2.07x |
| 4 | 192 | 227.6 | **0.587** | 211.6 | 93.0% | 1.202 | 2.05x |
| 4 | 256 | 227.1 | **0.544** | 217.9 | 95.9% | 1.131 | 2.08x |

### Mode, `target_hw` cropping, and upscale block comparisons

| Case | Latency (ms ↓) | Eff. BW (GB/s ↑) | Peak VRAM (MB ↓) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `k4_mode0_tgt_off` | 0.647 | 207.3 | **192.00** | `mode=0`, uncropped |
| `k4_mode1_tgt_off` | **0.630** | **212.7** | **192.00** | `mode=1`, uncropped (`2.20x` faster vs Loop) |
| `pt_loop_tgt_off` | 1.386 | 96.8 | 256.96 | PyTorch Loop baseline |
| `k4_mode0_tgt_on` | 0.641 | 208.9 | **192.00** | `mode=0` with `target_hw` crop (`2.86x` faster vs Loop) |
| `k4_mode1_tgt_on` | **0.623** | **215.0** | **192.00** | `mode=1` with `target_hw` crop (`2.94x` faster vs Loop) |
| `pt_loop_tgt_on` | 1.833 | 73.1 | 255.85 | PyTorch Loop with `target_hw` crop |
| `upscale_block_k2_k4` | **2.283** | **36.7** | **224.56** | `VarlenConv2d(64, 256, k=3) + VarlenPixelShuffle(2)` (**1.86x** faster) |
| `upscale_block_pt_loop` | 4.236 | 19.8 | 225.26 | PyTorch Loop `Conv2d + PixelShuffle` |

### Hardware throughput profile (Nsight Compute)

| Config | Duration (us ↓) | DRAM throughput (% ↑) | Global store (B/sector ↑) | Global load (B/sector ↑) |
| :--- | ---: | ---: | ---: | ---: |
| `r2_c16` | 180.1 | 86.05% | **32.0 / 32** | **24.36 / 32** |
| `r2_c64` | 696.6 | 86.62% | **32.0 / 32** | **24.36 / 32** |
| `r4_c32` | 357.4 | **86.82%** | **32.0 / 32** | **24.36 / 32** |
| `r2_c64_target_hw` | 699.1 | 86.65% | **32.0 / 32** | 23.01 / 32 |
| `bwd_r2_c64` | 694.8 | 85.11% | **32.0 / 32** | **24.36 / 32** |
| `bwd_r2_c64_target_hw` | 697.2 | 85.65% | **32.0 / 32** | 23.01 / 32 |
| `r2_c64_b_large` (`B=32`) | 564.3 | 86.06% | **32.0 / 32** | 21.92 / 32 |
| `r2_c64_b_small` | 14.7 | 56.88% | 29.92 / 32 | 21.50 / 32 |

- **Near-ceiling bandwidth:** K4 sustains **`85.8% – 96.4%`** of the empirical `memcpy ceiling` (`190.1 – 218.7 GB/s`) across `C = 16..256` and `r in {2, 4}`, with **`85.11% – 86.82%`** DRAM throughput in Nsight Compute.
- **Negligible `target_hw` overhead:** Enabling `target_hw` adds minimal runtime cost (`699.1 us` vs `696.6 us` in NCU; `0.623 ms` vs `0.630 ms` for `mode=1`), and reduces VRAM by `~4.0x` vs `Batch Pad-Max` at `B = 32` (`~768 MB` vs `~3,072 MB`).
- **Tiny-batch regime:** On `r2_c64_b_small` (`14.7 us`), DRAM throughput drops to `56.88%` as total runtime becomes dominated by fixed execution overhead rather than memory transfer.

---

## Performance analysis and limitations

### Strengths

- **High packed-batch throughput:** Runs **`1.72x – 10.82x`** faster than `Loop (Packed E2E)` on convolution (`B = 8..128`), **`1.90x – 2.94x`** faster than `PyTorch Loop` on K4 pixel shuffle, and **`1.86x`** faster on combined `VarlenConv2d + VarlenPixelShuffle` upscale blocks.
- **Lower peak VRAM:** Reduces peak memory to **`0.05x – 0.26x`** of `Resize-Max` (**94.9%** reduction on extreme aspect ratios) and **`~0.25x`** of `Batch Pad-Max` on K4 (`B = 32`), with zero saved activation VRAM for K4 backward.
- **Native resolution preservation:** Handles mixed shapes (`16×256`, `256×16`, odd dimensions, and `384×384`) inside a single packed tensor compatible with `Varlen-Attention` and `Vision-Gated-DeltaNet`.
- **Verified correctness:** Passes **`223 / 223`** tests (`166` K1–K3, `51` K4, and `6` U-Net integration tests), including `MetaTensor` and `torch.compile`.

### Limitations and regime caveats

- **Hardware and operator constraints:** Targets NVIDIA GPUs with compute capability `sm_75+` (compiled for `sm_75` in `setup.py`). Channel counts (`D_in`, `D_out`, `C`) must be multiples of `16`, and convolution does not support `bias`, `groups > 1`, `dilation > 1`, `bf16`/`fp32` compute, or `stride = 2` with `k ≠ 3`.
- **Small-batch, large-resolution backward gap:** At `B = 8` with large images (`64×96` to `448×320`) and pre-split `NCHW` inputs, `Loop (NCHW)` is faster in `Fwd+Bwd` at `D = 256, k = 3` (`103.911 ms` vs `138.380 ms`) and `D = 128, k = 5 / 7` (`67.240 ms` vs `84.827 ms`; `141.291 ms` vs `176.662 ms`).
- **Compact-map metadata overhead:** On small feature maps (`B = 8..128`, `16×24` to `64×64`), `VarlenConv` uses `2–3 MB` more VRAM than pre-split `Loop (NCHW)` (`132.1 MB` vs `129.2 MB` at `B = 128`), while remaining far below `Loop (Packed E2E)` (`317.8 MB`).

---

## Installation and quick start

### Requirements

- **GPU:** NVIDIA Tesla T4 (`sm_75`) or newer CUDA GPU.
- **Software:** Python `>= 3.10`, PyTorch `>= 2.0` (CUDA build), CUDA Toolkit `>= 11.8` (benchmarked on CUDA `13.0`, PyTorch `2.14.1+cu130`), and CUTLASS (`Third_party/cutlass`).

### Install

Install a matching pre-built wheel from `Wheels/` when available, or build from source:

```bash
# Pre-built wheel (e.g. cp313)
pip install --no-build-isolation --no-deps Wheels/varlen_convolution-*.whl

# Or build from source
git clone --recursive https://github.com/CBG6682/Varlen-Convolution.git
cd Varlen-Convolution
git submodule update --init --recursive --depth 1
FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w Wheels/ .
pip install --force-reinstall --no-deps Wheels/varlen_convolution-*.whl
```

### Quick start

```python
import torch
from varlen_convolution import PatchEmbed, VarlenConv2d, VarlenPixelShuffle, build_meta

device = torch.device("cuda")
hw_list = [(32, 48), (64, 48), (24, 36)]
cu = [0]
for h, w in hw_list:
    cu.append(cu[-1] + h * w)

x = torch.randn((cu[-1], 48), device=device, dtype=torch.float16, requires_grad=True)
cu_seqlens = torch.tensor(cu, device=device, dtype=torch.int32)
grid_hw = torch.tensor(hw_list, device=device, dtype=torch.int32)

stem = PatchEmbed(out_channels=64, kernel_size=3, in_channels=48).to(device=device, dtype=torch.float16)
x1, cu1, hw1 = stem(x, cu_seqlens, grid_hw)

meta_s1 = build_meta(cu1, hw1, stride=1)
conv = VarlenConv2d(64, 256, kernel_size=3, stride=1).to(device=device, dtype=torch.float16)
feat, cu1, hw1 = conv(x1, cu1, hw1, meta=meta_s1)

ps = VarlenPixelShuffle(upscale_factor=2)
y, cu_out, hw_out = ps(feat, cu1, hw1)
y.float().pow(2).mean().backward()
```

### Reproduce benchmarks and tests

```bash
pytest Tests/test_correctness.py Tests/test_pixel_shuffle.py -v
pytest Tests/test_integration.py Tests/test_integration_unet.py -v
python Benchmark/bench_varlen_conv.py --save-dir Assets/
python Benchmark/bench_pixel_shuffle.py --save-dir Assets/
ncu --set full -k "regex:kernel_varlen_pixel_shuffle" --launch-skip 1 --launch-count 1 -o Benchmark/ncu_k4_r2_c64 python Benchmark/profile_ncu_pixel_shuffle.py --config r2_c64
```

> [!TIP]
> Run `demo.ipynb` on Google Colab (T4 GPU) to install the wheel, execute all `pytest` suites, collect Nsight Compute reports, and regenerate the plots in `Assets/`.

---

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
