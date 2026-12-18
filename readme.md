<h1 align="center">
  <img src="Assets/title.svg" alt="Varlen Convolution" width="720">
</h1>

<p align="center"><em>Dense 2D Variable-Length Convolution and Sub-Pixel Upscaling for packed multi-resolution image batches, seamlessly compatible with Varlen-Attention and Vision-Gated-DeltaNet</em></p>

<p align="center">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Varlen-Convolution?style=flat&logo=git&logoColor=white&labelColor=454545&color=7C4DFF" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Varlen-Convolution?style=flat&labelColor=454545&color=7C4DFF" alt="top language">
  <img src="https://img.shields.io/badge/Arch-SM75%2B%20(T4)-7C4DFF?style=flat&logo=nvidia&logoColor=white&labelColor=454545" alt="arch">
  <img src="https://img.shields.io/badge/Tests-223%20passed-7C4DFF?style=flat&logo=pytest&logoColor=white&labelColor=454545" alt="tests">
</p>

<p align="center"><em>Built with the tools and technologies:</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900.svg?style=flat&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pytest-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest">
</p>

<div align="center">

| **10.82x** | **29.63 TFLOPs** | **218.7 GB/s (96.4%)** | **223 / 223** |
|:---:|:---:|:---:|:---:|
| Faster Conv vs Loop E2E (`B=128`) | Peak Conv Forward Throughput (`B=32`) | Peak K4 BW vs Memcpy Ceiling | Correctness & U-Net Integration Tests |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Overview and ecosystem integration](#overview-and-ecosystem-integration)
- [Benchmark results and analysis](#benchmark-results-and-analysis)
- [Pixel shuffle (K4) benchmarks and NCU profiling](#pixel-shuffle-k4-benchmarks-and-ncu-profiling)
- [Installation and usage](#installation-and-usage)

</details>

---

## Overview and ecosystem integration

`Varlen Convolution` (`varlen_convolution`) is a CUDA/CuTe library for dense 2D convolution (`VarlenConv2d`, K1–K3 Implicit GEMM) and sub-pixel upscaling (`VarlenPixelShuffle`, K4 ESPCN) directly on packed multi-resolution image batches `(L_total, D)`. It preserves the native resolution and aspect ratio of every image without resizing or inter-image padding.

The library is designed to share the same packed `(L_total, D)` token layout with two companion ecosystem repositories:

- **[Varlen-Attention](https://github.com/CBG6682/Varlen-Attention):** Provides `VarlenCrossAttention1D` for variable-length attention over packed sequences.
- **[Vision-Gated-DeltaNet](https://github.com/CBG6682/Vision-Gated-DeltaNet):** Provides `VisionDeltaBlock` for 2D row-major linear recurrence scanning over packed images.

```mermaid
flowchart LR
    IN["Packed Tokens (L0, 48)"] --> STEM["PatchEmbed (s=1)"]
    STEM --> CONV1["VarlenConv2d + VisionDeltaBlock"]
    CONV1 -->|"Skip (hw_skip)"| FUSE["Skip Fuse & Head"]
    CONV1 --> DOWN["Downscale (s=2)"]
    DOWN --> XATTN["VarlenCrossAttention1D + VisionDeltaBlock"]
    XATTN --> UP["UpConv (ICNR) + VarlenPixelShuffle (K4)"]
    UP --> FUSE
```

The entire forward and backward pipeline operates on `(L, D)` tensors end-to-end without intermediate `NCHW` pack/unpack conversions (see `Benchmark/integration_model.py` and `Benchmark/integration_unet_model.py`).

### Supported formats and input constraints

| Component | Specification & Supported Values | Notes |
|---|---|---|
| **Input tensor `x`** | `(L_total, D_in)`, `torch.float16`, contiguous, 16-byte aligned | Packed sequentially in row-major order `(y * W_i + x)` |
| **Batch metadata** | `cu_seqlens: (B + 1,) int32`, `grid_hw: (B, 2) int32` | `cu[i+1] - cu[i] == H_i * W_i`; supports `B = 0`, `L = 0` |
| **Weights `weight`** | `(k^2 * D_in, D_out)`, `torch.float16` (or `float32` in `nn.Module`) | No bias; `weight_from_torch` / `weight_to_torch` helpers |
| **Channel widths (`D_in`, `D_out`)** | `> 0` and divisible by `16` | Supports stem `D_in = 48` via `PatchEmbed` |
| **Kernel & stride (K1–K3)** | `stride = 1`: `k in {3, 5, 7}` · `stride = 2`: `k = 3` | Symmetric padding `k // 2`; `s=2` outputs `ceil(H/2) × ceil(W/2)` |
| **Pixel shuffle (`K4`)** | `x: (N_in, r^2 * C) -> y: (N_out, C)`, `(r, r, C)` order, `C % 16 == 0` | Specialized `r in {2, 4}` + generic `r >= 2`; optional `target_hw (B, 2)` crop with exact `0.0` bwd fill; `0 B` SMEM / workspace / saved activations |
| **Upscaling & patch helpers** | `icnr_init_`, `images_to_varlen_patches`, `varlen_patches_to_images` | Axis-1 `icnr_init_` for `VarlenConv2d`; `C = 3 <-> C = 48` (`patch_size = 4`) RGB pack/unpack |
| **Resolutions & aspect ratios** | Arbitrary odd/even sizes and extreme aspect ratios | Verified on `1×1`, `1×64`, `64×1`, `3×127`, `16×256`, `256×16`, `17×19` |
| **PyTorch integration** | Autograd (`Fwd`, `Dgrad`, `Wgrad`, `Unshuffle`), `MetaTensor`, `torch.compile` | Reusable `ConvMeta` (`build_meta`) and `PixelShuffleMeta` (`build_pixel_shuffle_meta`) |

> [!NOTE]
> `VarlenConv2d` and `PatchEmbed` automatically cast `x` to contiguous `torch.float16` when needed and return `(y, cu_out, hw_out)` for direct chaining into subsequent layers.

---

## Benchmark results and analysis

All measurements were collected in `demo.ipynb` on an **NVIDIA Tesla T4 (15 GB, CUDA 13.0, PyTorch 2.14.1+cu130)** using CUDA events (`warmup = 10`, `iters = 30`, reporting median latency) with pre-allocated contiguous `dy` gradients across all baselines:

- **`VarlenConv`:** Executes directly on packed `(L_total, D)` tensors in a single kernel launch per phase.
- **`Loop (NCHW)`:** Pre-splits the batch into `B` independent `(1, C, H_i, W_i)` tensors outside the timed region and loops over `F.conv2d`.
- **`Loop (Packed E2E)`:** Takes packed `(L_total, D)` input, unpacks each slice to `NCHW`, runs `F.conv2d` in a loop, and concatenates back to `(L_total, D)`.
- **`Resize-256` & `Resize-Max`:** Bilinearly interpolates every image to `256×256` (or the batch's largest `H_max × W_max`, or `avg_hw` in sweeps) and runs batched `F.conv2d`.

### Channel sweep (`k = 3, stride = 1, B = 8` mixed images `64×96` to `448×320`)

<p align="center">
  <img src="Assets/bench_latency.png" alt="Forward and Fwd+Bwd Latency across Channels and Kernel Sizes" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_tflops.png" alt="Compute Throughput in TFLOPs across Channels and Ablation Configs" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_vram.png" alt="Forward and Fwd+Bwd Peak VRAM across Channels" width="80%">
</p>

**Forward pass (`D = 64..256`):**

| `D` | Varlen (`ms` ↓) | Varlen (`TFLOPs` ↑) | Loop NCHW (`ms` ↓) | Loop E2E (`ms` ↓) | Resize-256 (`ms` ↓) | Resize-Max (`ms` ↓) | Varlen VRAM (`MB` ↓) | Loop NCHW VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3.181 | 12.51 | **3.172** | 13.101 | 4.160 | 10.616 | **66.0** | 93.8 | 672.1 |
| 96 | **7.515** | **11.91** | 7.638 | 25.085 | 8.088 | 20.085 | **98.8** | 140.0 | 1010.0 |
| 128 | **8.167** | **19.49** | 8.836 | 32.597 | 10.894 | 28.125 | **131.8** | 187.9 | 1344.3 |
| 192 | 25.406 | 14.09 | 24.429 | 78.254 | **24.397** | 63.813 | **197.6** | 279.6 | 2016.6 |
| 256 | 34.896 | 18.24 | **32.517** | 117.843 | 36.026 | 93.899 | **263.5** | 373.1 | 2690.1 |

**Forward + Backward pass (`D = 64..256`):**

| `D` | Varlen (`ms` ↓) | Varlen (`TFLOPs` ↑) | Loop NCHW (`ms` ↓) | Loop E2E (`ms` ↓) | Resize-256 (`ms` ↓) | Resize-Max (`ms` ↓) | Varlen VRAM (`MB` ↓) | Loop E2E VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) | Speedup vs E2E (↑) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | **7.954** | **15.01** | 10.399 | 37.889 | 14.077 | 39.529 | **133.3** | 341.4 | 840.2 | **4.76x** |
| 96 | 26.070 | 10.30 | **23.098** | 67.568 | 27.021 | 78.810 | **200.5** | 498.5 | 1286.6 | **2.59x** |
| 128 | 29.111 | 16.40 | **27.979** | 88.576 | 35.505 | 101.354 | **268.6** | 664.9 | 1714.3 | **3.04x** |
| 192 | 81.221 | 13.23 | **77.917** | 192.697 | 80.848 | 242.956 | **407.0** | 995.9 | 2523.0 | **2.37x** |
| 256 | 138.380 | 13.80 | **103.911** | 271.176 | 121.174 | 330.545 | **547.2** | 1331.8 | 3364.3 | **1.96x** |

- **Explanation:** In this small-batch (`B = 8`), large-resolution (`64×96` to `448×320`) regime, compute per image is large enough that pre-split `Loop (NCHW)` hides its per-image launch overhead and achieves comparable Forward latency while outperforming `VarlenConv` in Backward at `D = 256` (`103.911 ms` vs `138.380 ms`). However, in real packed pipelines (`Loop Packed E2E`), `VarlenConv` eliminates `view/permute/cat` conversions and runs **`1.96x – 4.76x`** faster while reducing peak VRAM to **`0.16x`** of `Resize-Max` (`547.2 MB` vs `3,364.3 MB` at `D = 256`) and **`0.41x`** of `Loop E2E`.

### Kernel size sweep (`D = 128, stride = 1, B = 8` mixed images)

| `k` | Varlen Fwd (`ms` ↓) | Varlen Fwd (`TFLOPs` ↑) | Loop NCHW Fwd (`ms` ↓) | Loop E2E Fwd (`ms` ↓) | Varlen Fwd+Bwd (`ms` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Varlen VRAM (`MB` ↓) | Loop E2E VRAM (`MB` ↓) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | **9.158** | **17.38** | 9.901 | 34.040 | 33.518 | **31.117** | 91.750 | **268.6** | 664.9 |
| 5 | **22.772** | **19.41** | 22.854 | 45.192 | 84.827 | **67.240** | 123.351 | **277.8** | 667.7 |
| 7 | **42.817** | **20.24** | 61.835 | 86.295 | 176.662 | **141.291** | 200.683 | **291.5** | 671.7 |

- **Explanation:** In Forward, `VarlenConv` scales smoothly with receptive field size, reaching `20.24 TFLOPs` at `k = 7` and beating even pre-split `Loop (NCHW)` by **`1.44x`** (`42.817 ms` vs `61.835 ms`) and `Loop E2E` by **`2.02x`**. In `Fwd+Bwd` at `k = 5, 7` with large spatial maps, `Loop (NCHW)` is faster (`67.240 ms` vs `84.827 ms` at `k = 5`; `141.291 ms` vs `176.662 ms` at `k = 7`) because cuDNN selects specialized backward algorithms for large `k^2 * D_in` reductions, though `VarlenConv` still beats `Loop E2E` (`1.45x` at `k = 5`, `1.14x` at `k = 7`) and uses under half the VRAM (`291.5 MB` vs `671.7 MB`).

### Batch-size scaling (`B = 8..128, D = 128, k = 3, stride = 1`)

<p align="center">
  <img src="Assets/bench_batch_scaling.png" alt="VarlenConv Latency and Speedup Scaling from Batch Size 8 to 128" width="80%">
</p>

| `B` | Varlen Fwd (`ms` ↓) | Varlen Fwd (`TFLOPs` ↑) | Loop NCHW Fwd (`ms` ↓) | Loop E2E Fwd (`ms` ↓) | Fwd Speedup vs NCHW / E2E (↑) | Varlen Fwd+Bwd (`ms` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Varlen VRAM (`MB` ↓) | Loop E2E VRAM (`MB` ↓) | Fwd+Bwd Speedup vs NCHW / E2E (↑) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **0.213** | **22.49** | 0.526 | 0.869 | 2.47x / 4.08x | **0.694** | 1.677 | 3.076 | 13.0 | 20.9 | **2.42x** / 4.43x |
| 16 | **0.354** | **27.07** | 1.141 | 1.496 | **3.22x** / 4.23x | **1.779** | 3.132 | 6.061 | 21.1 | 40.1 | 1.76x / 3.41x |
| 32 | **0.647** | **29.63** | 1.985 | 3.013 | 3.07x / 4.66x | **3.913** | 6.307 | 16.293 | 36.8 | 79.7 | 1.61x / 4.16x |
| 64 | **1.535** | **24.98** | 3.640 | 9.210 | 2.37x / **6.00x** | **7.570** | 13.426 | 49.916 | 68.6 | 159.0 | 1.77x / 6.59x |
| 128 | **4.804** | **15.97** | 7.162 | 11.406 | 1.49x / 2.37x | **15.611** | 25.389 | 168.880 | 132.1 | 317.8 | 1.63x / **10.82x** |

- **Explanation:** Using standard vision feature-map resolutions (`16×24` to `64×64`), increasing `B` from `8` to `128` exposes severe per-image kernel launch and `torch.cat` fragmentation overhead in Python loop baselines. `VarlenConv` packs all `B` images into one persistent spatial tile grid, peaking at **`29.63 TFLOPs`** at `B = 32` (`3.07x` faster than `Loop NCHW`) and achieving **`10.82x`** Fwd+Bwd speedup over `Loop (Packed E2E)` at `B = 128` while cutting VRAM by **`58.4%`** (`132.1 MB` vs `317.8 MB`). Note that for these compact maps, `VarlenConv` uses `2–3 MB` more VRAM than pre-split `Loop (NCHW)` (`132.1 MB` vs `129.2 MB` at `B = 128`) due to `ConvMeta` buffers and `wgrad` `split_k` partial sums.

### Real-world vision stages and extreme aspect ratios

<p align="center">
  <img src="Assets/bench_scenarios.png" alt="Speedup and Peak VRAM across 6 Vision Backbone and Extreme Aspect-Ratio Scenarios" width="80%">
</p>

| Scenario | Varlen Fwd (`ms` / `TFLOPs` ↑) | Loop E2E Fwd (`ms` ↓) | Varlen Fwd+Bwd (`ms` / `TFLOPs`) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Resize-Max Fwd+Bwd (`ms` ↓) | Varlen VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) | Speedup vs NCHW / E2E (↑) | VRAM vs Resize-Max (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `extreme_aspect_b16` | **5.472** / 15.75 | 18.446 | **18.223** / 14.19 | 18.491 | 60.832 | 413.225 | **147.8** | 2881.1 | 1.01x / 3.34x | **0.05x** |
| `stage0_stem_b16` | **1.042** / 22.27 | 5.543 | **6.632** / 10.50 | 9.800 | 26.269 | 25.958 | **90.6** | 477.0 | 1.48x / 3.96x | 0.19x |
| `stage1_k5_b16` | **6.025** / 14.27 | 12.433 | **17.839** / 14.46 | 20.394 | 41.825 | 53.974 | **106.5** | 560.6 | 1.14x / 2.34x | 0.19x |
| `stage1to2_down_b32` | **0.383** / **25.04** | 2.926 | **2.987** / 9.63 | 5.703 | 24.778 | 12.436 | **50.3** | 256.4 | **1.91x** / **8.29x** | 0.20x |
| `stage2_k7_b32` | **11.150** / 19.32 | 14.358 | **37.575** / **17.20** | 45.290 | 64.698 | 70.652 | **94.0** | 366.2 | 1.21x / 1.72x | 0.26x |
| `stage3_deep_b64` | **5.195** / 15.23 | 9.227 | **16.335** / 14.53 | 22.325 | 59.689 | 40.287 | **86.2** | 366.8 | 1.37x / 3.65x | 0.24x |

- **Explanation:** In `extreme_aspect_b16` (mixing `16×256`, `256×16`, and `384×384`), `Resize-Max` is forced to upscale all 16 images to `384×384`, consuming `2,881.1 MB` VRAM and `413.225 ms`, whereas `VarlenConv` takes **`147.8 MB`** (`0.05x`, a **94.9%** memory reduction) and runs **`22.68x`** faster. Across all 6 hierarchical backbone stages (`PatchEmbed` stem `48→64`, `k = 5`, `stride = 2` downscale at `25.04 TFLOPs`, `k = 7` at `17.20 TFLOPs` Fwd+Bwd, and deep `D = 256, B = 64`), `VarlenConv` beats both `Loop (NCHW)` (`1.01x – 1.91x`) and `Loop (Packed E2E)` (`1.72x – 8.29x`).

### Stem, downscale, and tile-mode ablations (`B = 8` mixed images)

| Config | Varlen Fwd (`ms` / `TFLOPs` ↑) | Loop NCHW Fwd (`ms` / `TFLOPs`) | Loop E2E Fwd (`ms` / `TFLOPs`) | Varlen Fwd+Bwd (`ms` / `TFLOPs` / `MB`) | Loop NCHW Fwd+Bwd (`ms` / `TFLOPs` / `MB`) | Loop E2E Fwd+Bwd (`ms` / `TFLOPs` / `MB`) |
|---|---:|---:|---:|---:|---:|---:|
| `stem_bk16` | **1.948** / 15.32 | 3.269 / 9.13 | 10.920 / 2.73 | **8.556** / 10.46 / **116.4** | 11.412 / 7.84 / 131.2 | 34.424 / 2.60 / 294.2 |
| `stem_bk64` | 3.022 / 9.87 | 3.337 / 8.94 | 10.950 / 2.73 | 8.838 / 10.13 / **116.4** | 11.214 / 7.98 / 131.2 | 34.395 / 2.60 / 294.2 |
| `downscale_s2` | **0.768** / **25.90** | 2.743 / 7.25 | 12.097 / 1.64 | **5.794** / 10.30 / **101.5** | 9.126 / 6.54 / 106.0 | 29.007 / 2.06 / 265.2 |
| `tile_2d_8x8` | **10.018** / **15.89** | 10.593 / 15.02 | 34.559 / 4.61 | 37.577 / 12.71 / **268.6** | **33.974** / **14.05** / 292.1 | 93.733 / 5.09 / 664.9 |
| `tile_linear_64` | 10.024 / 15.88 | 10.596 / 15.02 | 34.665 / 4.59 | 37.268 / 12.81 / **268.6** | **33.875** / **14.09** / 292.1 | 93.976 / 5.08 / 664.9 |

- **Explanation:** Selecting `BK = 16` (`stem_bk16`) for `D_in = 48` achieves `15.32 TFLOPs` (`1.948 ms`), running **`1.55x`** faster in Forward than `BK = 64` (`stem_bk64`, `9.87 TFLOPs`) by eliminating wasted shared-memory K-tile padding. The `stride = 2` downscale kernel (`downscale_s2`) reaches **`25.90 TFLOPs`**, outperforming `Loop NCHW` by **`3.57x`** and `Loop E2E` by **`15.75x`** in Forward (`1.58x` / `5.01x` in Fwd+Bwd). Both spatial tiling schedules (`tile_2d_8x8` and `tile_linear_64`) deliver nearly identical throughput (`15.89` vs `15.88 TFLOPs`).

---

## Pixel shuffle (K4) benchmarks and NCU profiling

All K4 measurements were collected in `demo.ipynb` on an **NVIDIA Tesla T4 (15 GB, CUDA 13.0, Python 3.13)** using CUDA events (`warmup = 5`, `runs = 20`, reporting median latency). K4 is evaluated against `PyTorch Loop` (`view + permute + reshape`), `Batch Resize-Avg (64×64)`, `Batch Pad-Max`, and the empirical device-to-device `memcpy ceiling` (`torch.clone` on identical byte counts).

<p align="center">
  <img src="Assets/bench_k4_latency.png" alt="K4 VarlenPixelShuffle Latency vs Channels for r=2 and r=4" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_k4_bandwidth.png" alt="K4 Effective Bandwidth vs Memcpy Ceiling for r=2 and r=4" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_k4_vram.png" alt="K4 Peak VRAM Scaling across Mixed-Resolution Batch Sizes" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_k4_ablation.png" alt="K4 Mode 0 vs 1, target_hw Cropping, and Upscale Block Ablations" width="80%">
</p>

### Channel and upscale factor sweep (FP16)

| `r` | `C` | Memcpy ceiling (GB/s) | K4 Fwd (`ms` ↓) | K4 Eff. BW (GB/s ↑) | % Ceiling (↑) | Loop Fwd (`ms` ↓) | Speedup (↑) |
|---:|---:|---:|---:|---:|---:|---:|---:|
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

### Tile-mode, `target_hw`, and ESPCN upscale block ablations

| Case | Latency (`ms` ↓) | Eff. BW (GB/s ↑) | Peak VRAM (`MB` ↓) | Notes |
|---|---:|---:|---:|---|
| `k4_mode0_tgt_off` | 0.647 | 207.3 | **192.00** | Input-row tile, uncropped |
| `k4_mode1_tgt_off` | **0.630** | **212.7** | **192.00** | Output-gather, uncropped |
| `pt_loop_tgt_off` | 1.386 | 96.8 | 256.96 | PyTorch Loop baseline (`2.20x` slower than `mode=1`) |
| `k4_mode0_tgt_on` | 0.641 | 208.9 | **192.00** | Input-row tile with `target_hw` crop (`2.86x` faster vs Loop) |
| `k4_mode1_tgt_on` | **0.623** | **215.0** | **192.00** | Output-gather with `target_hw` crop (`2.94x` faster vs Loop) |
| `pt_loop_tgt_on` | 1.833 | 73.1 | 255.85 | PyTorch Loop with `target_hw` crop |
| `upscale_block_k2_k4` | **2.283** | **36.7** | **224.56** | `VarlenConv2d(64, 256, k=3) + VarlenPixelShuffle(2)` (**1.86x** faster) |
| `upscale_block_pt_loop` | 4.236 | 19.8 | 225.26 | PyTorch Loop `Conv2d + PixelShuffle` |

### Nsight Compute hardware profile (8 configurations)

| Config | Duration (`us` ↓) | DRAM throughput (% ↑) | Global store (`B/sector` ↑) | Global load (`B/sector`) | Active warps (% ↑) | Regs / thread | SMEM / Bank conflicts |
|---|---:|---:|---:|---:|---:|---:|---|
| `r2_c16` | 180.1 | 86.05% | **32.0 / 32** | 24.36 / 32 | 92.77% | 28 | `0 B` / `0` |
| `r2_c64` | 696.6 | 86.62% | **32.0 / 32** | 24.36 / 32 | 93.57% | 28 | `0 B` / `0` |
| `r4_c32` | 357.4 | **86.82%** | **32.0 / 32** | 24.36 / 32 | 93.29% | 28 | `0 B` / `0` |
| `r2_c64_target_hw` | 699.1 | 86.65% | **32.0 / 32** | 23.01 / 32 | 93.86% | 30 | `0 B` / `0` |
| `bwd_r2_c64` | 694.8 | 85.11% | **32.0 / 32** | 24.36 / 32 | **94.45%** | 28 | `0 B` / `0` |
| `bwd_r2_c64_target_hw` | 697.2 | 85.65% | **32.0 / 32** | 23.01 / 32 | 94.41% | 28 | `0 B` / `0` |
| `r2_c64_b_large` (`B=32`) | 564.3 | 86.06% | **32.0 / 32** | 21.92 / 32 | 94.16% | 28 | `0 B` / `0` |
| `r2_c64_b_small` | 14.7 | 56.88% | 29.92 / 32 | 21.50 / 32 | 79.86% | 30 | `0 B` / `0` |

- **Near-ceiling HBM bandwidth:** K4 reaches **`85.8% – 96.4%`** of the empirical `memcpy ceiling` (`190.1 – 218.7 GB/s`) across all channel widths `C = 16..256` and `r in {2, 4}`, with **`85.1% – 86.8%`** sustained DRAM throughput in Nsight Compute and **`100%` (32/32 B/sector)** coalesced 128-bit stores.
- **Zero `target_hw` & activation VRAM overhead:** Enabling `target_hw` adds virtually zero overhead (`699.1 us` vs `696.6 us` in NCU; `0.641 ms` vs `0.647 ms` E2E), keeps `100%` branch uniformity (`0` local spills), and saves `~4.0x` VRAM vs `Batch Pad-Max` at `B = 32` (`~768 MB` vs `~3,072 MB`).
- **Tiny-batch launch bound:** Only `r2_c64_b_small` (`14.7 us`) shows lower DRAM utilization (`56.88%`) because the small grid (`179` CTAs per `ry`) is dominated by kernel launch/tail latency.

### Strengths and limitations

**Strengths:**

- 🚀 **High end-to-end throughput on packed batches:** Eliminates `(L, D) ↔ NCHW` copies and per-image kernel launches, running **`1.72x – 10.82x`** faster than `Loop (Packed E2E)` on Conv (`B = 8..128`), **`1.90x – 2.94x`** faster than `PyTorch Loop` on K4 Pixel Shuffle, and **`1.86x`** faster on full `VarlenConv2d + VarlenPixelShuffle` upscale blocks.
- 💾 **Dramatic VRAM efficiency:** Avoids inter-image padding and batch-max resizing, lowering peak VRAM to **`0.05x – 0.26x`** of `Resize-Max` (`94.9%` savings on extreme aspect ratios) and **`~0.25x`** of `Batch Pad-Max` on K4 (`B = 32`), with `0 B` saved activation VRAM for K4 backward.
- 🧩 **Lossless resolution & aspect-ratio preservation:** Processes `16×256`, `256×16`, odd shapes, and `384×384` images in the exact same packed batch while sharing `(L, D)` memory directly with `Varlen-Attention` and `Vision-Gated-DeltaNet` (verified end-to-end in `HierarchicalVarlenUNet`).
- 🎯 **Verified accuracy, determinism, and PyTorch integration:** Passes all **`223 / 223`** tests (`166` K1–K3, `51` K4 bit-exact with `nn.PixelShuffle` / `target_hw` / `icnr_init_`, and `6` U-Net integration tests) including `MetaTensor` and `torch.compile`.

**Limitations:**

- 🔧 **Architectural and layout constraints:** Requires NVIDIA GPU `sm_75+` (compiled specifically for `sm_75` in `setup.py`), `D_in` / `D_out` / `C` must be multiples of `16` (K4 uses `(r, r, C)` channel order; RGB `C = 3` I/O is handled via `images_to_varlen_patches` / `varlen_patches_to_images` with `C = 48`), and Conv does not support `bias`, `groups > 1`, `dilation > 1`, `bf16`/`fp32` Tensor Core compute, or `stride = 2` with `k ≠ 3`.
- ⚖️ **Backward lag on small-batch, large-resolution, wide-channel/large-kernel layers:** When `B = 8` with large images (`64×96` to `448×320`) and inputs are already pre-split as `NCHW` lists, cuDNN's per-image backward kernels outperform `VarlenConv` Fwd+Bwd at `D = 256, k = 3` (`103.911 ms` vs `138.380 ms`) and `D = 128, k = 5 / 7` (`67.240 ms` vs `84.827 ms`; `141.291 ms` vs `176.662 ms`).
- 📐 **Minor metadata/workspace overhead on tiny feature maps:** On compact feature maps (`B = 8..128`, `16×24` to `64×64`), `ConvMeta` arrays and `wgrad` `split_k` partial-sum buffers add `2–3 MB` over pre-split `Loop (NCHW)` (`132.1 MB` vs `129.2 MB` at `B = 128`), though still far below `Loop (Packed E2E)` (`317.8 MB`).

---

## Installation and usage

### System requirements

- **GPU:** NVIDIA Tesla T4 (`sm_75`) or newer NVIDIA CUDA GPU.
- **Software:** Python `>= 3.10`, PyTorch `>= 2.0` (CUDA build), CUDA Toolkit `>= 11.8` (tested on CUDA `13.0` with PyTorch `2.14.1+cu130`), and CUTLASS (`Third_party/cutlass`).

### Install from a pre-built wheel

If `Wheels/` contains a `.whl` matching your Python ABI (for example `cp313`), install directly without recompiling:

```bash
pip install --no-build-isolation --no-deps Wheels/varlen_convolution-*.whl
```

### Build from source

The package bundles two independent CUDA extensions (`_C` for K1–K3 and `_C_pixel_shuffle` for K4) into a single wheel in `Wheels/`:

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Convolution.git
cd Varlen-Convolution
git submodule update --init --recursive --depth 1

# Compile all CUDA extensions into a combined wheel:
FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w Wheels/ .
# Or reuse ABI-compatible .so files from Wheels/ and compile only missing/new extensions:
# FORCE_REBUILD=0 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w Wheels/ .
pip install --force-reinstall --no-deps Wheels/varlen_convolution-*.whl
```

> [!TIP]
> You can open and run `demo.ipynb` directly on Google Colab (T4 GPU) to automatically clone the repository, reuse or rebuild the combined wheel, execute all `pytest` suites (K1–K4 + U-Net integration), run Nsight Compute (`ncu`), and regenerate all benchmark plots.

### Standalone usage

```python
import torch
from varlen_convolution import PatchEmbed, VarlenConv2d, build_meta

device = torch.device("cuda")
hw_list = [(32, 48), (64, 48), (24, 36)]
cu = [0]
for h, w in hw_list:
    cu.append(cu[-1] + h * w)

x = torch.randn((cu[-1], 48), device=device, dtype=torch.float16, requires_grad=True)
cu_seqlens = torch.tensor(cu, device=device, dtype=torch.int32)
grid_hw = torch.tensor(hw_list, device=device, dtype=torch.int32)

# Stem: D_in=48 -> D_out=64, stride=1
stem = PatchEmbed(out_channels=64, kernel_size=3, in_channels=48).to(device=device, dtype=torch.float16)
x1, cu1, hw1 = stem(x, cu_seqlens, grid_hw)

# Reuse ConvMeta across consecutive stride=1 layers
meta_s1 = build_meta(cu1, hw1, stride=1)
conv1 = VarlenConv2d(64, 64, kernel_size=5, stride=1).to(device=device, dtype=torch.float16)
conv2 = VarlenConv2d(64, 64, kernel_size=3, stride=1).to(device=device, dtype=torch.float16)
h1, cu1, hw1 = conv1(x1, cu1, hw1, meta=meta_s1)
h2, cu1, hw1 = conv2(h1, cu1, hw1, meta=meta_s1)

# Downscale stride=2 (k=3): 64 -> 128
down = VarlenConv2d(64, 128, kernel_size=3, stride=2).to(device=device, dtype=torch.float16)
x2, cu2, hw2 = down(h2, cu1, hw1)

loss = x2.float().pow(2).mean()
loss.backward()
```

### Converting weights from `torch.nn.Conv2d`

```python
import torch.nn as nn
from varlen_convolution import VarlenConv2d, weight_from_torch, weight_to_torch

torch_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False).cuda().half()
varlen_conv = VarlenConv2d(64, 128, kernel_size=3, stride=1).cuda().half()

with torch.no_grad():
    varlen_conv.weight.copy_(weight_from_torch(torch_conv.weight))
    w_back = weight_to_torch(varlen_conv.weight, k_size=3, in_channels=64, out_channels=128)
```

### Sub-pixel upscaling (K4), ICNR init, and RGB patch helpers

```python
import torch
from varlen_convolution import (
    VarlenConv2d,
    VarlenPixelShuffle,
    icnr_init_,
    images_to_varlen_patches,
    varlen_patches_to_images,
)

device = torch.device("cuda")
rgb_imgs = [torch.randn((3, 61, 93), device=device, dtype=torch.float16),
            torch.randn((3, 32, 48), device=device, dtype=torch.float16)]

# Pack variable-size RGB images into (N_total, 48) patches (patch_size=4)
x_pack, cu, grid_hw, orig_hw = images_to_varlen_patches(rgb_imgs, patch_size=4)

# Downscale (s=2) then ESPCN upscale (r=2) back to exact skip grid_hw via target_hw
down = VarlenConv2d(48, 64, kernel_size=3, stride=2).to(device=device, dtype=torch.float16)
up_conv = VarlenConv2d(64, 4 * 48, kernel_size=3, stride=1).to(device=device, dtype=torch.float16)
icnr_init_(up_conv, upscale_factor=2)
ps = VarlenPixelShuffle(upscale_factor=2)

feat_down, cu_d, hw_d = down(x_pack, cu, grid_hw)
feat_up, cu_u, hw_u = up_conv(feat_down, cu_d, hw_d)
y_pack, cu_out, hw_out = ps(feat_up, cu_u, hw_u, target_hw=grid_hw)

# Unpack back to original RGB image shapes
rec_imgs = varlen_patches_to_images(y_pack, cu_out, hw_out, patch_size=4, orig_hw=orig_hw)
```

### Ecosystem integration (`Varlen-Attention` & `Vision-Gated-DeltaNet`)

```bash
git clone --recursive --depth 1 https://github.com/CBG6682/Varlen-Attention.git Third_party/Varlen-Attention
git clone --recursive --depth 1 https://github.com/CBG6682/Vision-Gated-DeltaNet.git Third_party/Vision-Gated-DeltaNet

pip install --no-deps Third_party/Varlen-Attention/wheels/*.whl
pip install --no-deps Third_party/Vision-Gated-DeltaNet/wheels/*.whl
```

```python
from Benchmark.integration_model import HierarchicalVarlenVisionNet
from Benchmark.integration_unet_model import HierarchicalVarlenUNet

# Encoder classifier (K1-K3)
model = HierarchicalVarlenVisionNet(num_classes=16).cuda().half()
logits, cu_out, hw_out = model(x, cu_seqlens, grid_hw)

# Encoder-Decoder U-Net (K1-K4 + VisionDeltaBlock + VarlenCrossAttention1D)
unet = HierarchicalVarlenUNet(in_channels=48, base_channels=64, out_channels=48, fuse="add").cuda().half()
out_patches, cu_dec, hw_dec = unet(x, cu_seqlens, grid_hw)
```

### Verification and benchmarking

```bash
pytest Tests/test_correctness.py Tests/test_pixel_shuffle.py -v
pytest Tests/test_integration.py Tests/test_integration_unet.py -v
python Benchmark/bench_varlen_conv.py --save-dir Assets/
python Benchmark/bench_pixel_shuffle.py --save-dir Assets/
ncu --set full -k "regex:kernel_varlen_pixel_shuffle" --launch-skip 1 --launch-count 1 -o Benchmark/ncu_k4_r2_c64 python Benchmark/profile_ncu_pixel_shuffle.py --config r2_c64
```
