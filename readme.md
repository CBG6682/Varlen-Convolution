<h1 align="center">
  <img src="Assets/title.svg" alt="Varlen Convolution" width="720">
</h1>

<p align="center"><em>Dense 2D Variable-Length Convolution cho batch ảnh đa độ phân giải đóng gói nối tiếp (Packed Varlen), tương thích trực tiếp với Varlen-Attention và Vision-Gated-DeltaNet</em></p>

<p align="center">
  <img src="https://img.shields.io/github/last-commit/CBG6682/Varlen-Convolution?style=flat&logo=git&logoColor=white&labelColor=454545&color=7C4DFF" alt="last commit">
  <img src="https://img.shields.io/github/languages/top/CBG6682/Varlen-Convolution?style=flat&labelColor=454545&color=7C4DFF" alt="top language">
  <img src="https://img.shields.io/badge/Arch-SM75%2B%20(T4)-7C4DFF?style=flat&logo=nvidia&logoColor=white&labelColor=454545" alt="arch">
  <img src="https://img.shields.io/badge/Tests-166%20passed-7C4DFF?style=flat&logo=pytest&logoColor=white&labelColor=454545" alt="tests">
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

| **10.82x** | **29.63 TFLOPs** | **0.05x – 0.16x VRAM** | **166 / 166** |
|:---:|:---:|:---:|:---:|
| Nhanh hơn Loop E2E (`B=128`) | Thông lượng đỉnh Forward (`B=32`) | Giảm Peak VRAM vs Resize-Max | Test độ chính xác và biên |

</div>

<details>
<summary><b>Table of Contents</b></summary>

- [Tổng quan và hệ sinh thái tích hợp](#tổng-quan-và-hệ-sinh-thái-tích-hợp)
- [Các dạng hỗ trợ và ràng buộc đầu vào](#các-dạng-hỗ-trợ-và-ràng-buộc-đầu-vào)
- [Ưu điểm và nhược điểm](#ưu-điểm-và-nhược-điểm)
- [Cài đặt](#cài-đặt)
- [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
- [Benchmark và phân tích kết quả](#benchmark-và-phân-tích-kết-quả)

</details>

---

## Tổng quan và hệ sinh thái tích hợp

`Varlen Convolution` (`varlen_convolution`) là thư viện tích chập 2D dày đặc chạy trực tiếp trên batch ảnh đa độ phân giải đóng gói nối tiếp `(L_total, D)`. Thư viện giữ nguyên tỷ lệ khung hình và chi tiết gốc của từng ảnh mà không cần resize hay chèn padding giữa các ảnh.

Dự án được thiết kế để dùng chung trực tiếp trên cùng định dạng packed `(L_total, D)` với hai thư viện cùng hệ sinh thái:

- **[Varlen-Attention](https://github.com/CBG6682/Varlen-Attention):** Cung cấp lớp `VarlenCrossAttention1D` xử lý attention biến chiều dài trên chuỗi packed.
- **[Vision-Gated-DeltaNet](https://github.com/CBG6682/Vision-Gated-DeltaNet):** Cung cấp khối `VisionDeltaBlock` xử lý quét tuyến tính hai chiều theo thứ tự row-major varlen.

```mermaid
flowchart LR
    IN["Packed Tokens (L0, 48)"] --> STEM["PatchEmbed (s=1)"]
    STEM --> CONV1["VarlenConv2d (s=1)"]
    CONV1 --> GDN["VisionDeltaBlock"]
    GDN --> DOWN["VarlenConv2d (s=2)"]
    DOWN --> SRA["VarlenConv2d (s=2)"]
    DOWN --> XATTN["VarlenCrossAttention1D"]
    SRA --> XATTN
```

Toàn bộ luồng xử lý chạy xuyên suốt trên tensor packed `(L, D)` mà không cần tách/ghép `NCHW` ở các tầng trung gian (mô hình mẫu tại `Benchmark/integration_model.py`).

---

## Các dạng hỗ trợ và ràng buộc đầu vào

| Thành phần | Quy ước và giá trị hỗ trợ | Ghi chú |
|---|---|---|
| **Tensor đầu vào `x`** | `(L_total, D_in)`, `torch.float16`, contiguous, căn chỉnh 16 B | Nối tiếp theo thứ tự row-major `(y * W_i + x)` |
| **Metadata batch** | `cu_seqlens: (B + 1,) int32`, `grid_hw: (B, 2) int32` | `cu[i+1] - cu[i] == H_i * W_i`; hỗ trợ `B = 0`, `L = 0` |
| **Trọng số `weight`** | `(k^2 * D_in, D_out)`, `torch.float16` (hoặc `float32` ở `nn.Module`) | Không bias (`bias=False`); hỗ trợ `weight_from_torch` / `weight_to_torch` |
| **Số kênh (`D_in`, `D_out`)** | `> 0` và chia hết cho `16` | Hỗ trợ cả lớp Stem `D_in = 48` (`PatchEmbed`) |
| **Kernel và Stride** | `stride = 1`: `k in {3, 5, 7}` · `stride = 2`: `k = 3` | Padding tự động `k // 2`; `s=2` ra `ceil(H/2) × ceil(W/2)` |
| **Kích thước và tỷ lệ ảnh** | Hỗ trợ kích thước lẻ và lệch tỷ lệ cực đại | Đã kiểm chứng `1×64`, `64×1`, `3×127`, `16×256`, `256×16`, `17×19` |
| **PyTorch Ecosystem** | Autograd (`Fwd`, `Dgrad`, `Wgrad`), `MetaTensor`, `torch.compile` | Hỗ trợ tái sử dụng `ConvMeta` (`build_meta`) qua nhiều layer `stride=1` |

> [!NOTE]
> `VarlenConv2d` và `PatchEmbed` tự động ép `x` về `torch.float16` contiguous nếu cần và trả về `(y, cu_out, hw_out)` để truyền thẳng sang lớp kế tiếp.

---

## Ưu điểm và nhược điểm

### Ưu điểm

- 🚀 **Nhanh vượt trội trong kịch bản Packed End-to-End và batch vừa/lớn:** Loại bỏ hoàn toàn chi phí tách/ghép `(L, D) ↔ NCHW` và launch overhead từng ảnh, đạt tốc độ nhanh hơn `1.61x – 2.42x` so với `Loop (NCHW)` và `3.41x – 10.82x` so với `Loop (Packed E2E)` khi `B = 8..128`.
- 💾 **Tiết kiệm VRAM tối đa:** Không đệm giữa các ảnh và không cần resize lên kích thước lớn nhất trong batch, giảm Peak VRAM xuống còn `0.05x – 0.16x` so với `Resize-Max` và thấp hơn `13% – 15%` so với `Loop (NCHW)`.
- 🧩 **Giữ nguyên đặc trưng gốc và tích hợp trực tiếp:** Bảo toàn mọi độ phân giải và tỷ lệ khung hình trên cùng layout packed của `Varlen-Attention` và `Vision-Gated-DeltaNet`.
- 🎯 **Độ chính xác và tính tất định cao:** Toàn bộ `166` bài kiểm thử độ chính xác (đối chiếu `F.conv2d` FP32), tính tất định bit-exact và `torch.compile` đều đạt `100%`.

### Nhược điểm và giới hạn

- 🔧 **Ràng buộc kích thước và phần cứng:** Yêu cầu GPU NVIDIA `sm_75+` (CUDA), `D_in` và `D_out` phải chia hết cho `16`, chưa hỗ trợ `bias`, `groups > 1`, `dilation > 1`, và chỉ hỗ trợ `k = 3` khi `stride = 2`.
- ⚖️ **Không vượt trội cuDNN Loop ở batch nhỏ ảnh quá lớn (`B = 8`, `k = 3, D = 256`):** Khi mỗi ảnh có hàng chục nghìn pixel và đã tách sẵn thành danh sách tensor `NCHW` độc lập (không tính pack/unpack), cuDNN vẫn nhanh hơn ở pha Backward (`103.9 ms` vs `138.4 ms` ở `D = 256`).

---

## Cài đặt

### Yêu cầu hệ thống

- **GPU:** NVIDIA Tesla T4 (`sm_75`) hoặc GPU NVIDIA tương thích CUDA.
- **Phần mềm:** Python `>= 3.10`, PyTorch `>= 2.0` (bản CUDA), CUDA Toolkit `>= 11.8`, CUTLASS (`Third_party/cutlass`).

### Cài đặt từ wheel dựng sẵn

Nếu trong `Wheels/` đã có sẵn file `.whl` khớp phiên bản Python ABI (ví dụ `cp313`), cài đặt trực tiếp không cần biên dịch lại:

```bash
pip install --no-build-isolation --no-deps Wheels/varlen_convolution-*.whl
```

### Biên dịch từ mã nguồn

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Convolution.git
cd Varlen-Convolution
git submodule update --init --recursive --depth 1

FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w Wheels/ .
pip install --force-reinstall --no-deps Wheels/varlen_convolution-*.whl
```

> [!TIP]
> Có thể mở và chạy trực tiếp `demo.ipynb` trên Google Colab (GPU T4) để tự động tải repo, tái sử dụng hoặc rebuild wheel, chạy toàn bộ `pytest` và tái tạo biểu đồ benchmark.

---

## Hướng dẫn sử dụng

### Sử dụng độc lập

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

# Tai su dung ConvMeta cho nhieu lop stride=1 lien tiep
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

### Chuyển đổi trọng số từ `torch.nn.Conv2d`

```python
import torch.nn as nn
from varlen_convolution import VarlenConv2d, weight_from_torch, weight_to_torch

torch_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False).cuda().half()
varlen_conv = VarlenConv2d(64, 128, kernel_size=3, stride=1).cuda().half()

with torch.no_grad():
    varlen_conv.weight.copy_(weight_from_torch(torch_conv.weight))
    w_back = weight_to_torch(varlen_conv.weight, k_size=3, in_channels=64, out_channels=128)
```

### Dùng chung với `Varlen-Attention` và `Vision-Gated-DeltaNet`

```bash
git clone --recursive --depth 1 https://github.com/CBG6682/Varlen-Attention.git Third_party/Varlen-Attention
git clone --recursive --depth 1 https://github.com/CBG6682/Vision-Gated-DeltaNet.git Third_party/Vision-Gated-DeltaNet

pip install --no-deps --no-build-isolation Third_party/Varlen-Attention
pip install --no-deps --no-build-isolation Third_party/Vision-Gated-DeltaNet
```

```python
from Benchmark.integration_model import HierarchicalVarlenVisionNet

model = HierarchicalVarlenVisionNet(num_classes=16).cuda().half()
logits, cu_out, hw_out = model(x, cu_seqlens, grid_hw)
```

### Kiểm thử và chạy benchmark

```bash
pytest Tests/test_correctness.py -v
pytest Tests/test_integration.py -v
python Benchmark/bench_varlen_conv.py --save-dir Assets/
```

---

## Benchmark và phân tích kết quả

Mọi số liệu được đo trên **NVIDIA Tesla T4 (15 GB, CUDA 13.0, PyTorch 2.14.1)** bằng CUDA events (`warmup = 10`, `iters = 30`, lấy median), với upstream gradient `dy` contiguous cho tất cả phương pháp:

- **`VarlenConv`:** Thực thi trực tiếp trên tensor packed `(L, D)`.
- **`Loop (NCHW)`:** Tách sẵn thành `B` tensor `(1, C, H_i, W_i)` ở ngoài vùng đo rồi lặp `F.conv2d`.
- **`Loop (Packed E2E)`:** Nhận đầu vào packed `(L, D)`, tách sang `NCHW`, lặp `F.conv2d` rồi ghép lại về `(L, D)`.
- **`Resize-256` và `Resize-Max`:** Nội suy bilinear toàn batch về `256×256` hoặc kích thước lớn nhất rồi gọi batched `F.conv2d`.

### Channel sweep (`k = 3, stride = 1, B = 8` ảnh `64×96` đến `448×320`)

<p align="center">
  <img src="Assets/bench_latency.png" alt="So sánh Latency Forward và Fwd+Bwd theo số kênh và kích thước kernel" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_tflops.png" alt="So sánh thông lượng TFLOPs theo số kênh và cấu hình Ablation" width="80%">
</p>

<p align="center">
  <img src="Assets/bench_vram.png" alt="So sánh Peak VRAM Forward và Fwd+Bwd theo số kênh" width="80%">
</p>

| `D` | Varlen Fwd (`ms` ↓) | Loop NCHW Fwd (`ms` ↓) | Loop E2E Fwd (`ms` ↓) | Resize-256 Fwd (`ms` ↓) | Resize-Max Fwd (`ms` ↓) | Varlen Fwd VRAM (`MB` ↓) | Loop NCHW VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3.181 | **3.172** | 13.101 | 4.160 | 10.616 | **66.0** | 93.8 | 672.1 |
| 96 | **7.515** | 7.638 | 25.085 | 8.088 | 20.085 | **98.8** | 140.0 | 1010.0 |
| 128 | **8.167** | 8.836 | 32.597 | 10.894 | 28.125 | **131.8** | 187.9 | 1344.3 |
| 192 | 25.406 | 24.429 | 78.254 | **24.397** | 63.813 | **197.6** | 279.6 | 2016.6 |
| 256 | 34.896 | **32.517** | 117.843 | 36.026 | 93.899 | **263.5** | 373.1 | 2690.1 |

| `D` | Varlen Fwd+Bwd (`ms` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Resize-Max Fwd+Bwd (`ms` ↓) | Varlen VRAM (`MB` ↓) | Loop E2E VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) | Speedup vs E2E (↑) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | **7.954** | 10.399 | 37.889 | 39.529 | **133.3** | 341.4 | 840.2 | **4.76x** |
| 96 | 26.070 | **23.098** | 67.568 | 78.810 | **200.5** | 498.5 | 1286.6 | **2.59x** |
| 128 | 29.111 | **27.979** | 88.576 | 101.354 | **268.6** | 664.9 | 1714.3 | **3.04x** |
| 192 | 81.221 | **77.917** | 192.697 | 242.956 | **407.0** | 995.9 | 2523.0 | **2.37x** |
| 256 | 138.380 | **103.911** | 271.176 | 330.545 | **547.2** | 1331.8 | 3364.3 | **1.96x** |

- **Giải thích kết quả:** `VarlenConv` luôn tiêu thụ Peak VRAM thấp nhất (`0.16x` so với `Resize-Max` và `0.41x` so với `Loop E2E`) vì không có bước tạo bản sao `NCHW` hay padding. Ở `B = 8` ảnh rất lớn, `Loop (NCHW)` tách sẵn gần như không bị launch overhead nên ngang bằng ở Forward và nhanh hơn ở Backward `D = 256`, nhưng khi đặt trong pipeline thực tế `Loop (Packed E2E)`, `VarlenConv` vẫn nhanh hơn `1.96x – 4.76x`.

### Batch-size scaling (`B = 8..128`, `D = 128, k = 3, stride = 1`)

<p align="center">
  <img src="Assets/bench_batch_scaling.png" alt="Latency và Speedup của VarlenConv khi tăng Batch Size từ 8 lên 128" width="80%">
</p>

| `B` | Varlen Fwd (`ms` ↓) | Varlen Fwd (`TFLOPs` ↑) | Loop NCHW Fwd (`ms` ↓) | Loop E2E Fwd (`ms` ↓) | Varlen Fwd+Bwd (`ms` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Speedup Fwd+Bwd vs E2E (↑) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **0.213** | **22.49** | 0.526 | 0.869 | **0.694** | 1.677 | 3.076 | **4.43x** |
| 16 | **0.354** | **27.07** | 1.141 | 1.496 | **1.779** | 3.132 | 6.061 | **3.41x** |
| 32 | **0.647** | **29.63** | 1.985 | 3.013 | **3.913** | 6.307 | 16.293 | **4.16x** |
| 64 | **1.535** | **24.98** | 3.640 | 9.210 | **7.570** | 13.426 | 49.916 | **6.59x** |
| 128 | **4.804** | **15.97** | 7.162 | 11.406 | **15.611** | 25.389 | 168.880 | **10.82x** |

- **Giải thích kết quả:** Khi số lượng ảnh tăng từ `8` lên `128`, `Loop` phải thực hiện `B` lần gọi `F.conv2d` kèm `view/permute/cat`, làm thời gian tăng nhanh ở cả Forward lẫn Backward. `VarlenConv` gộp toàn bộ batch vào 1 lần thực thi duy nhất, đạt đỉnh **`29.63 TFLOPs`** ở `B = 32` và nhanh hơn **`10.82x`** so với `Loop (Packed E2E)` ở `B = 128`.

### Kịch bản vision thực tế và tỷ lệ lệch cực đại

<p align="center">
  <img src="Assets/bench_scenarios.png" alt="Speedup và Peak VRAM của VarlenConv trên 6 kịch bản Vision thực tế" width="80%">
</p>

| Kịch bản | Varlen Fwd (`ms` ↓) | Varlen Fwd+Bwd (`ms` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓) | Loop E2E Fwd+Bwd (`ms` ↓) | Resize-Max Fwd+Bwd (`ms` ↓) | Varlen VRAM (`MB` ↓) | Resize-Max VRAM (`MB` ↓) | Speedup vs E2E (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `extreme_aspect_b16` | **5.472** | **18.223** | 18.491 | 60.832 | 413.225 | **147.8** | 2881.1 | **3.34x** |
| `stage0_stem_b16` | **1.042** | **6.632** | 9.800 | 26.269 | 25.958 | **90.6** | 477.0 | **3.96x** |
| `stage1_k5_b16` | **6.025** | **17.839** | 20.394 | 41.825 | 53.974 | **106.5** | 560.6 | **2.34x** |
| `stage1to2_down_b32` | **0.383** | **2.987** | 5.703 | 24.778 | 12.436 | **50.3** | 256.4 | **8.29x** |
| `stage2_k7_b32` | **11.150** | **37.575** | 45.290 | 64.698 | 70.652 | **94.0** | 366.2 | **1.72x** |
| `stage3_deep_b64` | **5.195** | **16.335** | 22.325 | 59.689 | 40.287 | **86.2** | 366.8 | **3.65x** |

- **Giải thích kết quả:** Trong `extreme_aspect_b16` (trộn `16×256`, `256×16`, `384×384`), `Resize-Max` bị ép phóng to cả batch lên `384×384` nên tốn `2,881.1 MB` VRAM và `413.2 ms`, trong khi `VarlenConv` chỉ dùng **`147.8 MB`** (`0.05x`) và nhanh hơn **`22.7x`**. Trên toàn bộ 6 kịch bản vision từ Stem (`48→64`), `k = 5`, Downscale `stride = 2` (`25.04 TFLOPs`), `k = 7` đến Deep `B = 64`, `VarlenConv` đều thắng cả `Loop (NCHW)` lẫn `Loop (Packed E2E)` (`1.72x – 8.29x`).
