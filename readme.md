<h1 align="center">
  <img src="Assets/title.svg" alt="Varlen Convolution" width="720">
</h1>

<p align="center"><em>Dense 2D Variable-Length Convolution cho batch ảnh đa độ phân giải đóng gói nối tiếp (Packed Varlen), tương thích hoàn toàn với Varlen-Attention và Vision-Gated-DeltaNet</em></p>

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
| Nhanh hơn Loop Packed E2E (`B=128`) | Thông lượng đỉnh Forward (`B=32`) | Giảm Peak VRAM so với Resize-Max | Test độ chính xác & biên |

</div>

<details>
<summary><b>Mục lục</b></summary>

- [Tổng quan và hệ sinh thái tích hợp](#tổng-quan-và-hệ-sinh-thái-tích-hợp)
- [Các dạng hỗ trợ và ràng buộc đầu vào](#các-dạng-hỗ-trợ-và-ràng-buộc-đầu-vào)
- [Ưu điểm và nhược điểm](#ưu-điểm-và-nhược-điểm)
- [Cài đặt](#cài-đặt)
- [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
- [Benchmark và phân tích kết quả](#benchmark-và-phân-tích-kết-quả)

</details>

---

## Tổng quan và hệ sinh thái tích hợp

`Varlen Convolution` (`varlen_convolution`) là thư viện tích chập 2D dày đặc (Dense 2D Convolution) chạy trực tiếp trên batch ảnh đa độ phân giải được đóng gói nối tiếp (`(L_total, D)`), giúp giữ nguyên tỷ lệ khung hình và chi tiết patch gốc mà không cần resize, không đệm token giữa các ảnh và không vật chất hóa ma trận `im2col`.

Thư viện được thiết kế ngay từ đầu để dùng chung liền mạch trên cùng một định dạng tensor `(L_total, D)` + `(cu_seqlens, grid_hw)` với hai dự án cùng hệ sinh thái:

- **[Varlen-Attention](https://github.com/CBG6682/Varlen-Attention):** Cung cấp lớp `VarlenCrossAttention1D` xử lý attention biến chiều dài trên chuỗi packed.
- **[Vision-Gated-DeltaNet](https://github.com/CBG6682/Vision-Gated-DeltaNet):** Cung cấp khối `VisionDeltaBlock` xử lý quét tuyến tính hai chiều theo thứ tự row-major varlen.

```mermaid
flowchart LR
    IN["Packed Tokens (L0, 48)"] --> STEM["PatchEmbed (s=1, 48->64)"]
    STEM --> CONV1["VarlenConv2d (s=1, 64->64)"]
    CONV1 --> GDN["VisionDeltaBlock (d=64)"]
    GDN --> DOWN["VarlenConv2d (s=2, 64->128)"]
    DOWN --> SRA["VarlenConv2d (s=2, 128->128)"]
    DOWN --> XATTN["VarlenCrossAttention1D"]
    SRA --> XATTN
```

Toàn bộ pipeline trên chạy xuyên suốt trên tensor packed `(L, D)` mà không cần tách/ghép `NCHW ↔ (L, D)` ở bất kỳ tầng trung gian nào (xem mô hình mẫu tại `Benchmark/integration_model.py`).

---

## Các dạng hỗ trợ và ràng buộc đầu vào

### Bảng cấu hình được hỗ trợ

| Thành phần | Giá trị / Quy ước hỗ trợ | Ghi chú |
|---|---|---|
| **Tensor đầu vào `x`** | `(L_total, D_in)`, `torch.float16`, contiguous, căn chỉnh 16 B | Các ảnh nối tiếp theo thứ tự row-major `(y * W_i + x)` |
| **Metadata batch** | `cu_seqlens: (B + 1,) int32`, `grid_hw: (B, 2) int32` | `cu[i+1] - cu[i] == H_i * W_i`; hỗ trợ `B = 0` và `L = 0` |
| **Trọng số `weight`** | `(k^2 * D_in, D_out)`, `torch.float16` (hoặc `float32` ở `nn.Module`) | Không bias (`bias=False`); có helper `weight_from_torch` / `weight_to_torch` |
| **Số kênh (`D_in`, `D_out`)** | `> 0` và chia hết cho `16` | Hỗ trợ cả lớp Stem `D_in = 48` (`PatchEmbed`) |
| **Kernel & Stride** | `stride = 1`: `k in {3, 5, 7}` · `stride = 2`: `k = 3` | Padding tự động `k // 2`; `s=2` ra kích thước `ceil(H/2) × ceil(W/2)` |
| **Kích thước ảnh & Tỷ lệ** | Hỗ trợ kích thước lẻ và lệch tỷ lệ cực đại | Đã kiểm chứng `1×64`, `64×1`, `3×127`, `16×256`, `256×16`, `17×19` |
| **PyTorch Ecosystem** | Autograd (`Fwd`, `Dgrad`, `Wgrad`), `MetaTensor`, `torch.compile` | Hỗ trợ tái sử dụng `ConvMeta` (`build_meta`) qua nhiều layer `stride=1` |

> [!NOTE]
> `VarlenConv2d` và `PatchEmbed` tự động ép `x` về `torch.float16` contiguous nếu đầu vào có dtype hoặc layout khác, đồng thời trả về bộ 3 `(y, cu_out, hw_out)` để truyền thẳng sang lớp kế tiếp.

---

## Ưu điểm và nhược điểm

### Ưu điểm

- 🚀 **Nhanh vượt trội trong kịch bản Packed End-to-End và Batch vừa/lớn:** Loại bỏ hoàn toàn chi phí tách/ghép `(L, D) ↔ NCHW` và launch overhead của vòng lặp từng ảnh, đạt tốc độ nhanh hơn `1.61x – 2.42x` so với `Loop (NCHW)` và `3.41x – 10.82x` so với `Loop (Packed E2E)` khi `B = 8..128`.
- 💾 **Tiết kiệm VRAM tối đa:** Không đệm giữa các ảnh và không cần resize lên kích thước lớn nhất trong batch, giảm Peak VRAM xuống còn `0.05x – 0.16x` so với `Resize-Max` (ví dụ `147.8 MB` vs `2,881.1 MB` ở `extreme_aspect_b16`), và thấp hơn `13% – 15%` ngay cả so với `Loop (NCHW)`.
- 🧩 **Giữ nguyên đặc trưng không gian & tích hợp trực tiếp:** Xử lý ảnh ở mọi độ phân giải và tỷ lệ khung hình gốc trên cùng layout packed của `Varlen-Attention` và `Vision-Gated-DeltaNet`.
- 🎯 **Độ chính xác và tính tất định cao:** Toàn bộ `166` bài kiểm thử độ chính xác (so với `F.conv2d` FP32 chuẩn), tính tất định bit-exact và `torch.compile` đều đạt `100%`.

### Nhược điểm và giới hạn

- 🔧 **Ràng buộc kích thước & phần cứng:** Yêu cầu GPU NVIDIA kiến trúc `sm_75+` (CUDA), `D_in` và `D_out` phải chia hết cho `16`, chưa hỗ trợ `bias`, `groups > 1`, `dilation > 1`, và chỉ hỗ trợ `k = 3` khi `stride = 2`.
- ⚖️ **Không vượt trội cuDNN Loop ở batch nhỏ ảnh quá lớn (`B = 8`, `k = 3, D = 256`):** Khi mỗi ảnh có hàng chục nghìn pixel và tách sẵn thành các tensor `NCHW` độc lập (không tính chi phí pack/unpack), cuDNN vẫn nhanh hơn ở pha Backward (`103.9 ms` vs `138.4 ms` ở `D = 256`) nhờ các thuật toán riêng cho ảnh lớn đơn lẻ.

---

## Cài đặt

### Yêu cầu hệ thống

- **GPU:** NVIDIA Tesla T4 (`sm_75`) hoặc GPU NVIDIA tương thích CUDA.
- **Phần mềm:** Python `>= 3.10`, PyTorch `>= 2.0` (bản CUDA), CUDA Toolkit `>= 11.8`, CUTLASS (`Third_party/cutlass`).

### Cách 1: Cài đặt từ wheel dựng sẵn (`Wheels/`)

Nếu trong `Wheels/` đã có sẵn file `.whl` khớp phiên bản Python ABI (ví dụ `cp313`), cài đặt trực tiếp không cần biên dịch lại:

```bash
pip install --no-build-isolation --no-deps Wheels/varlen_convolution-*.whl
```

### Cách 2: Biên dịch từ mã nguồn

```bash
git clone --recursive https://github.com/CBG6682/Varlen-Convolution.git
cd Varlen-Convolution
git submodule update --init --recursive --depth 1

# Đóng gói wheel vào Wheels/ và cài đặt
FORCE_REBUILD=1 MAX_JOBS=2 pip wheel --no-deps --no-build-isolation -w Wheels/ .
pip install --force-reinstall --no-deps Wheels/varlen_convolution-*.whl
```

> [!TIP]
> Bạn có thể mở và chạy trực tiếp `demo.ipynb` trên Google Colab (GPU T4) để tự động tải repo, tái sử dụng hoặc rebuild wheel, chạy toàn bộ `pytest` và tái tạo biểu đồ benchmark.

---

## Hướng dẫn sử dụng

### 1. Sử dụng độc lập (`VarlenConv2d`, `PatchEmbed`, `ConvMeta`)

```python
import torch
from varlen_convolution import PatchEmbed, VarlenConv2d, build_meta

device = torch.device("cuda")

# Batch gồm 3 ảnh đa độ phân giải: (32, 48), (64, 48), (24, 36)
hw_list = [(32, 48), (64, 48), (24, 36)]
cu = [0]
for h, w in hw_list:
    cu.append(cu[-1] + h * w)

x = torch.randn((cu[-1], 48), device=device, dtype=torch.float16, requires_grad=True)
cu_seqlens = torch.tensor(cu, device=device, dtype=torch.int32)
grid_hw = torch.tensor(hw_list, device=device, dtype=torch.int32)

# 1. Stem: D_in=48 -> D_out=64, stride=1
stem = PatchEmbed(out_channels=64, kernel_size=3, in_channels=48).to(device=device, dtype=torch.float16)
x1, cu1, hw1 = stem(x, cu_seqlens, grid_hw)

# 2. Tái sử dụng ConvMeta cho nhiều lớp stride=1 liên tiếp để tránh tính lại schedule
meta_s1 = build_meta(cu1, hw1, stride=1)
conv1 = VarlenConv2d(64, 64, kernel_size=5, stride=1).to(device=device, dtype=torch.float16)
conv2 = VarlenConv2d(64, 64, kernel_size=3, stride=1).to(device=device, dtype=torch.float16)

h1, cu1, hw1 = conv1(x1, cu1, hw1, meta=meta_s1)
h2, cu1, hw1 = conv2(h1, cu1, hw1, meta=meta_s1)

# 3. Downscale stride=2 (k=3): 64 -> 128
down = VarlenConv2d(64, 128, kernel_size=3, stride=2).to(device=device, dtype=torch.float16)
x2, cu2, hw2 = down(h2, cu1, hw1)

loss = x2.float().pow(2).mean()
loss.backward()
```

### 2. Chuyển đổi trọng số từ `torch.nn.Conv2d`

```python
import torch.nn as nn
from varlen_convolution import VarlenConv2d, weight_from_torch, weight_to_torch

torch_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False).cuda().half()
varlen_conv = VarlenConv2d(64, 128, kernel_size=3, stride=1).cuda().half()

with torch.no_grad():
    varlen_conv.weight.copy_(weight_from_torch(torch_conv.weight))
    w_back = weight_to_torch(varlen_conv.weight, k_size=3, in_channels=64, out_channels=128)
```

### 3. Dùng chung với `Varlen-Attention` và `Vision-Gated-DeltaNet`

Cài đặt thêm 2 thư viện đồng hành và chạy thử mô hình phân cấp trong `Benchmark/integration_model.py`:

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

### 4. Chạy kiểm thử và benchmark

```bash
pytest Tests/test_correctness.py -v
pytest Tests/test_integration.py -v
python Benchmark/bench_varlen_conv.py --save-dir Assets/
```

---

## Benchmark và phân tích kết quả

Tất cả benchmark được đo trên **NVIDIA Tesla T4 (15 GB, CUDA 13.0, PyTorch 2.14.1)** bằng CUDA events (`warmup = 10`, `iters = 30`, lấy median), với upstream gradient `dy` contiguous cho mọi phương pháp.

Các baseline đối chiếu:
- **`VarlenConv`:** Chạy trực tiếp trên tensor packed `(L, D)`.
- **`Loop (NCHW)`:** Dữ liệu đã được tách sẵn thành danh sách `B` tensor `(1, C, H_i, W_i)` ở ngoài vùng đo rồi lặp `F.conv2d`.
- **`Loop (Packed E2E)`:** Nhận cùng đầu vào packed `(L, D)`, tách từng ảnh sang `NCHW`, chạy `F.conv2d`, rồi ghép lại về `(L, D)` — phản ánh đúng chi phí khi thay thế trực tiếp `VarlenConv2d` trong pipeline varlen.
- **`Resize-256` & `Resize-Max`:** Nội suy bilinear toàn batch về `256×256` hoặc kích thước lớn nhất trong batch rồi gọi batched `F.conv2d`.

### 1. Channel Sweep (`k = 3, stride = 1`, `B = 8` ảnh mixed `64×96` đến `448×320`)

<p align="center">
  <img src="Assets/bench_latency.png" alt="So sánh Latency Forward và Fwd+Bwd theo số kênh và kích thước kernel" width="90%">
</p>

<p align="center">
  <img src="Assets/bench_tflops.png" alt="So sánh thông lượng TFLOPs theo số kênh và cấu hình Ablation" width="90%">
</p>

<p align="center">
  <img src="Assets/bench_vram.png" alt="So sánh Peak VRAM Forward và Fwd+Bwd theo số kênh" width="85%">
</p>

| `D` | Varlen Fwd (`ms` ↓ / `TF` ↑ / `MB` ↓) | Loop NCHW Fwd | Loop E2E Fwd | Resize-256 Fwd | Resize-Max Fwd |
|---:|---:|---:|---:|---:|---:|
| `64` | 3.181 / 12.51 / **66.0** | **3.172** / **12.54** / 93.8 | 13.101 / 3.04 / 145.4 | 4.160 / 256.4 | 10.616 / 672.1 |
| `96` | **7.515** / **11.91** / **98.8** | 7.638 / 11.72 / 140.0 | 25.085 / 3.57 / 218.5 | 8.088 / 384.5 | 20.085 / 1010.0 |
| `128` | **8.167** / **19.49** / **131.8** | 8.836 / 18.01 / 187.9 | 32.597 / 4.88 / 291.0 | 10.894 / 512.3 | 28.125 / 1344.3 |
| `192` | 25.406 / 14.09 / **197.6** | 24.429 / 14.66 / 279.6 | 78.254 / 4.58 / 435.8 | **24.397** / 769.0 | 63.813 / 2016.6 |
| `256` | 34.896 / 18.24 / **263.5** | **32.517** / **19.58** / 373.1 | 117.843 / 5.40 / 582.0 | 36.026 / 1025.5 | 93.899 / 2690.1 |

| `D` | Varlen Fwd+Bwd (`ms` ↓ / `TF` ↑ / `MB` ↓) | Loop NCHW Fwd+Bwd | Loop E2E Fwd+Bwd | Resize-Max Fwd+Bwd | Speedup vs E2E ↑ | VRAM vs Resize-Max ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| `64` | **7.954** / **15.01** / **133.3** | 10.399 / 11.48 / 154.2 | 37.889 / 3.15 / 341.4 | 39.529 / 840.2 | **4.76x** | **0.16x** |
| `96` | 26.070 / 10.30 / **200.5** | **23.098** / **11.63** / 218.0 | 67.568 / 3.97 / 498.5 | 78.810 / 1286.6 | **2.59x** | **0.16x** |
| `128` | 29.111 / 16.40 / **268.6** | **27.979** / **17.06** / 292.1 | 88.576 / 5.39 / 664.9 | 101.354 / 1714.3 | **3.04x** | **0.16x** |
| `192` | 81.221 / 13.23 / **407.0** | **77.917** / **13.79** / 436.0 | 192.697 / 5.57 / 995.9 | 242.956 / 2523.0 | **2.37x** | **0.16x** |
| `256` | 138.380 / 13.80 / **547.2** | **103.911** / **18.38** / 627.5 | 271.176 / 7.04 / 1331.8 | 330.545 / 3364.3 | **1.96x** | **0.16x** |

**Giải thích:**
- **Peak VRAM:** `VarlenConv` luôn thấp nhất trong cả 5 phương pháp (chỉ bằng `0.16x` so với `Resize-Max` và `0.41x` so với `Loop E2E`) vì không có bản sao `NCHW`, không padding và không nội suy kích thước.
- **Latency:** Ở batch nhỏ `B = 8` ảnh rất lớn, `Loop (NCHW)` tách sẵn gần như không chịu launch overhead nên ngang bằng ở Forward và nhanh hơn ở Backward `D = 256`; tuy nhiên khi đặt vào bài toán thực tế `Loop (Packed E2E)`, `VarlenConv` nhanh hơn `1.96x – 4.76x`.

### 2. Batch-Size Scaling (`B = 8..128`, `D = 128, k = 3, stride = 1`)

<p align="center">
  <img src="Assets/bench_batch_scaling.png" alt="Latency và Speedup của VarlenConv khi tăng Batch Size từ 8 lên 128" width="90%">
</p>

| `B` | Varlen Fwd (`ms` ↓ / `TF` ↑) | Loop NCHW Fwd (`ms` ↓) | Loop E2E Fwd (`ms` ↓) | Varlen Fwd+Bwd (`ms` ↓ / `MB` ↓) | Loop NCHW Fwd+Bwd (`ms` ↓ / `MB` ↓) | Loop E2E Fwd+Bwd (`ms` ↓ / `MB` ↓) | Fwd+Bwd Speedup (`vs NCHW / vs E2E`) ↑ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `8` | **0.213** / **22.49** | 0.526 | 0.869 | **0.694** / 13.0 | 1.677 / **10.5** | 3.076 / 20.9 | **2.42x / 4.43x** |
| `16` | **0.354** / **27.07** | 1.141 | 1.496 | **1.779** / 21.1 | 3.132 / **18.0** | 6.061 / 40.1 | **1.76x / 3.41x** |
| `32` | **0.647** / **29.63** | 1.985 | 3.013 | **3.913** / 36.8 | 6.307 / **34.3** | 16.293 / 79.7 | **1.61x / 4.16x** |
| `64` | **1.535** / **24.98** | 3.640 | 9.210 | **7.570** / 68.6 | 13.426 / **65.6** | 49.916 / 159.0 | **1.77x / 6.59x** |
| `128` | **4.804** / **15.97** | 7.162 | 11.406 | **15.611** / 132.1 | 25.389 / **129.2** | 168.880 / 317.8 | **1.63x / 10.82x** |

**Giải thích:** Khi số lượng ảnh trong batch tăng (`B = 8 → 128`), `Loop` phải phát `B` lần gọi `F.conv2d` cùng chi phí `view/permute/cat` cho từng ảnh, khiến latency tăng vọt (đặc biệt ở Backward). `VarlenConv` gom toàn bộ `B` ảnh vào 1 lần chạy duy nhất nên đạt đỉnh **`29.63 TFLOPs`** ở `B = 32` và nhanh hơn tới **`10.82x`** so với `Loop (Packed E2E)` ở `B = 128`.

### 3. Kịch bản Vision thực tế và Extreme Aspect-Ratio

<p align="center">
  <img src="Assets/bench_scenarios.png" alt="Speedup và Peak VRAM của VarlenConv trên 6 kịch bản Vision thực tế" width="85%">
</p>

| Kịch bản | Varlen Fwd (`ms` ↓ / `TF` ↑) | Varlen Fwd+Bwd (`ms` ↓ / `MB` ↓) | Loop NCHW Fwd+Bwd (`ms` / `MB`) | Loop E2E Fwd+Bwd (`ms` / `MB`) | Resize-Max Fwd+Bwd (`ms` / `MB`) | Speedup (`vs NCHW / vs E2E`) ↑ | VRAM vs Resize-Max ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `extreme_aspect_b16` | **5.472** / 15.75 | **18.223** / **147.8** | 18.491 / 210.1 | 60.832 / 426.0 | 413.225 / 2881.1 | **1.01x / 3.34x** | **0.05x** |
| `stage0_stem_b16` | **1.042** / **22.27** | **6.632** / **90.6** | 9.800 / 94.2 | 26.269 / 219.6 | 25.958 / 477.0 | **1.48x / 3.96x** | **0.19x** |
| `stage1_k5_b16` | **6.025** / 14.27 | **17.839** / **106.5** | 20.394 / 108.0 | 41.825 / 256.8 | 53.974 / 560.6 | **1.14x / 2.34x** | **0.19x** |
| `stage1to2_down_b32` | **0.383** / **25.04** | **2.987** / 50.3 | 5.703 / **49.9** | 24.778 / 128.3 | 12.436 / 256.4 | **1.91x / 8.29x** | **0.20x** |
| `stage2_k7_b32` | **11.150** / 19.32 | **37.575** / 94.0 | 45.290 / **72.6** | 64.698 / 166.8 | 70.652 / 366.2 | **1.21x / 1.72x** | **0.26x** |
| `stage3_deep_b64` | **5.195** / 15.23 | **16.335** / 86.2 | 22.325 / **70.7** | 59.689 / 166.8 | 40.287 / 366.8 | **1.37x / 3.65x** | **0.24x** |

**Giải thích:**
- **`extreme_aspect_b16`** (trộn `16×256`, `256×16`, `384×384`): `Resize-Max` phải phóng to toàn bộ 16 ảnh lên `384×384`, làm VRAM vọt lên `2,881.1 MB` và latency `413.2 ms`. `VarlenConv` chỉ dùng **`147.8 MB`** (giảm **`19.5x`**) và chạy nhanh hơn **`22.7x`** so với `Resize-Max`, đồng thời nhanh hơn **`3.34x`** so với `Loop E2E`.
- Trên tất cả các tầng backbone thực tế (`Stem 48→64`, `k=5`, `Downscale s=2`, `k=7`, `Deep B=64`), `VarlenConv` đều vượt qua cả `Loop (NCHW)` lẫn `Loop (Packed E2E)` (`1.14x – 8.29x`), đặc biệt nổi bật ở `stage1to2_down_b32` (**`25.04 TFLOPs`**, nhanh hơn `8.29x` so với `Loop E2E`).
