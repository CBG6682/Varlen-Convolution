#include "varlen_pixel_shuffle_ops.cuh"
#include "varlen_pixel_shuffle_kernel.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace varlen_pixel_shuffle_meta_detail {

template <int NUM_THREADS, bool HAS_TARGET_HW>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_pixel_shuffle_meta(
    const int32_t* __restrict__ cu_seqlens, // (B+1,) int32
    const int32_t* __restrict__ grid_hw,    // (B, 2) int32
    const int32_t* __restrict__ target_hw,  // (B, 2) int32 or nullptr
    int32_t* __restrict__ cu_out,           // (B+1,) int32
    int32_t* __restrict__ hw_out,           // (B, 2) int32
    int32_t* __restrict__ summary_gpu,      // (4,) int32
    int B,                                  // scalar
    int r) {                                // scalar

    // 1. Setup
    alignas(16) __shared__ int32_t s_scan[NUM_THREADS];
    __shared__ int32_t s_carry;
    __shared__ int32_t s_err;
    static_assert(sizeof(s_scan) <= 32768, "s_scan exceeds SM75 target SMEM budget");

    const int tid = static_cast<int>(threadIdx.x);

    if (tid == 0) {
        cu_out[0] = 0;
        s_carry = 0;
        s_err = (cu_seqlens[0] != 0) ? 1 : 0;
    }
    __syncthreads();

    // 2. Chunked validation and Hillis-Steele inclusive scan
    for (int base = 0; base < B; base += NUM_THREADS) {
        const int i = base + tid;
        int32_t out_tokens = 0;

        if (i < B) {
            const int32_t H = grid_hw[2 * i];
            const int32_t W = grid_hw[2 * i + 1];
            const int32_t seq_len = cu_seqlens[i + 1] - cu_seqlens[i];
            if (H < 0 || W < 0 || seq_len != H * W) {
                atomicOr(&s_err, 2);
            }

            int32_t Ho = 0;
            int32_t Wo = 0;
            if constexpr (HAS_TARGET_HW) {
                Ho = target_hw[2 * i];
                Wo = target_hw[2 * i + 1];
                if (Ho <= 0 || Wo <= 0 || Ho > r * H || Wo > r * W) {
                    atomicOr(&s_err, 4);
                }
            } else {
                Ho = r * H;
                Wo = r * W;
            }

            hw_out[2 * i] = Ho;
            hw_out[2 * i + 1] = Wo;
            out_tokens = Ho * Wo;
        }

        s_scan[tid] = out_tokens;
        __syncthreads();

        // Hillis-Steele inclusive scan across NUM_THREADS elements
        #pragma unroll
        for (int offset = 1; offset < NUM_THREADS; offset <<= 1) {
            const int32_t val = (tid >= offset) ? s_scan[tid - offset] : 0;
            __syncthreads();
            s_scan[tid] += val;
            __syncthreads();
        }

        if (i < B) {
            cu_out[i + 1] = s_carry + s_scan[tid];
        }
        __syncthreads();

        if (tid == 0) {
            s_carry += s_scan[NUM_THREADS - 1];
        }
        __syncthreads();
    }

    // 3. Summary output
    if (tid == 0) {
        summary_gpu[0] = cu_seqlens[B];
        summary_gpu[1] = cu_out[B];
        summary_gpu[2] = s_err;
        summary_gpu[3] = 0;
    }
}

} // namespace varlen_pixel_shuffle_meta_detail

namespace varlen_convolution {

std::tuple<at::Tensor, at::Tensor, at::Tensor> varlen_pixel_shuffle_meta(
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const c10::optional<at::Tensor>& target_hw,
    int64_t upscale_factor) {
    // 1. Guard & input validation
    const c10::cuda::CUDAGuard device_guard(cu_seqlens.device());

    TORCH_CHECK(upscale_factor >= 2 && upscale_factor <= std::numeric_limits<int>::max(),
                "upscale_factor must be >= 2 and fit in int32");
    varlen_pixel_shuffle_detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    varlen_pixel_shuffle_detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    TORCH_CHECK(cu_seqlens.size(0) >= 1, "cu_seqlens must have at least 1 element");

    const int64_t B64 = cu_seqlens.size(0) - 1;
    TORCH_CHECK(B64 <= std::numeric_limits<int>::max(), "batch size B exceeds int32");
    TORCH_CHECK(grid_hw.device() == cu_seqlens.device(),
                "grid_hw must be on the same device as cu_seqlens");
    TORCH_CHECK(grid_hw.size(0) == B64 && grid_hw.size(1) == 2,
                "grid_hw must have shape (B, 2)");

    const bool has_target_hw = target_hw.has_value();
    if (has_target_hw) {
        varlen_pixel_shuffle_detail::check_cuda_int32(*target_hw, "target_hw", 2);
        TORCH_CHECK(target_hw->device() == cu_seqlens.device(),
                    "target_hw must be on the same device as cu_seqlens");
        TORCH_CHECK(target_hw->size(0) == B64 && target_hw->size(1) == 2,
                    "target_hw must have shape (B, 2)");
    }

    if (B64 == 0) {
        TORCH_CHECK(cu_seqlens.item<int32_t>() == 0, "cu_seqlens[0] must be 0");
        auto cu_out = at::zeros({1}, cu_seqlens.options());
        auto hw_out = at::empty({0, 2}, grid_hw.options());
        auto summary_cpu = at::zeros({4}, cu_seqlens.options().device(at::kCPU));
        return {cu_out, hw_out, summary_cpu};
    }

    // 2. Allocate outputs and launch metadata scan kernel
    auto cu_out = at::empty({B64 + 1}, cu_seqlens.options());
    auto hw_out = at::empty({B64, 2}, grid_hw.options());
    auto summary_gpu = at::empty({4}, cu_seqlens.options());
    auto summary_cpu = at::empty({4}, cu_seqlens.options().device(at::kCPU));

    {
        constexpr int NUM_THREADS = 256;
        const dim3 grid(1, 1, 1);
        const dim3 block(NUM_THREADS, 1, 1);
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(cu_seqlens.device().index()).stream();

        const int B = static_cast<int>(B64);
        const int r = static_cast<int>(upscale_factor);

        if (has_target_hw) {
            varlen_pixel_shuffle_meta_detail::kernel_varlen_pixel_shuffle_meta<NUM_THREADS, true>
                <<<grid, block, 0, stream>>>(
                    cu_seqlens.data_ptr<int32_t>(),
                    grid_hw.data_ptr<int32_t>(),
                    target_hw->data_ptr<int32_t>(),
                    cu_out.data_ptr<int32_t>(),
                    hw_out.data_ptr<int32_t>(),
                    summary_gpu.data_ptr<int32_t>(),
                    B,
                    r);
        } else {
            varlen_pixel_shuffle_meta_detail::kernel_varlen_pixel_shuffle_meta<NUM_THREADS, false>
                <<<grid, block, 0, stream>>>(
                    cu_seqlens.data_ptr<int32_t>(),
                    grid_hw.data_ptr<int32_t>(),
                    nullptr,
                    cu_out.data_ptr<int32_t>(),
                    hw_out.data_ptr<int32_t>(),
                    summary_gpu.data_ptr<int32_t>(),
                    B,
                    r);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        C10_CUDA_CHECK(cudaMemcpyAsync(
            summary_cpu.data_ptr<int32_t>(),
            summary_gpu.data_ptr<int32_t>(),
            4 * sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // 3. Validate metadata integrity from single D2H summary
    const int32_t err_flags = summary_cpu.data_ptr<int32_t>()[2];
    TORCH_CHECK(err_flags == 0,
                "Invalid pixel shuffle metadata (err_flags=", err_flags,
                "): expected cu_seqlens[0] == 0, H/W >= 0, cu_seqlens[i+1] - cu_seqlens[i] == H * W, "
                "and 0 < target_hw <= r * grid_hw");

    return {cu_out, hw_out, summary_cpu};
}

} // namespace varlen_convolution
