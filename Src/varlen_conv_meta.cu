#include "varlen_conv_ops.cuh"
#include "varlen_conv_common.cuh"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <limits>

namespace varlen_conv_meta_detail {

template <int NUM_THREADS>
struct alignas(16) MetaSmemStorage {
    int32_t scan_buf[6][NUM_THREADS];
    int32_t carry[6];
    int32_t err_flag;
};

template <int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_conv_meta(
    const int32_t* __restrict__ cu_seqlens,      // (B+1,) int32
    const int32_t* __restrict__ grid_hw,         // (B, 2) int32
    int32_t* __restrict__ cu_out,                // (B+1,) int32
    int32_t* __restrict__ hw_out,                // (B, 2) int32
    int32_t* __restrict__ cu_tiles_fwd,          // (B+1,) int32
    int32_t* __restrict__ cu_tiles_dgrad_parity, // (4, B+1) int32 or nullptr
    int32_t* __restrict__ summary_gpu,           // (8,) int32
    int B,                                       // scalar
    int stride,                                  // scalar
    int tile_mode)                               // scalar
{
    constexpr int TILE_M = 64;
    constexpr int TILE_H = 8;
    constexpr int TILE_W = 8;

    static_assert(
        sizeof(MetaSmemStorage<NUM_THREADS>) <= varlen_convolution::detail::TARGET_SMEM_BYTES,
        "MetaSmemStorage exceeds 32 KB SMEM budget");

    __shared__ MetaSmemStorage<NUM_THREADS> smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int num_channels = (stride == 2) ? 6 : 2;

    // 1. Initialize prefix outputs and shared carry state
    if (tid == 0) {
        cu_out[0] = 0;
        cu_tiles_fwd[0] = 0;
        if (stride == 2) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                cu_tiles_dgrad_parity[p * (B + 1)] = 0;
            }
        }
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            smem.carry[k] = 0;
        }
        smem.err_flag = (cu_seqlens[0] != 0) ? 1 : 0;
    }
    __syncthreads();

    // 2. Process batch images in chunks of NUM_THREADS
    for (int base = 0; base < B; base += NUM_THREADS) {
        const int i = base + tid;
        int32_t vals[6] = {0, 0, 0, 0, 0, 0};

        if (i < B) {
            const int32_t H = grid_hw[2 * i];
            const int32_t W = grid_hw[2 * i + 1];
            const int64_t seq_diff =
                static_cast<int64_t>(cu_seqlens[i + 1]) - static_cast<int64_t>(cu_seqlens[i]);
            const int64_t hw_prod = static_cast<int64_t>(H) * static_cast<int64_t>(W);

            if (H < 0 || W < 0 || seq_diff != hw_prod) {
                atomicOr(&smem.err_flag, 1);
            }

            const int32_t Ho = (stride == 1) ? H : ((H + 1) / 2);
            const int32_t Wo = (stride == 1) ? W : ((W + 1) / 2);
            hw_out[2 * i] = Ho;
            hw_out[2 * i + 1] = Wo;

            vals[0] = Ho * Wo;
            if (tile_mode == varlen_convolution::detail::TILE_2D_8x8) {
                vals[1] = ((Ho + TILE_H - 1) / TILE_H) * ((Wo + TILE_W - 1) / TILE_W);
            } else {
                vals[1] = (vals[0] + TILE_M - 1) / TILE_M;
            }

            // Compute tile counts for each (py, px) parity class when stride == 2
            if (stride == 2) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int32_t py = p >> 1;
                    const int32_t px = p & 1;
                    const int32_t Hp = (H > py) ? ((H - py + 1) / 2) : 0;
                    const int32_t Wp = (W > px) ? ((W - px + 1) / 2) : 0;
                    if (tile_mode == varlen_convolution::detail::TILE_2D_8x8) {
                        vals[2 + p] = ((Hp + TILE_H - 1) / TILE_H) * ((Wp + TILE_W - 1) / TILE_W);
                    } else {
                        vals[2 + p] = (Hp * Wp + TILE_M - 1) / TILE_M;
                    }
                }
            }
        }

        for (int k = 0; k < num_channels; ++k) {
            smem.scan_buf[k][tid] = vals[k];
        }
        __syncthreads();

        // Hillis-Steele inclusive scan across NUM_THREADS with uniform barriers
        for (int offset = 1; offset < NUM_THREADS; offset <<= 1) {
            int32_t add_val[6] = {0, 0, 0, 0, 0, 0};
            if (tid >= offset) {
                for (int k = 0; k < num_channels; ++k) {
                    add_val[k] = smem.scan_buf[k][tid - offset];
                }
            }
            __syncthreads();
            if (tid >= offset) {
                for (int k = 0; k < num_channels; ++k) {
                    smem.scan_buf[k][tid] += add_val[k];
                }
            }
            __syncthreads();
        }

        if (i < B) {
            cu_out[i + 1] = smem.carry[0] + smem.scan_buf[0][tid];
            cu_tiles_fwd[i + 1] = smem.carry[1] + smem.scan_buf[1][tid];
            if (stride == 2) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    cu_tiles_dgrad_parity[p * (B + 1) + (i + 1)] =
                        smem.carry[2 + p] + smem.scan_buf[2 + p][tid];
                }
            }
        }
        __syncthreads();

        if (tid == NUM_THREADS - 1) {
            for (int k = 0; k < num_channels; ++k) {
                smem.carry[k] += smem.scan_buf[k][NUM_THREADS - 1];
            }
        }
        __syncthreads();
    }

    // 3. Emit host summary tuple [in_len, out_len, num_tiles_fwd, p00..p11, err_flag]
    if (tid == 0) {
        summary_gpu[0] = cu_seqlens[B];
        summary_gpu[1] = smem.carry[0];
        summary_gpu[2] = smem.carry[1];
        if (stride == 2) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                summary_gpu[3 + p] = smem.carry[2 + p];
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                summary_gpu[3 + p] = 0;
            }
        }
        summary_gpu[7] = smem.err_flag;
    }
}

} // namespace varlen_conv_meta_detail

namespace varlen_convolution {

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> varlen_conv_meta(
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    int64_t stride,
    int64_t tile_mode)
{
    // 1. Validate inputs and establish CUDA device guard
    detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    const c10::cuda::CUDAGuard device_guard(cu_seqlens.device());

    detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    TORCH_CHECK(
        grid_hw.device() == cu_seqlens.device(),
        "grid_hw must be on the same CUDA device as cu_seqlens");
    TORCH_CHECK(cu_seqlens.size(0) >= 1, "cu_seqlens must have at least 1 element");

    const int64_t B = cu_seqlens.size(0) - 1;
    TORCH_CHECK(
        B <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "Batch size B exceeds int32 range");
    TORCH_CHECK(
        grid_hw.size(0) == B && grid_hw.size(1) == 2,
        "grid_hw must have shape (B, 2), got (", grid_hw.size(0), ", ", grid_hw.size(1), ")");
    TORCH_CHECK(stride == 1 || stride == 2, "stride must be 1 or 2, got ", stride);
    TORCH_CHECK(
        tile_mode == detail::TILE_2D_8x8 || tile_mode == detail::TILE_LINEAR_64,
        "tile_mode must be 0 or 1, got ", tile_mode);

    // 2. Empty batch early return
    if (B == 0) {
        at::Tensor cu_out = at::zeros({1}, cu_seqlens.options());
        at::Tensor hw_out = at::empty({0, 2}, grid_hw.options());
        at::Tensor cu_tiles_fwd = at::zeros({1}, cu_seqlens.options());
        at::Tensor cu_tiles_dgrad_parity = (stride == 2)
            ? at::zeros({4, 1}, cu_seqlens.options())
            : at::empty({0, 0}, cu_seqlens.options());
        at::Tensor summary_cpu = at::zeros({8}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));
        return std::make_tuple(cu_out, hw_out, cu_tiles_fwd, cu_tiles_dgrad_parity, summary_cpu);
    }

    // 3. Allocate outputs and launch metadata scan kernel
    at::Tensor cu_out = at::empty({B + 1}, cu_seqlens.options());
    at::Tensor hw_out = at::empty({B, 2}, grid_hw.options());
    at::Tensor cu_tiles_fwd = at::empty({B + 1}, cu_seqlens.options());
    at::Tensor cu_tiles_dgrad_parity = (stride == 2)
        ? at::empty({4, B + 1}, cu_seqlens.options())
        : at::empty({0, 0}, cu_seqlens.options());
    at::Tensor summary_gpu = at::empty({8}, cu_seqlens.options());
    at::Tensor summary_cpu = at::empty({8}, at::TensorOptions().dtype(at::kInt).device(at::kCPU));

    constexpr int NUM_THREADS = 256;
    const dim3 grid(1, 1, 1);
    const dim3 block(NUM_THREADS, 1, 1);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(cu_seqlens.device().index()).stream();

    {
        varlen_conv_meta_detail::kernel_varlen_conv_meta<NUM_THREADS><<<grid, block, 0, stream>>>(
            cu_seqlens.data_ptr<int32_t>(),
            grid_hw.data_ptr<int32_t>(),
            cu_out.data_ptr<int32_t>(),
            hw_out.data_ptr<int32_t>(),
            cu_tiles_fwd.data_ptr<int32_t>(),
            (stride == 2) ? cu_tiles_dgrad_parity.data_ptr<int32_t>() : nullptr,
            summary_gpu.data_ptr<int32_t>(),
            static_cast<int>(B),
            static_cast<int>(stride),
            static_cast<int>(tile_mode));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    C10_CUDA_CHECK(cudaMemcpyAsync(
        summary_cpu.data_ptr<int32_t>(),
        summary_gpu.data_ptr<int32_t>(),
        8 * sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    summary_gpu.reset();

    const int32_t err_flag = summary_cpu.data_ptr<int32_t>()[7];
    TORCH_CHECK(
        err_flag == 0,
        "varlen_conv_meta: invalid cu_seqlens or grid_hw (requires cu_seqlens[0] == 0, H >= 0, W >= 0, and cu_seqlens[i+1] - cu_seqlens[i] == H_i * W_i)");

    return std::make_tuple(cu_out, hw_out, cu_tiles_fwd, cu_tiles_dgrad_parity, summary_cpu);
}

} // namespace varlen_convolution
