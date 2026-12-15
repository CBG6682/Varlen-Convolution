#include "varlen_conv_ops.cuh"
#include "varlen_conv_common.cuh"
#include "varlen_conv_implicit_gemm.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cutlass/half.h>

#include <cstdint>

namespace varlen_convolution_fwd_detail {

template <
    int K_SIZE,
    int STRIDE,
    int BM,
    int BN,
    int BK,
    int TILE_MODE,
    bool TAP_OUTER,
    bool PAD_K_TAIL>
void launch_fwd_kernel(
    const cutlass::half_t* a_ptr,
    const cutlass::half_t* b_ptr,
    cutlass::half_t* c_ptr,
    const int32_t* cu_a,
    const int32_t* hw_a,
    const int32_t* cu_c,
    const int32_t* hw_c,
    const int32_t* cu_tiles,
    int B,
    int D_in,
    int D_out,
    int64_t num_tiles_fwd,
    cudaStream_t stream) {

    constexpr int NUM_THREADS = 128;
    constexpr int NUM_STAGES = 2;

    const dim3 grid(
        static_cast<unsigned int>(num_tiles_fwd),
        static_cast<unsigned int>(varlen_convolution::detail::ceil_div(D_out, BN)),
        1);
    const dim3 block(NUM_THREADS, 1, 1);

    varlen_convolution_detail::kernel_varlen_conv_implicit_gemm<
        K_SIZE,
        STRIDE,
        BM,
        BN,
        BK,
        NUM_THREADS,
        NUM_STAGES,
        TILE_MODE,
        /*IS_B_KMAJOR=*/false,
        /*FLIP_TAP=*/false,
        TAP_OUTER,
        PAD_K_TAIL><<<grid, block, 0, stream>>>(
            a_ptr,
            b_ptr,
            c_ptr,
            cu_a,
            hw_a,
            cu_c,
            hw_c,
            cu_tiles,
            B,
            D_in,
            D_out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_SIZE, int STRIDE, int BM, int BN, int BK, bool PAD_K_TAIL>
void dispatch_tile_and_korder(
    const cutlass::half_t* a_ptr,
    const cutlass::half_t* b_ptr,
    cutlass::half_t* c_ptr,
    const int32_t* cu_a,
    const int32_t* hw_a,
    const int32_t* cu_c,
    const int32_t* hw_c,
    const int32_t* cu_tiles,
    int B,
    int D_in,
    int D_out,
    int64_t num_tiles_fwd,
    int64_t tile_mode,
    int64_t k_order,
    cudaStream_t stream) {

    if (tile_mode == varlen_convolution::detail::TILE_2D_8x8) {
        if (k_order == varlen_convolution::detail::K_ORDER_C_OUTER) {
            launch_fwd_kernel<K_SIZE, STRIDE, BM, BN, BK,
                              varlen_convolution::detail::TILE_2D_8x8, false, PAD_K_TAIL>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, stream);
        } else {
            launch_fwd_kernel<K_SIZE, STRIDE, BM, BN, BK,
                              varlen_convolution::detail::TILE_2D_8x8, true, PAD_K_TAIL>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, stream);
        }
    } else {
        if (k_order == varlen_convolution::detail::K_ORDER_C_OUTER) {
            launch_fwd_kernel<K_SIZE, STRIDE, BM, BN, BK,
                              varlen_convolution::detail::TILE_LINEAR_64, false, PAD_K_TAIL>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, stream);
        } else {
            launch_fwd_kernel<K_SIZE, STRIDE, BM, BN, BK,
                              varlen_convolution::detail::TILE_LINEAR_64, true, PAD_K_TAIL>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, stream);
        }
    }
}

template <int K_SIZE, int STRIDE>
void dispatch_block_shape(
    const cutlass::half_t* a_ptr,
    const cutlass::half_t* b_ptr,
    cutlass::half_t* c_ptr,
    const int32_t* cu_a,
    const int32_t* hw_a,
    const int32_t* cu_c,
    const int32_t* hw_c,
    const int32_t* cu_tiles,
    int B,
    int D_in,
    int D_out,
    int64_t num_tiles_fwd,
    int64_t tile_mode,
    int64_t k_order,
    int64_t stem_bk_mode,
    cudaStream_t stream) {

    if constexpr (STRIDE == 1) {
        if (D_in == 48 && stem_bk_mode == varlen_convolution::detail::STEM_BK_64_PAD) {
            dispatch_tile_and_korder<K_SIZE, STRIDE, 64, 64, 64, true>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, tile_mode, k_order, stream);
            return;
        }
    }
    if ((D_in % 32) == 0) {
        if ((D_out % 128) == 0) {
            dispatch_tile_and_korder<K_SIZE, STRIDE, 64, 128, 32, false>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, tile_mode, k_order, stream);
        } else {
            dispatch_tile_and_korder<K_SIZE, STRIDE, 64, 64, 32, false>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B, D_in, D_out, num_tiles_fwd, tile_mode, k_order, stream);
        }
    } else {
        dispatch_tile_and_korder<K_SIZE, STRIDE, 64, 64, 16, false>(
            a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
            B, D_in, D_out, num_tiles_fwd, tile_mode, k_order, stream);
    }
}

} // namespace varlen_convolution_fwd_detail

namespace varlen_convolution {

at::Tensor varlen_conv_fwd(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    const at::Tensor& cu_tiles_fwd,
    int64_t out_len,
    int64_t num_tiles_fwd,
    int64_t k_size,
    int64_t stride,
    int64_t tile_mode,
    int64_t k_order,
    int64_t stem_bk_mode) {

    // 1. Guard & Input Validation
    const c10::cuda::CUDAGuard device_guard(x.device());

    detail::check_cuda_fp16_aligned(x, "x", 2);
    detail::check_cuda_fp16_aligned(weight, "weight", 2);
    detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    detail::check_cuda_int32(cu_out, "cu_out", 1);
    detail::check_cuda_int32(hw_out, "hw_out", 2);
    detail::check_cuda_int32(cu_tiles_fwd, "cu_tiles_fwd", 1);

    TORCH_CHECK(weight.device() == x.device() &&
                cu_seqlens.device() == x.device() &&
                grid_hw.device() == x.device() &&
                cu_out.device() == x.device() &&
                hw_out.device() == x.device() &&
                cu_tiles_fwd.device() == x.device(),
                "All input tensors must reside on the same CUDA device");

    TORCH_CHECK(cu_seqlens.size(0) >= 1, "cu_seqlens must have length B + 1 >= 1");
    const int64_t B = cu_seqlens.size(0) - 1;
    TORCH_CHECK(grid_hw.size(0) == B && grid_hw.size(1) == 2, "grid_hw must have shape (B, 2)");
    TORCH_CHECK(cu_out.size(0) == B + 1, "cu_out must have shape (B + 1,)");
    TORCH_CHECK(hw_out.size(0) == B && hw_out.size(1) == 2, "hw_out must have shape (B, 2)");
    TORCH_CHECK(cu_tiles_fwd.size(0) == B + 1, "cu_tiles_fwd must have shape (B + 1,)");

    TORCH_CHECK(stride == 1 || stride == 2, "stride must be 1 or 2, got ", stride);
    if (stride == 1) {
        TORCH_CHECK(k_size == 3 || k_size == 5 || k_size == 7,
                    "for stride=1, k_size must be 3, 5, or 7, got ", k_size);
    } else {
        TORCH_CHECK(k_size == 3, "for stride=2, k_size must be 3, got ", k_size);
    }

    TORCH_CHECK(tile_mode == detail::TILE_2D_8x8 || tile_mode == detail::TILE_LINEAR_64,
                "invalid tile_mode: ", tile_mode);
    TORCH_CHECK(k_order == detail::K_ORDER_C_OUTER || k_order == detail::K_ORDER_TAP_OUTER,
                "invalid k_order: ", k_order);
    TORCH_CHECK(stem_bk_mode == detail::STEM_BK_AUTO || stem_bk_mode == detail::STEM_BK_64_PAD,
                "invalid stem_bk_mode: ", stem_bk_mode);

    const int64_t D_in = x.size(1);
    const int64_t D_out = weight.size(1);
    TORCH_CHECK(D_in > 0 && (D_in % 16) == 0, "D_in must be > 0 and divisible by 16, got ", D_in);
    TORCH_CHECK(D_out > 0 && (D_out % 16) == 0, "D_out must be > 0 and divisible by 16, got ", D_out);
    TORCH_CHECK(weight.size(0) == k_size * k_size * D_in,
                "weight.size(0) must equal k_size * k_size * D_in, got ", weight.size(0));
    TORCH_CHECK(out_len >= 0 && num_tiles_fwd >= 0,
                "out_len and num_tiles_fwd must be non-negative");

    // 2. Empty Tensor / Zero-Grid Early Return
    if (out_len == 0 || num_tiles_fwd == 0 || B == 0) {
        return at::empty({out_len, D_out}, x.options());
    }
    TORCH_CHECK(x.size(0) > 0, "x must be non-empty when out_len > 0");

    // 3. Allocate Output & Launch Kernel
    at::Tensor y = at::empty({out_len, D_out}, x.options());

    {
        const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
        const auto* a_ptr = reinterpret_cast<const cutlass::half_t*>(x.data_ptr<at::Half>());
        const auto* b_ptr = reinterpret_cast<const cutlass::half_t*>(weight.data_ptr<at::Half>());
        auto* c_ptr = reinterpret_cast<cutlass::half_t*>(y.data_ptr<at::Half>());
        const int32_t* cu_a = cu_seqlens.data_ptr<int32_t>();
        const int32_t* hw_a = grid_hw.data_ptr<int32_t>();
        const int32_t* cu_c = cu_out.data_ptr<int32_t>();
        const int32_t* hw_c = hw_out.data_ptr<int32_t>();
        const int32_t* cu_tiles = cu_tiles_fwd.data_ptr<int32_t>();

        const int B_i = static_cast<int>(B);
        const int D_in_i = static_cast<int>(D_in);
        const int D_out_i = static_cast<int>(D_out);

        if (stride == 1) {
            if (k_size == 3) {
                varlen_convolution_fwd_detail::dispatch_block_shape<3, 1>(
                    a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                    B_i, D_in_i, D_out_i, num_tiles_fwd, tile_mode, k_order, stem_bk_mode, stream);
            } else if (k_size == 5) {
                varlen_convolution_fwd_detail::dispatch_block_shape<5, 1>(
                    a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                    B_i, D_in_i, D_out_i, num_tiles_fwd, tile_mode, k_order, stem_bk_mode, stream);
            } else {
                varlen_convolution_fwd_detail::dispatch_block_shape<7, 1>(
                    a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                    B_i, D_in_i, D_out_i, num_tiles_fwd, tile_mode, k_order, stem_bk_mode, stream);
            }
        } else {
            varlen_convolution_fwd_detail::dispatch_block_shape<3, 2>(
                a_ptr, b_ptr, c_ptr, cu_a, hw_a, cu_c, hw_c, cu_tiles,
                B_i, D_in_i, D_out_i, num_tiles_fwd, tile_mode, k_order, stem_bk_mode, stream);
        }
    }

    return y;
}

} // namespace varlen_convolution
