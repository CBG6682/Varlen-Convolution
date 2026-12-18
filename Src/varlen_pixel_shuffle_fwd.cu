#include "varlen_pixel_shuffle_ops.cuh"
#include "varlen_pixel_shuffle_kernel.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cutlass/half.h>

#include <cstdint>
#include <limits>

namespace varlen_pixel_shuffle_fwd_detail {

template <int R_STATIC, bool HAS_TARGET_HW, int MODE>
void launch_fwd_kernel(
    const cutlass::half_t* src_ptr,
    cutlass::half_t* dst_ptr,
    const int32_t* cu_in,
    const int32_t* hw_in,
    const int32_t* cu_out,
    const int32_t* hw_out,
    int B,
    int r_dyn,
    int C,
    int c_vecs,
    int total_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_strip_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r2,
    cudaStream_t stream) {
    constexpr int NUM_THREADS = varlen_pixel_shuffle_detail::PS_NUM_THREADS;
    constexpr int UNROLL_VECS = varlen_pixel_shuffle_detail::PS_UNROLL_VECS;
    constexpr int vecs_per_cta = NUM_THREADS * UNROLL_VECS;

    const unsigned int grid_x = static_cast<unsigned int>(
        varlen_pixel_shuffle_detail::ceil_div(total_vecs, vecs_per_cta));
    const unsigned int grid_y = (MODE == varlen_pixel_shuffle_detail::PS_MODE_INPUT_ROW)
                                    ? static_cast<unsigned int>(r_dyn)
                                    : 1u;
    const dim3 grid(grid_x, grid_y, 1u);
    const dim3 block(NUM_THREADS, 1u, 1u);

    {
        varlen_pixel_shuffle_detail::kernel_varlen_pixel_shuffle<
            R_STATIC,
            false,
            HAS_TARGET_HW,
            MODE,
            NUM_THREADS,
            UNROLL_VECS><<<grid, block, 0, stream>>>(
            src_ptr,
            dst_ptr,
            cu_in,
            hw_in,
            cu_out,
            hw_out,
            B,
            r_dyn,
            C,
            c_vecs,
            total_vecs,
            div_strip_vecs,
            div_r,
            div_r2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <int R_STATIC, bool HAS_TARGET_HW>
void dispatch_fwd_mode(
    int mode,
    const cutlass::half_t* src_ptr,
    cutlass::half_t* dst_ptr,
    const int32_t* cu_in,
    const int32_t* hw_in,
    const int32_t* cu_out,
    const int32_t* hw_out,
    int B,
    int r_dyn,
    int C,
    int c_vecs,
    int total_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_strip_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r2,
    cudaStream_t stream) {
    if (mode == varlen_pixel_shuffle_detail::PS_MODE_INPUT_ROW) {
        launch_fwd_kernel<R_STATIC, HAS_TARGET_HW, varlen_pixel_shuffle_detail::PS_MODE_INPUT_ROW>(
            src_ptr, dst_ptr, cu_in, hw_in, cu_out, hw_out,
            B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
    } else {
        launch_fwd_kernel<R_STATIC, HAS_TARGET_HW, varlen_pixel_shuffle_detail::PS_MODE_OUTPUT_GATHER>(
            src_ptr, dst_ptr, cu_in, hw_in, cu_out, hw_out,
            B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
    }
}

template <int R_STATIC>
void dispatch_fwd_target(
    bool has_target_hw,
    int mode,
    const cutlass::half_t* src_ptr,
    cutlass::half_t* dst_ptr,
    const int32_t* cu_in,
    const int32_t* hw_in,
    const int32_t* cu_out,
    const int32_t* hw_out,
    int B,
    int r_dyn,
    int C,
    int c_vecs,
    int total_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_strip_vecs,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r,
    const varlen_pixel_shuffle_detail::FastDivmod32& div_r2,
    cudaStream_t stream) {
    if (has_target_hw) {
        dispatch_fwd_mode<R_STATIC, true>(
            mode, src_ptr, dst_ptr, cu_in, hw_in, cu_out, hw_out,
            B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
    } else {
        dispatch_fwd_mode<R_STATIC, false>(
            mode, src_ptr, dst_ptr, cu_in, hw_in, cu_out, hw_out,
            B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
    }
}

} // namespace varlen_pixel_shuffle_fwd_detail

namespace varlen_convolution {

at::Tensor varlen_pixel_shuffle_fwd(
    const at::Tensor& x,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    int64_t out_len,
    int64_t upscale_factor,
    bool has_target_hw,
    int64_t mode) {
    // 1. Guard & input validation
    const c10::cuda::CUDAGuard device_guard(x.device());

    varlen_pixel_shuffle_detail::check_cuda_fp16_aligned(x, "x", 2);
    varlen_pixel_shuffle_detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    varlen_pixel_shuffle_detail::check_cuda_int32(cu_out, "cu_out", 1);
    varlen_pixel_shuffle_detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    varlen_pixel_shuffle_detail::check_cuda_int32(hw_out, "hw_out", 2);

    TORCH_CHECK(cu_seqlens.device() == x.device() && cu_out.device() == x.device() &&
                    grid_hw.device() == x.device() && hw_out.device() == x.device(),
                "all metadata tensors must be on the same CUDA device as x");
    TORCH_CHECK(cu_seqlens.size(0) >= 1, "cu_seqlens must have at least 1 element");

    const int64_t B64 = cu_seqlens.size(0) - 1;
    TORCH_CHECK(B64 <= std::numeric_limits<int>::max(), "batch size B exceeds int32");
    TORCH_CHECK(cu_out.size(0) == B64 + 1, "cu_out must have shape (B + 1,)");
    TORCH_CHECK(grid_hw.size(0) == B64 && grid_hw.size(1) == 2,
                "grid_hw must have shape (B, 2)");
    TORCH_CHECK(hw_out.size(0) == B64 && hw_out.size(1) == 2,
                "hw_out must have shape (B, 2)");

    TORCH_CHECK(upscale_factor >= 2 && upscale_factor <= 46340,
                "upscale_factor must be >= 2 and r^2 must fit in int32");
    const int64_t r2 = upscale_factor * upscale_factor;
    TORCH_CHECK(x.size(1) > 0 && x.size(1) % r2 == 0,
                "x.size(1) must be positive and divisible by upscale_factor^2");
    const int64_t C64 = x.size(1) / r2;
    TORCH_CHECK(C64 > 0 && C64 % 16 == 0 && C64 <= std::numeric_limits<int>::max(),
                "output channels C must be positive, divisible by 16, and fit in int32");
    TORCH_CHECK(mode == varlen_pixel_shuffle_detail::PS_MODE_INPUT_ROW ||
                    mode == varlen_pixel_shuffle_detail::PS_MODE_OUTPUT_GATHER,
                "mode must be 0 (INPUT_ROW) or 1 (OUTPUT_GATHER)");
    TORCH_CHECK(out_len >= 0 && out_len <= std::numeric_limits<int>::max(),
                "out_len must be non-negative and fit in int32");

    if (out_len == 0 || x.size(0) == 0 || B64 == 0) {
        return at::empty({out_len, C64}, x.options());
    }

    // 2. Output allocation & launch configuration
    at::Tensor y = at::empty({out_len, C64}, x.options());

    const int64_t c_vecs64 = C64 / varlen_pixel_shuffle_detail::PS_VEC_ELEMS;
    const int64_t strip_vecs64 = upscale_factor * c_vecs64;
    TORCH_CHECK(strip_vecs64 <= std::numeric_limits<int>::max(),
                "strip_vecs exceeds int32");

    const int64_t total_vecs64 = (mode == varlen_pixel_shuffle_detail::PS_MODE_INPUT_ROW)
                                     ? (x.size(0) * strip_vecs64)
                                     : (out_len * c_vecs64);
    TORCH_CHECK(total_vecs64 <= std::numeric_limits<int>::max(),
                "total_vecs exceeds int32");

    const varlen_pixel_shuffle_detail::FastDivmod32 div_strip_vecs(
        static_cast<uint32_t>(strip_vecs64));
    const varlen_pixel_shuffle_detail::FastDivmod32 div_r(
        static_cast<uint32_t>(upscale_factor));
    const varlen_pixel_shuffle_detail::FastDivmod32 div_r2(
        static_cast<uint32_t>(r2));

    const auto* src_ptr = reinterpret_cast<const cutlass::half_t*>(x.data_ptr<at::Half>());
    auto* dst_ptr = reinterpret_cast<cutlass::half_t*>(y.data_ptr<at::Half>());
    const int32_t* cu_in_ptr = cu_seqlens.data_ptr<int32_t>();
    const int32_t* hw_in_ptr = grid_hw.data_ptr<int32_t>();
    const int32_t* cu_out_ptr = cu_out.data_ptr<int32_t>();
    const int32_t* hw_out_ptr = hw_out.data_ptr<int32_t>();

    const int B = static_cast<int>(B64);
    const int r_dyn = static_cast<int>(upscale_factor);
    const int C = static_cast<int>(C64);
    const int c_vecs = static_cast<int>(c_vecs64);
    const int total_vecs = static_cast<int>(total_vecs64);
    const int mode_int = static_cast<int>(mode);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // 3. Dispatch & launch
    switch (upscale_factor) {
        case 2:
            varlen_pixel_shuffle_fwd_detail::dispatch_fwd_target<2>(
                has_target_hw, mode_int, src_ptr, dst_ptr,
                cu_in_ptr, hw_in_ptr, cu_out_ptr, hw_out_ptr,
                B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
            break;
        case 4:
            varlen_pixel_shuffle_fwd_detail::dispatch_fwd_target<4>(
                has_target_hw, mode_int, src_ptr, dst_ptr,
                cu_in_ptr, hw_in_ptr, cu_out_ptr, hw_out_ptr,
                B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
            break;
        default:
            varlen_pixel_shuffle_fwd_detail::dispatch_fwd_target<0>(
                has_target_hw, mode_int, src_ptr, dst_ptr,
                cu_in_ptr, hw_in_ptr, cu_out_ptr, hw_out_ptr,
                B, r_dyn, C, c_vecs, total_vecs, div_strip_vecs, div_r, div_r2, stream);
            break;
    }

    return y;
}

} // namespace varlen_convolution
