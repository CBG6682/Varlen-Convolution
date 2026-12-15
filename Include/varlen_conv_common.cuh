#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cute/tensor.hpp>
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm75.hpp>
#include <cute/arch/util.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cutlass/half.h>

#include <cstdint>
#include <type_traits>

namespace varlen_convolution {
namespace detail {

// --- Dispatch & Architecture Constants ---

constexpr int TILE_2D_8x8 = 0;
constexpr int TILE_LINEAR_64 = 1;

constexpr int K_ORDER_C_OUTER = 0;
constexpr int K_ORDER_TAP_OUTER = 1;

constexpr int STEM_BK_AUTO = 0;
constexpr int STEM_BK_64_PAD = 1;

constexpr int TARGET_SMEM_BYTES = 32768;
constexpr int OPTIN_SMEM_THRESHOLD = 49152;

// --- Host Validation & Alignment Helpers ---

inline bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
}

inline int64_t ceil_div(int64_t a, int64_t b) {
    if (a <= 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

inline void check_cuda_fp16_aligned(const at::Tensor& t, const char* name, int expected_ndim) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must be float16");
    TORCH_CHECK(t.dim() == expected_ndim, name, " must have ", expected_ndim, " dimensions, got ", t.dim());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    if (t.numel() > 0) {
        TORCH_CHECK(is_aligned_16b(t.data_ptr()), name, " data pointer must be 16-byte aligned");
    }
}

inline void check_cuda_int32(const at::Tensor& t, const char* name, int expected_ndim) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
    TORCH_CHECK(t.dim() == expected_ndim, name, " must have ", expected_ndim, " dimensions, got ", t.dim());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// --- Device Helpers (SM75+ Warp-Independent & CuTe Primitives) ---

// Finds img_id in [0, B-1] such that cu[img_id] <= idx < cu[img_id + 1] without warp collectives.
__device__ __forceinline__ int binary_search_cu(const int32_t* __restrict__ cu, int B, int idx) {
    int lo = 0;
    int hi = B - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Selects bank-conflict-free CuTe Swizzle<B, M, S> based on SMEM row width and element size.
template <int ROW_BYTES, int ELEM_BYTES>
struct SwizzleSelector {
    static_assert(ELEM_BYTES == 2 || ELEM_BYTES == 4, "SwizzleSelector supports 16-bit (2B) or 32-bit (4B) elements");
    static_assert(ROW_BYTES >= 32, "SwizzleSelector requires ROW_BYTES >= 32");

    static constexpr int kM = (ELEM_BYTES == 2) ? 3 : 2;
    static constexpr int kB = (ROW_BYTES >= 128) ? 3 : ((ROW_BYTES >= 64) ? 2 : 1);
    static constexpr int kS = 3;

    using type = cute::Swizzle<kB, kM, kS>;
};

// Standard SM75 Tensor Core MMA atom (M=16, N=8, K=8; FP16 inputs, FP32 accumulator).
using Sm75MmaAtom = cute::MMA_Atom<cute::SM75_16x8x8_F32F16F16F32_TN>;

// Standard 128-bit vector type for CuTe UniversalCopy on SM75+.
using CopyVec128 = cute::uint128_t;

// Forces a single 128-bit shared store (STS.128) to avoid 4x 32-bit STS bank conflicts.
__device__ __forceinline__ void st_shared_u4(void* smem_ptr, const uint4& val) {
#if defined(__CUDA_ARCH__)
    const uint32_t smem_addr = cute::cast_smem_ptr_to_uint(smem_ptr);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = val;
#endif
}

// Builds a 2D half_t SMEM swizzle atom capped at 128 B (64 elements, 32 banks) to prevent multi-way conflicts.
template <int DIM, bool MN_MAJOR>
__host__ __device__ constexpr auto make_smem_atom_half_2d() {
    constexpr int ATOM_DIM = (DIM >= 64) ? 64 : DIM;
    static_assert(DIM > 0 && DIM % ATOM_DIM == 0 && ATOM_DIM >= 16,
                  "SMEM half atom dimension must be >= 16 and divisible by capped atom width (<= 64)");
    using SwizzleOp = typename SwizzleSelector<ATOM_DIM * 2, 2>::type;
    using BaseLayout = std::conditional_t<
        MN_MAJOR,
        cute::Layout<cute::Shape<cute::Int<ATOM_DIM>, cute::_8>,
                     cute::Stride<cute::_1, cute::Int<ATOM_DIM>>>,
        cute::Layout<cute::Shape<cute::_8, cute::Int<ATOM_DIM>>,
                     cute::Stride<cute::Int<ATOM_DIM>, cute::_1>>>;
    return cute::composition(SwizzleOp{}, BaseLayout{});
}

template <int BK>
__host__ __device__ constexpr auto make_smem_atom_half_kmajor() {
    static_assert(BK == 16 || BK == 32 || BK == 64, "make_smem_atom_half_kmajor supports BK in {16, 32, 64}");
    return make_smem_atom_half_2d<BK, false>();
}

template <int DIM>
__host__ __device__ constexpr auto make_smem_atom_half_mnmajor() {
    return make_smem_atom_half_2d<DIM, true>();
}

template <int DIM>
__host__ __device__ constexpr auto make_smem_atom_half_rowmajor() {
    return make_smem_atom_half_2d<DIM, false>();
}

} // namespace detail
} // namespace varlen_convolution
