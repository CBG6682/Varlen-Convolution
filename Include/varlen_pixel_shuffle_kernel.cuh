#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cute/tensor.hpp>
#include <cutlass/half.h>

#include <cstdint>

namespace varlen_pixel_shuffle_detail {

// 1. Constants & Host Helpers
constexpr int PS_MODE_INPUT_ROW = 0;
constexpr int PS_MODE_OUTPUT_GATHER = 1;
constexpr int PS_NUM_THREADS = 128;
constexpr int PS_VEC_ELEMS = 8;
constexpr int PS_UNROLL_VECS = 2;

inline bool is_aligned_16b(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
}

inline int64_t ceil_div(int64_t a, int64_t b) {
    return a <= 0 ? 0 : (a + b - 1) / b;
}

inline void check_cuda_fp16_aligned(const at::Tensor& t, const char* name, int expected_ndim) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kHalf, name, " must have dtype float16");
    TORCH_CHECK(t.dim() == expected_ndim, name, " must have ", expected_ndim, " dimensions");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.numel() == 0 || is_aligned_16b(t.data_ptr()), name, " data pointer must be 16-byte aligned");
}

inline void check_cuda_int32(const at::Tensor& t, const char* name, int expected_ndim) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
    TORCH_CHECK(t.dim() == expected_ndim, name, " must have ", expected_ndim, " dimensions");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

// 2. Unsigned 32-bit FastDivmod (Granlund-Montgomery)
struct FastDivmod32 {
    uint32_t d;
    uint32_t m;
    uint32_t shift;
    bool is_pow2;

    __host__ __device__ FastDivmod32() : d(1), m(0), shift(0), is_pow2(true) {}

    explicit FastDivmod32(uint32_t divisor) : d(divisor), m(0), shift(0), is_pow2(false) {
        if (divisor <= 1) {
            d = 1;
            m = 0;
            shift = 0;
            is_pow2 = true;
            return;
        }
        if ((divisor & (divisor - 1)) == 0) {
            is_pow2 = true;
            uint32_t s = 0;
            uint32_t v = divisor;
            while ((v & 1u) == 0u) {
                v >>= 1;
                ++s;
            }
            shift = s;
            m = 0;
            return;
        }
        // Compute l = ceil(log2(d)) and Granlund-Montgomery multiplier for non-power-of-two d.
        uint32_t l = 1;
        while ((uint64_t(1) << l) < static_cast<uint64_t>(divisor)) {
            ++l;
        }
        shift = l - 1;
        uint64_t numer = (uint64_t(1) << (32 + l)) - (uint64_t(divisor) << 32);
        m = static_cast<uint32_t>(numer / divisor + 1);
    }

    __device__ __forceinline__ uint32_t divmod(uint32_t n, uint32_t& rem) const {
        uint32_t q;
        if (is_pow2) {
            q = n >> shift;
            rem = n & (d - 1);
        } else {
            uint32_t t = __umulhi(n, m);
            q = (t + ((n - t) >> 1)) >> shift;
            rem = n - q * d;
        }
        return q;
    }
};

// 3. Device Inline Helpers & Copy Atom
__device__ __forceinline__ int binary_search_cu(const int32_t* __restrict__ cu, int B, int idx) {
    int lo = 0;
    int hi = B;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <int R_STATIC>
__device__ __forceinline__ int get_r(int r_dyn) {
    if constexpr (R_STATIC > 0) {
        return R_STATIC;
    } else {
        return r_dyn;
    }
}

template <int R_STATIC>
__device__ __forceinline__ int mul_r(int v, int r_dyn) {
    if constexpr (R_STATIC == 2) {
        return v << 1;
    } else if constexpr (R_STATIC == 4) {
        return v << 2;
    } else {
        return v * get_r<R_STATIC>(r_dyn);
    }
}

template <int R_STATIC>
__device__ __forceinline__ int mul_r2(int v, int r_dyn) {
    if constexpr (R_STATIC == 2) {
        return v << 2;
    } else if constexpr (R_STATIC == 4) {
        return v << 4;
    } else {
        const int r = get_r<R_STATIC>(r_dyn);
        return v * (r * r);
    }
}

template <int R_STATIC>
__device__ __forceinline__ int divmod_r(int n, int r_dyn, const FastDivmod32& div_r, int& rem) {
    if constexpr (R_STATIC == 2) {
        rem = n & 1;
        return n >> 1;
    } else if constexpr (R_STATIC == 4) {
        rem = n & 3;
        return n >> 2;
    } else {
        uint32_t urem = 0;
        uint32_t q = div_r.divmod(static_cast<uint32_t>(n), urem);
        rem = static_cast<int>(urem);
        return static_cast<int>(q);
    }
}

template <int R_STATIC>
__device__ __forceinline__ int divmod_r2(int n, int r_dyn, const FastDivmod32& div_r2, int& rem) {
    if constexpr (R_STATIC == 2) {
        rem = n & 3;
        return n >> 2;
    } else if constexpr (R_STATIC == 4) {
        rem = n & 15;
        return n >> 4;
    } else {
        uint32_t urem = 0;
        uint32_t q = div_r2.divmod(static_cast<uint32_t>(n), urem);
        rem = static_cast<int>(urem);
        return static_cast<int>(q);
    }
}

using CopyAtom128 = cute::Copy_Atom<cute::UniversalCopy<uint4>, cutlass::half_t>;

// 4. Global Kernel Template
template <
    int R_STATIC,
    bool IS_BWD,
    bool HAS_TARGET_HW,
    int MODE,
    int NUM_THREADS,
    int UNROLL_VECS>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_pixel_shuffle(
    const cutlass::half_t* __restrict__ src_ptr, // Fwd: (N_in, r^2*C) fp16; Bwd: (N_out, C) fp16
    cutlass::half_t* __restrict__ dst_ptr,       // Fwd: (N_out, C) fp16; Bwd: (N_in, r^2*C) fp16
    const int32_t* __restrict__ cu_in,           // (B+1,) int32
    const int32_t* __restrict__ hw_in,           // (B, 2) int32
    const int32_t* __restrict__ cu_out,          // (B+1,) int32
    const int32_t* __restrict__ hw_out,          // (B, 2) int32
    int B,                                       // scalar
    int r_dyn,                                   // scalar
    int C,                                       // scalar
    int c_vecs,                                  // scalar (C / 8)
    int total_vecs,                              // scalar
    FastDivmod32 div_strip_vecs,                 // scalar struct (r * c_vecs)
    FastDivmod32 div_r,                          // scalar struct (r)
    FastDivmod32 div_r2) {                       // scalar struct (r * r)

    // 1. Setup
    constexpr int VEC_ELEMS = 8;
    const int r = get_r<R_STATIC>(r_dyn);
    const int r2 = r * r;
    const int tid = static_cast<int>(threadIdx.x);
    const int base_vec = static_cast<int>(blockIdx.x) * (NUM_THREADS * UNROLL_VECS) + tid;
    const int ry_blk = static_cast<int>(blockIdx.y);

    using VecLayout = cute::Layout<cute::Shape<cute::_8>, cute::Stride<cute::_1>>;
    using RegVec = decltype(cute::make_tensor<cutlass::half_t>(VecLayout{}));

    RegVec rBuf[UNROLL_VECS];
    int64_t src_off[UNROLL_VECS];
    int64_t dst_off[UNROLL_VECS];
    bool in_bounds[UNROLL_VECS];
    bool is_valid[UNROLL_VECS];

    // 2. Coordinate mapping & predication
    #pragma unroll
    for (int u = 0; u < UNROLL_VECS; ++u) {
        const int vec_idx = base_vec + u * NUM_THREADS;
        in_bounds[u] = (vec_idx < total_vecs);
        is_valid[u] = false;
        src_off[u] = 0;
        dst_off[u] = 0;

        if (!in_bounds[u]) {
            continue;
        }

        if constexpr (MODE == PS_MODE_INPUT_ROW) {
            uint32_t vec_in_strip_u = 0;
            const int in_tok = static_cast<int>(
                div_strip_vecs.divmod(static_cast<uint32_t>(vec_idx), vec_in_strip_u));
            const int vec_in_strip = static_cast<int>(vec_in_strip_u);

            const int b = binary_search_cu(cu_in, B, in_tok);
            const int local_in = in_tok - cu_in[b];
            const int W_in = hw_in[2 * b + 1];
            const int y_in = local_in / W_in;
            const int x_in = local_in % W_in;

            const int H_out = hw_out[2 * b];
            const int W_out = hw_out[2 * b + 1];
            const int y_out = mul_r<R_STATIC>(y_in, r) + ry_blk;
            const int x_out_base = mul_r<R_STATIC>(x_in, r);

            if constexpr (HAS_TARGET_HW) {
                const int rem_w = W_out - x_out_base;
                const int valid_rx = (y_out < H_out && rem_w > 0) ? (r < rem_w ? r : rem_w) : 0;
                is_valid[u] = (vec_in_strip < valid_rx * c_vecs);
            } else {
                is_valid[u] = true;
            }

            const int64_t in_elem =
                (static_cast<int64_t>(in_tok) * r2 + static_cast<int64_t>(ry_blk) * r) * C +
                static_cast<int64_t>(vec_in_strip) * VEC_ELEMS;
            const int64_t out_elem =
                (static_cast<int64_t>(cu_out[b]) + static_cast<int64_t>(y_out) * W_out +
                 static_cast<int64_t>(x_out_base)) *
                    C +
                static_cast<int64_t>(vec_in_strip) * VEC_ELEMS;

            src_off[u] = IS_BWD ? out_elem : in_elem;
            dst_off[u] = IS_BWD ? in_elem : out_elem;
        } else {
            if constexpr (!IS_BWD) {
                const int out_tok = vec_idx / c_vecs;
                const int c_vec = vec_idx % c_vecs;

                const int b = binary_search_cu(cu_out, B, out_tok);
                const int local_out = out_tok - cu_out[b];
                const int W_out = hw_out[2 * b + 1];
                const int y_out = local_out / W_out;
                const int x_out = local_out % W_out;

                int ry = 0;
                int rx = 0;
                const int y_in = divmod_r<R_STATIC>(y_out, r, div_r, ry);
                const int x_in = divmod_r<R_STATIC>(x_out, r, div_r, rx);
                const int W_in = hw_in[2 * b + 1];
                const int in_tok = cu_in[b] + y_in * W_in + x_in;

                src_off[u] =
                    (static_cast<int64_t>(in_tok) * r2 + static_cast<int64_t>(ry * r + rx)) * C +
                    static_cast<int64_t>(c_vec) * VEC_ELEMS;
                dst_off[u] =
                    static_cast<int64_t>(out_tok) * C + static_cast<int64_t>(c_vec) * VEC_ELEMS;
                is_valid[u] = true;
            } else {
                const int in_sub_tok = vec_idx / c_vecs;
                const int c_vec = vec_idx % c_vecs;

                int sub_idx = 0;
                const int in_tok = divmod_r2<R_STATIC>(in_sub_tok, r, div_r2, sub_idx);
                int rx = 0;
                const int ry = divmod_r<R_STATIC>(sub_idx, r, div_r, rx);

                const int b = binary_search_cu(cu_in, B, in_tok);
                const int local_in = in_tok - cu_in[b];
                const int W_in = hw_in[2 * b + 1];
                const int y_in = local_in / W_in;
                const int x_in = local_in % W_in;

                const int H_out = hw_out[2 * b];
                const int W_out = hw_out[2 * b + 1];
                const int y_out = mul_r<R_STATIC>(y_in, r) + ry;
                const int x_out = mul_r<R_STATIC>(x_in, r) + rx;

                if constexpr (HAS_TARGET_HW) {
                    is_valid[u] = (y_out < H_out && x_out < W_out);
                } else {
                    is_valid[u] = true;
                }

                src_off[u] =
                    (static_cast<int64_t>(cu_out[b]) + static_cast<int64_t>(y_out) * W_out +
                     static_cast<int64_t>(x_out)) *
                        C +
                    static_cast<int64_t>(c_vec) * VEC_ELEMS;
                dst_off[u] =
                    static_cast<int64_t>(in_sub_tok) * C + static_cast<int64_t>(c_vec) * VEC_ELEMS;
            }
        }
    }

    // 3. Register prefetch load (128-bit g2r)
    #pragma unroll
    for (int u = 0; u < UNROLL_VECS; ++u) {
        cute::clear(rBuf[u]);
        if (in_bounds[u] && is_valid[u]) {
            auto gSrc = cute::make_tensor(cute::make_gmem_ptr(src_ptr + src_off[u]), VecLayout{});
            cute::copy(CopyAtom128{}, gSrc, rBuf[u]);
        }
    }

    // 4. Vectorized store (128-bit r2g)
    #pragma unroll
    for (int u = 0; u < UNROLL_VECS; ++u) {
        if constexpr (!IS_BWD) {
            if (in_bounds[u] && is_valid[u]) {
                auto gDst = cute::make_tensor(cute::make_gmem_ptr(dst_ptr + dst_off[u]), VecLayout{});
                cute::copy(CopyAtom128{}, rBuf[u], gDst);
            }
        } else {
            if (in_bounds[u]) {
                auto gDst = cute::make_tensor(cute::make_gmem_ptr(dst_ptr + dst_off[u]), VecLayout{});
                cute::copy(CopyAtom128{}, rBuf[u], gDst);
            }
        }
    }
}

} // namespace varlen_pixel_shuffle_detail
