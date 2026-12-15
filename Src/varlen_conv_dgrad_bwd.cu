#include "varlen_conv_ops.cuh"
#include "varlen_conv_common.cuh"
#include "varlen_conv_implicit_gemm.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/half.h>

#include <cstdint>

namespace varlen_convolution_dgrad_detail {

// Compile-time tap count and register-only tap lookup for k=3, stride=2, pad=1.
template <int PARITY_Y, int PARITY_X>
struct ParityTapCount {
    static constexpr int value = (PARITY_Y == 0 && PARITY_X == 0) ? 1 :
                                 ((PARITY_Y == 1 && PARITY_X == 1) ? 4 : 2);
};

template <int PARITY_Y, int PARITY_X>
__device__ __forceinline__ void get_parity_tap(
    int tap_p,
    int& ky,
    int& kx,
    int& dy_off,
    int& dx_off) {
    if constexpr (PARITY_Y == 0 && PARITY_X == 0) {
        ky = 1;
        kx = 1;
        dy_off = 0;
        dx_off = 0;
    } else if constexpr (PARITY_Y == 0 && PARITY_X == 1) {
        if (tap_p == 0) {
            ky = 1;
            kx = 2;
            dy_off = 0;
            dx_off = 0;
        } else {
            ky = 1;
            kx = 0;
            dy_off = 0;
            dx_off = 1;
        }
    } else if constexpr (PARITY_Y == 1 && PARITY_X == 0) {
        if (tap_p == 0) {
            ky = 2;
            kx = 1;
            dy_off = 0;
            dx_off = 0;
        } else {
            ky = 0;
            kx = 1;
            dy_off = 1;
            dx_off = 0;
        }
    } else {
        if (tap_p == 0) {
            ky = 2;
            kx = 2;
            dy_off = 0;
            dx_off = 0;
        } else if (tap_p == 1) {
            ky = 2;
            kx = 0;
            dy_off = 0;
            dx_off = 1;
        } else if (tap_p == 2) {
            ky = 0;
            kx = 2;
            dy_off = 1;
            dx_off = 0;
        } else {
            ky = 0;
            kx = 0;
            dy_off = 1;
            dx_off = 1;
        }
    }
}

template <
    int PARITY_Y,
    int PARITY_X,
    int BM,
    int BN,
    int BK,
    int NUM_THREADS,
    int NUM_STAGES,
    int TILE_MODE>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_conv_dgrad_s2_parity(
    const cutlass::half_t* __restrict__ dy_ptr,    // (L_out, D_out) fp16
    const cutlass::half_t* __restrict__ w_ptr,     // (9*D_in, D_out) fp16
    cutlass::half_t* __restrict__ dx_ptr,          // (L_in, D_in) fp16
    const int32_t* __restrict__ cu_in,             // (B+1,) int32
    const int32_t* __restrict__ hw_in,             // (B, 2) int32
    const int32_t* __restrict__ cu_out,            // (B+1,) int32
    const int32_t* __restrict__ hw_out,            // (B, 2) int32
    const int32_t* __restrict__ cu_tiles_p,        // (B+1,) int32
    int B,                                         // scalar
    int D_out,                                     // scalar
    int D_in) {                                    // scalar

    // --- 1. Compile-Time Constants & Shared Memory Budget ---
    static_assert(PARITY_Y == 0 || PARITY_Y == 1, "PARITY_Y must be 0 or 1");
    static_assert(PARITY_X == 0 || PARITY_X == 1, "PARITY_X must be 0 or 1");
    static_assert(NUM_THREADS == 128, "SM75 2x2x1 TiledMMA requires 128 threads");
    static_assert(NUM_STAGES == 2, "2-stage ping-pong expected");
    static_assert(BM == 64 && (BN == 64 || BN == 128), "Supported CTA tile BM=64, BN=64/128");
    static_assert(BK == 16 || BK == 32, "Supported BK in {16, 32}");

    constexpr int NUM_TAPS_P = ParityTapCount<PARITY_Y, PARITY_X>::value;
    constexpr int VEC_ELEMS = 8;
    constexpr int SMEM_A_ELEMS = BM * BK;
    constexpr int SMEM_B_ELEMS = BN * BK;
    constexpr int SMEM_C_ELEMS = BM * BN;

    static_assert(sizeof(cutlass::half_t) == sizeof(uint16_t),
                  "cutlass::half_t must match uint16_t size");

    union alignas(16) SmemStorage {
        struct {
            uint16_t A_raw[NUM_STAGES][SMEM_A_ELEMS];
            uint16_t B_raw[NUM_STAGES][SMEM_B_ELEMS];
        } gemm;
        uint16_t C_raw[SMEM_C_ELEMS];
    };

    __shared__ SmemStorage smem;
    static_assert(sizeof(SmemStorage) <= varlen_convolution::detail::TARGET_SMEM_BYTES,
                  "SmemStorage exceeds 32KB SM75 SMEM budget");

    // --- 2. CTA Tile & Parity Coordinate Setup ---
    const int tid = static_cast<int>(threadIdx.x);
    const int tile_m = static_cast<int>(blockIdx.x);
    const int tile_n = static_cast<int>(blockIdx.y);
    const int n0 = tile_n * BN;

    const int img_id = varlen_convolution::detail::binary_search_cu(cu_tiles_p, B, tile_m);
    const int in_start = cu_in[img_id];
    const int H = hw_in[2 * img_id];
    const int W = hw_in[2 * img_id + 1];
    const int out_start = cu_out[img_id];
    const int Ho = hw_out[2 * img_id];
    const int Wo = hw_out[2 * img_id + 1];
    const int local_tile_m = tile_m - cu_tiles_p[img_id];

    // Parity grid dimensions (iy = 2*sy + PARITY_Y < H, ix = 2*sx + PARITY_X < W)
    const int Hp = (H > PARITY_Y) ? ((H - PARITY_Y + 1) >> 1) : 0;
    const int Wp = (W > PARITY_X) ? ((W - PARITY_X + 1) >> 1) : 0;

    // --- 3. CuTe Layouts, Swizzle, TiledCopy & TiledMMA Setup ---
    using SwizzleAB = typename varlen_convolution::detail::SwizzleSelector<BK * 2, 2>::type;
    auto smem_layout_A_2d = cute::composition(
        SwizzleAB{},
        cute::Layout<cute::Shape<cute::Int<BM>, cute::Int<BK>>,
                     cute::Stride<cute::Int<BK>, cute::_1>>{});
    auto smem_layout_A = cute::tile_to_shape(
        smem_layout_A_2d,
        cute::make_shape(cute::Int<BM>{}, cute::Int<BK>{}, cute::Int<NUM_STAGES>{}));
    auto sA = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(&smem.gemm.A_raw[0][0])),
        smem_layout_A);

    auto smem_layout_B_2d = cute::composition(
        SwizzleAB{},
        cute::Layout<cute::Shape<cute::Int<BN>, cute::Int<BK>>,
                     cute::Stride<cute::Int<BK>, cute::_1>>{});
    auto smem_layout_B = cute::tile_to_shape(
        smem_layout_B_2d,
        cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}, cute::Int<NUM_STAGES>{}));
    auto sB = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(&smem.gemm.B_raw[0][0])),
        smem_layout_B);

    using SwizzleC = typename varlen_convolution::detail::SwizzleSelector<BN * 2, 2>::type;
    auto smem_layout_C = cute::composition(
        SwizzleC{},
        cute::Layout<cute::Shape<cute::Int<BM>, cute::Int<BN>>,
                     cute::Stride<cute::Int<BN>, cute::_1>>{});
    auto sC = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(smem.C_raw)),
        smem_layout_C);

    constexpr int THREADS_PER_ROW_K = BK / VEC_ELEMS;
    constexpr int ROWS_PER_WAVE_K = NUM_THREADS / THREADS_PER_ROW_K;

    auto g2r_tiled_copy_A = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::make_layout(cute::make_shape(cute::Int<ROWS_PER_WAVE_K>{}, cute::Int<THREADS_PER_ROW_K>{}),
                          cute::LayoutRight{}),
        cute::Layout<cute::Shape<cute::_1, cute::_8>,
                     cute::Stride<cute::_8, cute::_1>>{});
    auto thr_g2r_A = g2r_tiled_copy_A.get_slice(tid);
    auto tXsA_r2s = thr_g2r_A.partition_D(sA);
    auto cA = cute::make_identity_tensor(cute::make_shape(cute::Int<BM>{}, cute::Int<BK>{}));
    auto tAcA = thr_g2r_A.partition_S(cA);

    constexpr int M_REPS_A = decltype(cute::size<1>(tXsA_r2s))::value;
    constexpr int K_REPS_A = decltype(cute::size<2>(tXsA_r2s))::value;
    static_assert(K_REPS_A == 1, "A G2R expects K_REPS_A == 1");

    // Operand B is K-major along D_out (weight slices W[t] have shape (D_in, D_out) row-major).
    auto g2r_tiled_copy_B = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::make_layout(cute::make_shape(cute::Int<ROWS_PER_WAVE_K>{}, cute::Int<THREADS_PER_ROW_K>{}),
                          cute::LayoutRight{}),
        cute::Layout<cute::Shape<cute::_1, cute::_8>,
                     cute::Stride<cute::_8, cute::_1>>{});
    auto thr_g2r_B = g2r_tiled_copy_B.get_slice(tid);
    auto tXsB_r2s = thr_g2r_B.partition_D(sB);
    auto cB = cute::make_identity_tensor(cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}));
    auto tBcB = thr_g2r_B.partition_S(cB);

    constexpr int N_REPS_B = decltype(cute::size<1>(tXsB_r2s))::value;
    constexpr int K_REPS_B = decltype(cute::size<2>(tXsB_r2s))::value;
    constexpr int REG_B_ELEMS = decltype(cute::size(tXsB_r2s(cute::_, cute::_, cute::_, cute::Int<0>{})))::value;

    constexpr int THREADS_PER_ROW_C = BN / VEC_ELEMS;
    constexpr int ROWS_PER_WAVE_C = NUM_THREADS / THREADS_PER_ROW_C;
    auto s2g_tiled_copy_C = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::make_layout(cute::make_shape(cute::Int<ROWS_PER_WAVE_C>{}, cute::Int<THREADS_PER_ROW_C>{}),
                          cute::LayoutRight{}),
        cute::Layout<cute::Shape<cute::_1, cute::_8>,
                     cute::Stride<cute::_8, cute::_1>>{});
    auto thr_s2g_C = s2g_tiled_copy_C.get_slice(tid);
    auto tXsC_s2g = thr_s2g_C.partition_S(sC);
    auto cC = cute::make_identity_tensor(cute::make_shape(cute::Int<BM>{}, cute::Int<BN>{}));
    auto tCcC = thr_s2g_C.partition_S(cC);

    constexpr int M_REPS_C = decltype(cute::size<1>(tXsC_s2g))::value;
    constexpr int N_REPS_C = decltype(cute::size<2>(tXsC_s2g))::value;
    static_assert(N_REPS_C == 1, "C S2G expects N_REPS_C == 1");

    auto tiled_mma = cute::make_tiled_mma(
        varlen_convolution::detail::Sm75MmaAtom{},
        cute::Layout<cute::Shape<cute::_2, cute::_2, cute::_1>,
                     cute::Stride<cute::_1, cute::_2, cute::_4>>{});
    auto thr_mma = tiled_mma.get_slice(tid);

    auto s2r_tiled_copy_A = cute::make_tiled_copy_A(
        cute::Copy_Atom<cute::SM75_U32x2_LDSM_N, cutlass::half_t>{}, tiled_mma);
    auto thr_s2r_A = s2r_tiled_copy_A.get_slice(tid);
    auto tXsA_s2r = thr_s2r_A.partition_S(sA);
    auto tCrA = thr_mma.partition_fragment_A(sA(cute::_, cute::_, cute::Int<0>{}));
    auto tXrA_s2r = thr_s2r_A.retile_D(tCrA);

    auto s2r_tiled_copy_B = cute::make_tiled_copy_B(
        cute::Copy_Atom<cute::SM75_U32x1_LDSM_N, cutlass::half_t>{}, tiled_mma);
    auto thr_s2r_B = s2r_tiled_copy_B.get_slice(tid);
    auto tXsB_s2r = thr_s2r_B.partition_S(sB);
    auto tCrB = thr_mma.partition_fragment_B(sB(cute::_, cute::_, cute::Int<0>{}));
    auto tXrB_s2r = thr_s2r_B.retile_D(tCrB);

    auto tCrC = thr_mma.partition_fragment_C(sC);
    cute::clear(tCrC);

    // --- 4. Precompute Parity Coordinates & Predicates Once ---
    int a_sy[M_REPS_A];
    int a_sx[M_REPS_A];
    const int a_k_local = cute::get<1>(tAcA(cute::Int<0>{}, cute::Int<0>{}, cute::Int<0>{}));

    #pragma unroll
    for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
        const int m_local = cute::get<0>(tAcA(cute::Int<0>{}, m_rep, cute::Int<0>{}));
        int sy = 0;
        int sx = 0;
        bool valid = false;
        varlen_convolution_detail::decode_tile_coord<BM, TILE_MODE>(
            local_tile_m, m_local, Hp, Wp, sy, sx, valid);
        a_sy[m_rep] = valid ? sy : -1;
        a_sx[m_rep] = sx;
    }

    int c_pix_off[M_REPS_C];
    const int c_n_local = cute::get<1>(tCcC(cute::Int<0>{}, cute::Int<0>{}, cute::Int<0>{}));
    const bool c_n_valid = (n0 + c_n_local) < D_in;

    #pragma unroll
    for (int m_rep = 0; m_rep < M_REPS_C; ++m_rep) {
        const int m_local = cute::get<0>(tCcC(cute::Int<0>{}, m_rep, cute::Int<0>{}));
        int sy = 0;
        int sx = 0;
        bool valid = false;
        varlen_convolution_detail::decode_tile_coord<BM, TILE_MODE>(
            local_tile_m, m_local, Hp, Wp, sy, sx, valid);
        if (valid) {
            const int iy = 2 * sy + PARITY_Y;
            const int ix = 2 * sx + PARITY_X;
            c_pix_off[m_rep] = in_start + iy * W + ix;
        } else {
            c_pix_off[m_rep] = -1;
        }
    }

    // Staging register buffers and invariant B boundary predicate
    uint4 tArA_u4[M_REPS_A];
    alignas(16) cutlass::half_t reg_B_buf[REG_B_ELEMS];
    auto tBrB_g2r = cute::make_tensor(
        cute::make_rmem_ptr(reg_B_buf),
        cute::make_layout(cute::shape(tXsB_r2s(cute::_, cute::_, cute::_, cute::Int<0>{}))));
    auto tBpB = cute::make_tensor<bool>(
        cute::make_shape(cute::size<1>(tBrB_g2r), cute::size<2>(tBrB_g2r)));

    const bool b_full_tile = (n0 + BN) <= D_in;
    if (!b_full_tile) {
        #pragma unroll
        for (int n_rep = 0; n_rep < N_REPS_B; ++n_rep) {
            #pragma unroll
            for (int k_rep = 0; k_rep < K_REPS_B; ++k_rep) {
                const int n_local = cute::get<0>(tBcB(cute::Int<0>{}, n_rep, k_rep));
                const bool valid_b = (n0 + n_local) < D_in;
                tBpB(n_rep, k_rep) = valid_b;
            }
        }
    }

    const int num_c_blks = D_out / BK;
    const int total_k_steps = num_c_blks * NUM_TAPS_P;

    auto load_g2r = [&](int step_idx) {
        const int c_blk_idx = step_idx / NUM_TAPS_P;
        const int tap_p = step_idx - c_blk_idx * NUM_TAPS_P;
        const int c_blk = c_blk_idx * BK;

        int ky = 0;
        int kx = 0;
        int dy_off = 0;
        int dx_off = 0;
        get_parity_tap<PARITY_Y, PARITY_X>(tap_p, ky, kx, dy_off, dx_off);
        const int w_tap = ky * 3 + kx;

        #pragma unroll
        for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
            if (a_sy[m_rep] >= 0) {
                const int oy = a_sy[m_rep] + dy_off;
                const int ox = a_sx[m_rep] + dx_off;
                if (oy >= 0 && oy < Ho && ox >= 0 && ox < Wo) {
                    const int64_t a_off =
                        static_cast<int64_t>(out_start + oy * Wo + ox) * D_out + c_blk + a_k_local;
                    tArA_u4[m_rep] = *reinterpret_cast<const uint4*>(dy_ptr + a_off);
                } else {
                    tArA_u4[m_rep] = uint4{0, 0, 0, 0};
                }
            } else {
                tArA_u4[m_rep] = uint4{0, 0, 0, 0};
            }
        }

        const cutlass::half_t* w_tap_ptr = w_ptr + static_cast<int64_t>(w_tap) * D_in * D_out;
        auto gB_tile = cute::make_tensor(
            cute::make_gmem_ptr(w_tap_ptr + static_cast<int64_t>(n0) * D_out + c_blk),
            cute::make_layout(cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}),
                              cute::make_stride(D_out, cute::Int<1>{})));
        auto tBgB = thr_g2r_B.partition_S(gB_tile);

        if (b_full_tile) {
            cute::copy(g2r_tiled_copy_B, tBgB, tBrB_g2r);
        } else {
            cute::clear(tBrB_g2r);
            cute::copy_if(g2r_tiled_copy_B, tBpB, tBgB, tBrB_g2r);
        }
    };

    auto write_r2s = [&](auto stage_tag) {
        #pragma unroll
        for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
            *reinterpret_cast<uint4*>(&tXsA_r2s(cute::Int<0>{}, m_rep, cute::Int<0>{}, stage_tag)) =
                tArA_u4[m_rep];
        }
        #pragma unroll
        for (int n_rep = 0; n_rep < N_REPS_B; ++n_rep) {
            #pragma unroll
            for (int k_rep = 0; k_rep < K_REPS_B; ++k_rep) {
                *reinterpret_cast<uint4*>(&tXsB_r2s(cute::Int<0>{}, n_rep, k_rep, stage_tag)) =
                    *reinterpret_cast<const uint4*>(&tBrB_g2r(cute::Int<0>{}, n_rep, k_rep));
            }
        }
    };

    auto compute_mma = [&](auto stage_tag) {
        cute::copy(s2r_tiled_copy_A, tXsA_s2r(cute::_, cute::_, cute::_, stage_tag), tXrA_s2r);
        cute::copy(s2r_tiled_copy_B, tXsB_s2r(cute::_, cute::_, cute::_, stage_tag), tXrB_s2r);

        #pragma unroll
        for (int k_mma = 0; k_mma < BK / 8; ++k_mma) {
            cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_mma), tCrB(cute::_, cute::_, k_mma), tCrC);
        }
    };

    // --- 5. Main Loop (2-Stage Ping-Pong; handles total_k_steps == 1 cleanly) ---
    if (total_k_steps > 0) {
        load_g2r(0);
        write_r2s(cute::_0{});
        __syncthreads();
    }

    for (int step = 0; step < total_k_steps; step += 2) {
        if (step + 1 < total_k_steps) {
            load_g2r(step + 1);
        }
        compute_mma(cute::_0{});
        if (step + 1 < total_k_steps) {
            write_r2s(cute::_1{});
            __syncthreads();
        } else {
            break;
        }

        if (step + 2 < total_k_steps) {
            load_g2r(step + 2);
        }
        compute_mma(cute::_1{});
        if (step + 2 < total_k_steps) {
            write_r2s(cute::_0{});
            __syncthreads();
        }
    }

    // --- 6. Epilogue: FP32 -> FP16 -> Swizzled SMEM -> Vectorized GMEM Store ---
    __syncthreads();

    auto rC_out = cute::make_fragment_like<cutlass::half_t>(tCrC);
    #pragma unroll
    for (int i = 0; i < cute::size(tCrC); ++i) {
        rC_out(i) = static_cast<cutlass::half_t>(tCrC(i));
    }

    auto tCsC = thr_mma.partition_C(sC);
    cute::copy(rC_out, tCsC);
    __syncthreads();

    if (c_n_valid) {
        #pragma unroll
        for (int m_rep = 0; m_rep < M_REPS_C; ++m_rep) {
            if (c_pix_off[m_rep] >= 0) {
                const uint4 vec = *reinterpret_cast<const uint4*>(
                    &tXsC_s2g(cute::Int<0>{}, m_rep, cute::Int<0>{}));
                *reinterpret_cast<uint4*>(
                    dx_ptr + static_cast<int64_t>(c_pix_off[m_rep]) * D_in + n0 + c_n_local) = vec;
            }
        }
    }
}

template <int K_SIZE, int BN, int BK, int TILE_MODE>
void launch_dgrad_s1(
    const cutlass::half_t* dy_ptr,
    const cutlass::half_t* w_ptr,
    cutlass::half_t* dx_ptr,
    const int32_t* cu_out,
    const int32_t* hw_out,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_tiles_fwd,
    int B,
    int D_out,
    int D_in,
    int64_t num_tiles_fwd,
    cudaStream_t stream) {

    constexpr int BM = 64;
    constexpr int NUM_THREADS = 128;
    constexpr int NUM_STAGES = 2;

    const dim3 grid(
        static_cast<unsigned int>(num_tiles_fwd),
        static_cast<unsigned int>(varlen_convolution::detail::ceil_div(D_in, BN)),
        1);
    const dim3 block(NUM_THREADS, 1, 1);

    varlen_convolution_detail::kernel_varlen_conv_implicit_gemm<
        K_SIZE,
        1,
        BM,
        BN,
        BK,
        NUM_THREADS,
        NUM_STAGES,
        TILE_MODE,
        /*IS_B_KMAJOR=*/true,
        /*FLIP_TAP=*/true,
        /*TAP_OUTER=*/false,
        /*PAD_K_TAIL=*/false><<<grid, block, 0, stream>>>(
            dy_ptr,
            w_ptr,
            dx_ptr,
            cu_out,
            hw_out,
            cu_seqlens,
            grid_hw,
            cu_tiles_fwd,
            B,
            D_out,
            D_in);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int K_SIZE>
void dispatch_dgrad_s1(
    const cutlass::half_t* dy_ptr,
    const cutlass::half_t* w_ptr,
    cutlass::half_t* dx_ptr,
    const int32_t* cu_out,
    const int32_t* hw_out,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_tiles_fwd,
    int B,
    int D_out,
    int D_in,
    int64_t num_tiles_fwd,
    int64_t tile_mode,
    cudaStream_t stream) {

    const bool use_bk32 = (D_out % 32) == 0;
    const bool use_bn128 = (D_in % 128) == 0;

    if (tile_mode == varlen_convolution::detail::TILE_2D_8x8) {
        if (use_bk32) {
            if (use_bn128) {
                launch_dgrad_s1<K_SIZE, 128, 32, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            } else {
                launch_dgrad_s1<K_SIZE, 64, 32, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            }
        } else {
            if (use_bn128) {
                launch_dgrad_s1<K_SIZE, 128, 16, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            } else {
                launch_dgrad_s1<K_SIZE, 64, 16, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            }
        }
    } else {
        if (use_bk32) {
            if (use_bn128) {
                launch_dgrad_s1<K_SIZE, 128, 32, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            } else {
                launch_dgrad_s1<K_SIZE, 64, 32, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            }
        } else {
            if (use_bn128) {
                launch_dgrad_s1<K_SIZE, 128, 16, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            } else {
                launch_dgrad_s1<K_SIZE, 64, 16, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_out, hw_out, cu_seqlens, grid_hw,
                    cu_tiles_fwd, B, D_out, D_in, num_tiles_fwd, stream);
            }
        }
    }
}

template <int PARITY_Y, int PARITY_X, int BN, int BK, int TILE_MODE>
void launch_dgrad_s2_one_parity(
    const cutlass::half_t* dy_ptr,
    const cutlass::half_t* w_ptr,
    cutlass::half_t* dx_ptr,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_out,
    const int32_t* hw_out,
    const int32_t* cu_tiles_p,
    int B,
    int D_out,
    int D_in,
    int64_t num_tiles_p,
    cudaStream_t stream) {

    if (num_tiles_p <= 0) {
        return;
    }

    constexpr int BM = 64;
    constexpr int NUM_THREADS = 128;
    constexpr int NUM_STAGES = 2;

    const dim3 grid(
        static_cast<unsigned int>(num_tiles_p),
        static_cast<unsigned int>(varlen_convolution::detail::ceil_div(D_in, BN)),
        1);
    const dim3 block(NUM_THREADS, 1, 1);

    kernel_varlen_conv_dgrad_s2_parity<
        PARITY_Y,
        PARITY_X,
        BM,
        BN,
        BK,
        NUM_THREADS,
        NUM_STAGES,
        TILE_MODE><<<grid, block, 0, stream>>>(
            dy_ptr,
            w_ptr,
            dx_ptr,
            cu_seqlens,
            grid_hw,
            cu_out,
            hw_out,
            cu_tiles_p,
            B,
            D_out,
            D_in);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BN, int BK, int TILE_MODE>
void launch_dgrad_s2_all_parities(
    const cutlass::half_t* dy_ptr,
    const cutlass::half_t* w_ptr,
    cutlass::half_t* dx_ptr,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_out,
    const int32_t* hw_out,
    const int32_t* cu_tiles_parity,
    int B,
    int D_out,
    int D_in,
    int64_t num_tiles_p00,
    int64_t num_tiles_p01,
    int64_t num_tiles_p10,
    int64_t num_tiles_p11,
    cudaStream_t stream) {

    const int64_t stride_p = static_cast<int64_t>(B) + 1;
    launch_dgrad_s2_one_parity<0, 0, BN, BK, TILE_MODE>(
        dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
        cu_tiles_parity + 0 * stride_p, B, D_out, D_in, num_tiles_p00, stream);
    launch_dgrad_s2_one_parity<0, 1, BN, BK, TILE_MODE>(
        dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
        cu_tiles_parity + 1 * stride_p, B, D_out, D_in, num_tiles_p01, stream);
    launch_dgrad_s2_one_parity<1, 0, BN, BK, TILE_MODE>(
        dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
        cu_tiles_parity + 2 * stride_p, B, D_out, D_in, num_tiles_p10, stream);
    launch_dgrad_s2_one_parity<1, 1, BN, BK, TILE_MODE>(
        dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
        cu_tiles_parity + 3 * stride_p, B, D_out, D_in, num_tiles_p11, stream);
}

void dispatch_dgrad_s2(
    const cutlass::half_t* dy_ptr,
    const cutlass::half_t* w_ptr,
    cutlass::half_t* dx_ptr,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_out,
    const int32_t* hw_out,
    const int32_t* cu_tiles_parity,
    int B,
    int D_out,
    int D_in,
    int64_t num_tiles_p00,
    int64_t num_tiles_p01,
    int64_t num_tiles_p10,
    int64_t num_tiles_p11,
    int64_t tile_mode,
    cudaStream_t stream) {

    const bool use_bk32 = (D_out % 32) == 0;
    const bool use_bn128 = (D_in % 128) == 0;

    if (tile_mode == varlen_convolution::detail::TILE_2D_8x8) {
        if (use_bk32) {
            if (use_bn128) {
                launch_dgrad_s2_all_parities<128, 32, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            } else {
                launch_dgrad_s2_all_parities<64, 32, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            }
        } else {
            if (use_bn128) {
                launch_dgrad_s2_all_parities<128, 16, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            } else {
                launch_dgrad_s2_all_parities<64, 16, varlen_convolution::detail::TILE_2D_8x8>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            }
        }
    } else {
        if (use_bk32) {
            if (use_bn128) {
                launch_dgrad_s2_all_parities<128, 32, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            } else {
                launch_dgrad_s2_all_parities<64, 32, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            }
        } else {
            if (use_bn128) {
                launch_dgrad_s2_all_parities<128, 16, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            } else {
                launch_dgrad_s2_all_parities<64, 16, varlen_convolution::detail::TILE_LINEAR_64>(
                    dy_ptr, w_ptr, dx_ptr, cu_seqlens, grid_hw, cu_out, hw_out,
                    cu_tiles_parity, B, D_out, D_in,
                    num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11, stream);
            }
        }
    }
}

} // namespace varlen_convolution_dgrad_detail

namespace varlen_convolution {

at::Tensor varlen_conv_dgrad(
    const at::Tensor& dy,
    const at::Tensor& weight,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    const at::Tensor& cu_tiles_fwd,
    const at::Tensor& cu_tiles_dgrad_parity,
    int64_t in_len,
    int64_t num_tiles_fwd,
    int64_t num_tiles_p00,
    int64_t num_tiles_p01,
    int64_t num_tiles_p10,
    int64_t num_tiles_p11,
    int64_t k_size,
    int64_t stride,
    int64_t tile_mode) {

    // 1. Guard & Input Validation
    const c10::cuda::CUDAGuard device_guard(dy.device());

    detail::check_cuda_fp16_aligned(dy, "dy", 2);
    detail::check_cuda_fp16_aligned(weight, "weight", 2);
    detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    detail::check_cuda_int32(cu_out, "cu_out", 1);
    detail::check_cuda_int32(hw_out, "hw_out", 2);
    detail::check_cuda_int32(cu_tiles_fwd, "cu_tiles_fwd", 1);

    TORCH_CHECK(weight.device() == dy.device() &&
                cu_seqlens.device() == dy.device() &&
                grid_hw.device() == dy.device() &&
                cu_out.device() == dy.device() &&
                hw_out.device() == dy.device() &&
                cu_tiles_fwd.device() == dy.device(),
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
        detail::check_cuda_int32(cu_tiles_dgrad_parity, "cu_tiles_dgrad_parity", 2);
        TORCH_CHECK(cu_tiles_dgrad_parity.device() == dy.device(),
                    "cu_tiles_dgrad_parity must reside on the same CUDA device");
        TORCH_CHECK(cu_tiles_dgrad_parity.size(0) == 4 && cu_tiles_dgrad_parity.size(1) == B + 1,
                    "cu_tiles_dgrad_parity must have shape (4, B + 1)");
    }

    TORCH_CHECK(tile_mode == detail::TILE_2D_8x8 || tile_mode == detail::TILE_LINEAR_64,
                "invalid tile_mode: ", tile_mode);

    const int64_t D_out = dy.size(1);
    TORCH_CHECK(D_out > 0 && (D_out % 16) == 0, "D_out must be > 0 and divisible by 16, got ", D_out);
    TORCH_CHECK(weight.size(1) == D_out,
                "weight.size(1) must match dy.size(1) (", D_out, "), got ", weight.size(1));

    const int64_t num_taps = k_size * k_size;
    TORCH_CHECK((weight.size(0) % num_taps) == 0,
                "weight.size(0) must be divisible by k_size * k_size");
    const int64_t D_in = weight.size(0) / num_taps;
    TORCH_CHECK(D_in > 0 && (D_in % 16) == 0, "D_in must be > 0 and divisible by 16, got ", D_in);

    TORCH_CHECK(in_len >= 0 && num_tiles_fwd >= 0 &&
                num_tiles_p00 >= 0 && num_tiles_p01 >= 0 &&
                num_tiles_p10 >= 0 && num_tiles_p11 >= 0,
                "in_len and tile counts must be non-negative");

    // 2. Empty Tensor / Zero-Grid Early Return
    if (in_len == 0 || B == 0) {
        return at::zeros({in_len, D_in}, dy.options());
    }
    if (dy.size(0) == 0) {
        return at::zeros({in_len, D_in}, dy.options());
    }
    if (stride == 1 && num_tiles_fwd == 0) {
        return at::zeros({in_len, D_in}, dy.options());
    }
    if (stride == 2 && (num_tiles_p00 + num_tiles_p01 + num_tiles_p10 + num_tiles_p11) == 0) {
        return at::zeros({in_len, D_in}, dy.options());
    }

    // 3. Allocate Output & Launch Kernel(s)
    at::Tensor dx = at::empty({in_len, D_in}, dy.options());

    {
        const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dy.device().index()).stream();
        const auto* dy_ptr = reinterpret_cast<const cutlass::half_t*>(dy.data_ptr<at::Half>());
        const auto* w_ptr = reinterpret_cast<const cutlass::half_t*>(weight.data_ptr<at::Half>());
        auto* dx_ptr = reinterpret_cast<cutlass::half_t*>(dx.data_ptr<at::Half>());
        const int32_t* cu_in_ptr = cu_seqlens.data_ptr<int32_t>();
        const int32_t* hw_in_ptr = grid_hw.data_ptr<int32_t>();
        const int32_t* cu_out_ptr = cu_out.data_ptr<int32_t>();
        const int32_t* hw_out_ptr = hw_out.data_ptr<int32_t>();

        const int B_i = static_cast<int>(B);
        const int D_out_i = static_cast<int>(D_out);
        const int D_in_i = static_cast<int>(D_in);

        if (stride == 1) {
            const int32_t* cu_tiles_ptr = cu_tiles_fwd.data_ptr<int32_t>();
            if (k_size == 3) {
                varlen_convolution_dgrad_detail::dispatch_dgrad_s1<3>(
                    dy_ptr, w_ptr, dx_ptr, cu_out_ptr, hw_out_ptr, cu_in_ptr, hw_in_ptr,
                    cu_tiles_ptr, B_i, D_out_i, D_in_i, num_tiles_fwd, tile_mode, stream);
            } else if (k_size == 5) {
                varlen_convolution_dgrad_detail::dispatch_dgrad_s1<5>(
                    dy_ptr, w_ptr, dx_ptr, cu_out_ptr, hw_out_ptr, cu_in_ptr, hw_in_ptr,
                    cu_tiles_ptr, B_i, D_out_i, D_in_i, num_tiles_fwd, tile_mode, stream);
            } else {
                varlen_convolution_dgrad_detail::dispatch_dgrad_s1<7>(
                    dy_ptr, w_ptr, dx_ptr, cu_out_ptr, hw_out_ptr, cu_in_ptr, hw_in_ptr,
                    cu_tiles_ptr, B_i, D_out_i, D_in_i, num_tiles_fwd, tile_mode, stream);
            }
        } else {
            const int32_t* cu_tiles_p_ptr = cu_tiles_dgrad_parity.data_ptr<int32_t>();
            varlen_convolution_dgrad_detail::dispatch_dgrad_s2(
                dy_ptr, w_ptr, dx_ptr, cu_in_ptr, hw_in_ptr, cu_out_ptr, hw_out_ptr,
                cu_tiles_p_ptr, B_i, D_out_i, D_in_i,
                num_tiles_p00, num_tiles_p01, num_tiles_p10, num_tiles_p11,
                tile_mode, stream);
        }
    }

    return dx;
}

} // namespace varlen_convolution
