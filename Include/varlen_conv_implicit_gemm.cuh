#pragma once

#include "varlen_conv_common.cuh"

#include <cute/tensor.hpp>
#include <cutlass/half.h>

#include <cstdint>
#include <type_traits>

namespace varlen_convolution_detail {

// Helper to map (local_tile_m, m_local) to 2D pixel coordinates (oy, ox) and validity.
template <int BM, int TILE_MODE>
__device__ __forceinline__ void decode_tile_coord(
    int local_tile_m,
    int m_local,
    int Hc,
    int Wc,
    int& oy,
    int& ox,
    bool& m_valid) {
    if constexpr (TILE_MODE == varlen_convolution::detail::TILE_2D_8x8) {
        static_assert(BM == 64, "TILE_2D_8x8 requires BM == 64");
        const int tiles_x = (Wc + 7) >> 3;
        const int ty = local_tile_m / tiles_x;
        const int tx = local_tile_m - ty * tiles_x;
        oy = (ty << 3) + (m_local >> 3);
        ox = (tx << 3) + (m_local & 7);
        m_valid = (oy < Hc) && (ox < Wc);
    } else {
        const int lin = local_tile_m * BM + m_local;
        oy = lin / Wc;
        ox = lin - oy * Wc;
        m_valid = (oy < Hc);
    }
}

// Helper defining SMEM layout configuration for operand B (N-major for Fwd, K-major for Dgrad).
template <int BN, int BK, bool IS_B_KMAJOR>
struct SmemBLayoutTraits {
    using S2RAtomOp = std::conditional_t<
        IS_B_KMAJOR,
        cute::SM75_U32x4_LDSM_N,
        cute::SM75_U16x8_LDSM_T>;

    static constexpr int G2R_THREADS_FAST = IS_B_KMAJOR ? (BK / 8) : (BN / 8);
    static constexpr int G2R_THREADS_SLOW = 0; // Computed from NUM_THREADS / G2R_THREADS_FAST

    __host__ __device__ static constexpr auto make_atom() {
        if constexpr (IS_B_KMAJOR) {
            return varlen_convolution::detail::make_smem_atom_half_kmajor<BK>();
        } else {
            return varlen_convolution::detail::make_smem_atom_half_mnmajor<BN>();
        }
    }
};

template <
    int K_SIZE,
    int STRIDE,
    int BM,
    int BN,
    int BK,
    int NUM_THREADS,
    int NUM_STAGES,
    int TILE_MODE,
    bool IS_B_KMAJOR,
    bool FLIP_TAP,
    bool TAP_OUTER,
    bool PAD_K_TAIL>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_conv_implicit_gemm(
    const cutlass::half_t* __restrict__ a_ptr,     // (L_a, D_k) fp16
    const cutlass::half_t* __restrict__ b_ptr,     // (K_SIZE*K_SIZE*D_in, D_out) fp16
    cutlass::half_t* __restrict__ c_ptr,           // (L_c, D_n) fp16
    const int32_t* __restrict__ cu_a,              // (B+1,) int32
    const int32_t* __restrict__ hw_a,              // (B, 2) int32
    const int32_t* __restrict__ cu_c,              // (B+1,) int32
    const int32_t* __restrict__ hw_c,              // (B, 2) int32
    const int32_t* __restrict__ cu_tiles,          // (B+1,) int32
    int B,                                         // scalar
    int D_k,                                       // scalar
    int D_n) {                                     // scalar

    // --- 1. Compile-Time Constants & Shared Memory Budget ---
    static_assert(K_SIZE == 3 || K_SIZE == 5 || K_SIZE == 7, "Unsupported K_SIZE");
    static_assert(STRIDE == 1 || STRIDE == 2, "Unsupported STRIDE");
    static_assert(!IS_B_KMAJOR || STRIDE == 1, "Dgrad reuse requires STRIDE == 1");
    static_assert(NUM_THREADS == 128, "SM75 2x2x1 TiledMMA requires 128 threads");
    static_assert(NUM_STAGES == 1 || NUM_STAGES == 2, "NUM_STAGES must be 1 or 2");
    static_assert(BM == 64 && (BN == 64 || BN == 128), "Supported CTA tile BM=64, BN=64/128");
    static_assert(BK == 16 || BK == 32 || BK == 64, "Supported BK in {16, 32, 64}");

    constexpr int PAD = K_SIZE / 2;
    constexpr int NUM_TAPS = K_SIZE * K_SIZE;
    constexpr int VEC_ELEMS = 8;
    constexpr int SMEM_A_ELEMS = BM * BK;
    constexpr int SMEM_B_ELEMS = BK * BN;
    constexpr int SMEM_C_ELEMS = BM * BN;

    static_assert(sizeof(cutlass::half_t) == sizeof(uint16_t),
                  "cutlass::half_t must match uint16_t size");

    union alignas(16) SmemStorage {
        struct {
            alignas(16) uint16_t A_raw[NUM_STAGES][SMEM_A_ELEMS];
            alignas(16) uint16_t B_raw[NUM_STAGES][SMEM_B_ELEMS];
        } gemm;
        alignas(16) uint16_t C_raw[SMEM_C_ELEMS];
    };

    __shared__ SmemStorage smem;
    static_assert(sizeof(SmemStorage) <= varlen_convolution::detail::TARGET_SMEM_BYTES,
                  "SmemStorage exceeds 32KB SM75 SMEM budget");

    // --- 2. CTA Tile & Image Coordinate Setup ---
    const int tid = static_cast<int>(threadIdx.x);
    const int tile_m = static_cast<int>(blockIdx.x);
    const int tile_n = static_cast<int>(blockIdx.y);
    const int n0 = tile_n * BN;

    const int img_id = varlen_convolution::detail::binary_search_cu(cu_tiles, B, tile_m);
    const int a_start = cu_a[img_id];
    const int Ha = hw_a[2 * img_id];
    const int Wa = hw_a[2 * img_id + 1];
    const int c_start = cu_c[img_id];
    const int Hc = hw_c[2 * img_id];
    const int Wc = hw_c[2 * img_id + 1];
    const int local_tile_m = tile_m - cu_tiles[img_id];

    // --- 3. CuTe Layouts, Swizzle, TiledCopy & TiledMMA Setup ---
    auto smem_layout_A = cute::tile_to_shape(
        varlen_convolution::detail::make_smem_atom_half_kmajor<BK>(),
        cute::make_shape(cute::Int<BM>{}, cute::Int<BK>{}, cute::Int<NUM_STAGES>{}));
    auto sA = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(&smem.gemm.A_raw[0][0])),
        smem_layout_A);

    using BTraits = SmemBLayoutTraits<BN, BK, IS_B_KMAJOR>;
    auto smem_layout_B = cute::tile_to_shape(
        BTraits::make_atom(),
        cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}, cute::Int<NUM_STAGES>{}));
    auto sB = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(&smem.gemm.B_raw[0][0])),
        smem_layout_B);

    auto smem_layout_C = cute::tile_to_shape(
        varlen_convolution::detail::make_smem_atom_half_rowmajor<BN>(),
        cute::make_shape(cute::Int<BM>{}, cute::Int<BN>{}));
    auto sC = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(smem.C_raw)),
        smem_layout_C);

    // G2R / R2S TiledCopy for A (K-major: 128-bit along K)
    constexpr int THREADS_PER_ROW_A = BK / VEC_ELEMS;
    constexpr int ROWS_PER_WAVE_A = NUM_THREADS / THREADS_PER_ROW_A;
    auto g2r_tiled_copy_A = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::make_layout(cute::make_shape(cute::Int<ROWS_PER_WAVE_A>{}, cute::Int<THREADS_PER_ROW_A>{}),
                          cute::LayoutRight{}),
        cute::Layout<cute::Shape<cute::_1, cute::_8>, cute::Stride<cute::_8, cute::_1>>{});
    auto thr_g2r_A = g2r_tiled_copy_A.get_slice(tid);
    auto tXsA_r2s = thr_g2r_A.partition_D(sA);
    auto cA = cute::make_identity_tensor(cute::make_shape(cute::Int<BM>{}, cute::Int<BK>{}));
    auto tAcA = thr_g2r_A.partition_S(cA);

    constexpr int M_REPS_A = decltype(cute::size<1>(tXsA_r2s))::value;
    constexpr int K_REPS_A = decltype(cute::size<2>(tXsA_r2s))::value;
    static_assert(K_REPS_A == 1, "A G2R expects K_REPS_A == 1");

    // G2R / R2S TiledCopy for B (N-major for Fwd, K-major for Dgrad)
    constexpr int B_THREADS_FAST = BTraits::G2R_THREADS_FAST;
    constexpr int B_THREADS_SLOW = NUM_THREADS / B_THREADS_FAST;
    auto make_g2r_copy_B = []() {
        if constexpr (IS_B_KMAJOR) {
            return cute::make_tiled_copy(
                cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
                cute::make_layout(cute::make_shape(cute::Int<B_THREADS_SLOW>{}, cute::Int<B_THREADS_FAST>{}),
                                  cute::LayoutRight{}),
                cute::Layout<cute::Shape<cute::_1, cute::_8>, cute::Stride<cute::_8, cute::_1>>{});
        } else {
            return cute::make_tiled_copy(
                cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
                cute::make_layout(cute::make_shape(cute::Int<B_THREADS_FAST>{}, cute::Int<B_THREADS_SLOW>{}),
                                  cute::LayoutLeft{}),
                cute::Layout<cute::Shape<cute::_8, cute::_1>, cute::Stride<cute::_1, cute::_8>>{});
        }
    };
    auto g2r_tiled_copy_B = make_g2r_copy_B();
    auto thr_g2r_B = g2r_tiled_copy_B.get_slice(tid);
    auto tXsB_r2s = thr_g2r_B.partition_D(sB);
    auto cB = cute::make_identity_tensor(cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}));
    auto tBcB = thr_g2r_B.partition_S(cB);

    constexpr int N_REPS_B = decltype(cute::size<1>(tXsB_r2s))::value;
    constexpr int K_REPS_B = decltype(cute::size<2>(tXsB_r2s))::value;
    constexpr int REG_B_ELEMS = decltype(cute::size(tXsB_r2s(cute::_, cute::_, cute::_, cute::Int<0>{})))::value;

    // S2G TiledCopy for C (row-major along BN)
    constexpr int THREADS_PER_ROW_C = BN / VEC_ELEMS;
    constexpr int ROWS_PER_WAVE_C = NUM_THREADS / THREADS_PER_ROW_C;
    auto s2g_tiled_copy_C = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::make_layout(cute::make_shape(cute::Int<ROWS_PER_WAVE_C>{}, cute::Int<THREADS_PER_ROW_C>{}),
                          cute::LayoutRight{}),
        cute::Layout<cute::Shape<cute::_1, cute::_8>, cute::Stride<cute::_8, cute::_1>>{});
    auto thr_s2g_C = s2g_tiled_copy_C.get_slice(tid);
    auto tXsC_s2g = thr_s2g_C.partition_S(sC);
    auto cC = cute::make_identity_tensor(cute::make_shape(cute::Int<BM>{}, cute::Int<BN>{}));
    auto tCcC = thr_s2g_C.partition_S(cC);

    constexpr int M_REPS_C = decltype(cute::size<1>(tXsC_s2g))::value;
    constexpr int N_REPS_C = decltype(cute::size<2>(tXsC_s2g))::value;
    static_assert(N_REPS_C == 1, "C S2G expects N_REPS_C == 1");

    // TiledMMA & S2R (ldmatrix x4)
    auto tiled_mma = cute::make_tiled_mma(
        varlen_convolution::detail::Sm75MmaAtom{},
        cute::Layout<cute::Shape<cute::_2, cute::_2, cute::_1>,
                     cute::Stride<cute::_1, cute::_2, cute::_4>>{},
        cute::Tile<cute::_32, cute::_32, cute::_16>{});
    auto thr_mma = tiled_mma.get_slice(tid);

    auto s2r_tiled_copy_A = cute::make_tiled_copy_A(
        cute::Copy_Atom<cute::SM75_U32x4_LDSM_N, cutlass::half_t>{}, tiled_mma);
    auto thr_s2r_A = s2r_tiled_copy_A.get_slice(tid);
    auto tXsA_s2r = thr_s2r_A.partition_S(sA);
    auto tCrA = thr_mma.partition_fragment_A(sA(cute::_, cute::_, cute::Int<0>{}));
    auto tXrA_s2r = thr_s2r_A.retile_D(tCrA);

    auto s2r_tiled_copy_B = cute::make_tiled_copy_B(
        cute::Copy_Atom<typename BTraits::S2RAtomOp, cutlass::half_t>{}, tiled_mma);
    auto thr_s2r_B = s2r_tiled_copy_B.get_slice(tid);
    auto tXsB_s2r = thr_s2r_B.partition_S(sB);
    auto tCrB = thr_mma.partition_fragment_B(sB(cute::_, cute::_, cute::Int<0>{}));
    auto tXrB_s2r = thr_s2r_B.retile_D(tCrB);

    auto tCrC = thr_mma.partition_fragment_C(sC);
    cute::clear(tCrC);

    // --- 4. Precompute Pixel Coordinates & Predicates Once ---
    constexpr int A_COORD_STRIDE = IS_B_KMAJOR ? 1 : STRIDE;
    int a_oy[M_REPS_A];
    int a_ox[M_REPS_A];
    const int a_k_local = cute::get<1>(tAcA(cute::Int<0>{}, cute::Int<0>{}, cute::Int<0>{}));

    #pragma unroll
    for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
        const int m_local = cute::get<0>(tAcA(cute::Int<0>{}, m_rep, cute::Int<0>{}));
        int oy = 0;
        int ox = 0;
        bool valid = false;
        decode_tile_coord<BM, TILE_MODE>(local_tile_m, m_local, Hc, Wc, oy, ox, valid);
        a_oy[m_rep] = valid ? (oy * A_COORD_STRIDE) : -1;
        a_ox[m_rep] = ox * A_COORD_STRIDE;
    }

    int c_pix_off[M_REPS_C];
    const int c_n_local = cute::get<1>(tCcC(cute::Int<0>{}, cute::Int<0>{}, cute::Int<0>{}));
    const bool c_n_valid = (n0 + c_n_local) < D_n;

    #pragma unroll
    for (int m_rep = 0; m_rep < M_REPS_C; ++m_rep) {
        const int m_local = cute::get<0>(tCcC(cute::Int<0>{}, m_rep, cute::Int<0>{}));
        int oy = 0;
        int ox = 0;
        bool valid = false;
        decode_tile_coord<BM, TILE_MODE>(local_tile_m, m_local, Hc, Wc, oy, ox, valid);
        c_pix_off[m_rep] = valid ? (c_start + oy * Wc + ox) : -1;
    }

    // Staging register buffers (16-byte aligned for 128-bit g2r / r2s)
    uint4 tArA_u4[M_REPS_A];
    alignas(16) cutlass::half_t reg_B_buf[REG_B_ELEMS];
    auto tBrB_g2r = cute::make_tensor(
        cute::make_rmem_ptr(reg_B_buf),
        cute::make_layout(cute::shape(tXsB_r2s(cute::_, cute::_, cute::_, cute::Int<0>{}))));
    auto tBpB = cute::make_tensor<bool>(
        cute::make_shape(cute::size<1>(tBrB_g2r), cute::size<2>(tBrB_g2r)));
    const bool b_n_full = (n0 + BN) <= D_n;
    if constexpr (!PAD_K_TAIL) {
        if (!b_n_full) {
            #pragma unroll
            for (int n_rep = 0; n_rep < N_REPS_B; ++n_rep) {
                #pragma unroll
                for (int k_rep = 0; k_rep < K_REPS_B; ++k_rep) {
                    const int n_local = cute::get<0>(tBcB(cute::Int<0>{}, n_rep, k_rep));
                    tBpB(n_rep, k_rep) = (n0 + n_local) < D_n;
                }
            }
        }
    }

    const int num_c_blks = (D_k + BK - 1) / BK;
    const int total_k_steps = num_c_blks * NUM_TAPS;

    auto load_g2r = [&](int step_idx) {
        const int c_blk_idx = TAP_OUTER ? (step_idx % num_c_blks) : (step_idx / NUM_TAPS);
        const int tap = TAP_OUTER ? (step_idx / num_c_blks) : (step_idx % NUM_TAPS);
        const int c_blk = c_blk_idx * BK;

        const int t_eff = FLIP_TAP ? (NUM_TAPS - 1 - tap) : tap;
        const int ky = t_eff / K_SIZE;
        const int kx = t_eff - ky * K_SIZE;
        const int dy_off = ky - PAD;
        const int dx_off = kx - PAD;

        const bool k_in_bounds = !PAD_K_TAIL || ((c_blk + a_k_local) < D_k);

        #pragma unroll
        for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
            if (a_oy[m_rep] >= 0 && k_in_bounds) {
                const int iy_a = a_oy[m_rep] + dy_off;
                const int ix_a = a_ox[m_rep] + dx_off;
                if (iy_a >= 0 && iy_a < Ha && ix_a >= 0 && ix_a < Wa) {
                    const int64_t a_off =
                        static_cast<int64_t>(a_start + iy_a * Wa + ix_a) * D_k + c_blk + a_k_local;
                    tArA_u4[m_rep] = *reinterpret_cast<const uint4*>(a_ptr + a_off);
                } else {
                    tArA_u4[m_rep] = uint4{0, 0, 0, 0};
                }
            } else {
                tArA_u4[m_rep] = uint4{0, 0, 0, 0};
            }
        }

        const cutlass::half_t* b_tap_ptr = b_ptr + static_cast<int64_t>(tap) * D_k * D_n;
        auto make_gB_tile = [&]() {
            if constexpr (IS_B_KMAJOR) {
                return cute::make_tensor(
                    cute::make_gmem_ptr(b_tap_ptr + static_cast<int64_t>(n0) * D_k + c_blk),
                    cute::make_layout(cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}),
                                      cute::make_stride(D_k, cute::Int<1>{})));
            } else {
                return cute::make_tensor(
                    cute::make_gmem_ptr(b_tap_ptr + static_cast<int64_t>(c_blk) * D_n + n0),
                    cute::make_layout(cute::make_shape(cute::Int<BN>{}, cute::Int<BK>{}),
                                      cute::make_stride(cute::Int<1>{}, D_n)));
            }
        };
        auto gB_tile = make_gB_tile();
        auto tBgB = thr_g2r_B.partition_S(gB_tile);

        if constexpr (!PAD_K_TAIL) {
            if (b_n_full) {
                cute::copy(g2r_tiled_copy_B, tBgB, tBrB_g2r);
            } else {
                cute::clear(tBrB_g2r);
                cute::copy_if(g2r_tiled_copy_B, tBpB, tBgB, tBrB_g2r);
            }
        } else {
            const bool b_full_tile = b_n_full && ((c_blk + BK) <= D_k);
            if (b_full_tile) {
                cute::copy(g2r_tiled_copy_B, tBgB, tBrB_g2r);
            } else {
                #pragma unroll
                for (int n_rep = 0; n_rep < N_REPS_B; ++n_rep) {
                    #pragma unroll
                    for (int k_rep = 0; k_rep < K_REPS_B; ++k_rep) {
                        const int n_local = cute::get<0>(tBcB(cute::Int<0>{}, n_rep, k_rep));
                        const int k_local = cute::get<1>(tBcB(cute::Int<0>{}, n_rep, k_rep));
                        const bool valid_b = ((n0 + n_local) < D_n) && ((c_blk + k_local) < D_k);
                        tBpB(n_rep, k_rep) = valid_b;
                    }
                }
                cute::clear(tBrB_g2r);
                cute::copy_if(g2r_tiled_copy_B, tBpB, tBgB, tBrB_g2r);
            }
        }
    };

    auto write_r2s = [&](auto stage_tag) {
        #pragma unroll
        for (int m_rep = 0; m_rep < M_REPS_A; ++m_rep) {
            varlen_convolution::detail::st_shared_u4(
                &tXsA_r2s(cute::Int<0>{}, m_rep, cute::Int<0>{}, stage_tag),
                tArA_u4[m_rep]);
        }
        #pragma unroll
        for (int n_rep = 0; n_rep < N_REPS_B; ++n_rep) {
            #pragma unroll
            for (int k_rep = 0; k_rep < K_REPS_B; ++k_rep) {
                varlen_convolution::detail::st_shared_u4(
                    &tXsB_r2s(cute::Int<0>{}, n_rep, k_rep, stage_tag),
                    *reinterpret_cast<const uint4*>(&tBrB_g2r(cute::Int<0>{}, n_rep, k_rep)));
            }
        }
    };

    auto compute_mma = [&](auto stage_tag) {
        cute::copy(s2r_tiled_copy_A, tXsA_s2r(cute::_, cute::_, cute::_, stage_tag), tXrA_s2r);
        cute::copy(s2r_tiled_copy_B, tXsB_s2r(cute::_, cute::_, cute::_, stage_tag), tXrB_s2r);

        #pragma unroll
        for (int k_mma = 0; k_mma < cute::size<2>(tCrA); ++k_mma) {
            cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_mma), tCrB(cute::_, cute::_, k_mma), tCrC);
        }
    };

    // --- 5. Main Loop (1-Stage or 2-Stage Ping-Pong) ---
    if constexpr (NUM_STAGES == 1) {
        for (int step = 0; step < total_k_steps; ++step) {
            load_g2r(step);
            write_r2s(cute::_0{});
            __syncthreads();

            compute_mma(cute::_0{});
            __syncthreads();
        }
    } else {
        // Prologue: stage 0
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
                    c_ptr + static_cast<int64_t>(c_pix_off[m_rep]) * D_n + n0 + c_n_local) = vec;
            }
        }
    }
}

} // namespace varlen_convolution_detail
