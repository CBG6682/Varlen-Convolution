#include "varlen_conv_ops.cuh"
#include "varlen_conv_common.cuh"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace varlen_conv_wgrad_detail {

// --- Device Kernels ---

template <
    int K_SIZE,
    int STRIDE,
    int BM,
    int BN,
    int BK,
    int NUM_THREADS,
    int NUM_STAGES>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_conv_wgrad_splitk(
    const cutlass::half_t* __restrict__ x_ptr,   // (L_in, D_in) fp16
    const cutlass::half_t* __restrict__ dy_ptr,  // (L_out, D_out) fp16
    float* __restrict__ dw_partial_ptr,          // (splits, K_SIZE*K_SIZE*D_in, D_out) fp32
    const int32_t* __restrict__ cu_seqlens,      // (B+1,) int32
    const int32_t* __restrict__ grid_hw,         // (B, 2) int32
    const int32_t* __restrict__ cu_out,          // (B+1,) int32
    const int32_t* __restrict__ hw_out,          // (B, 2) int32
    int B,                                       // scalar
    int L_out,                                   // scalar
    int D_in,                                    // scalar
    int D_out,                                   // scalar
    int splits) {                                // scalar
    static_assert(K_SIZE == 3 || K_SIZE == 5 || K_SIZE == 7, "Unsupported K_SIZE");
    static_assert(STRIDE == 1 || STRIDE == 2, "Unsupported STRIDE");
    static_assert(BM == 16 || BM == 64, "Unsupported BM");
    static_assert(BN == 64, "Unsupported BN");
    static_assert(BK == 32, "Unsupported BK");
    static_assert(NUM_THREADS == 128, "Unsupported NUM_THREADS");
    static_assert(NUM_STAGES == 2, "Expected 2-stage ping-pong pipeline");

    constexpr int PAD = (STRIDE == 1) ? (K_SIZE / 2) : 1;
    constexpr int ACTIVE_THREADS_A = (BM == 64) ? 128 : 64;

    // 1. Shared memory layout and budget check
    static_assert(sizeof(cutlass::half_t) == sizeof(uint16_t),
                  "cutlass::half_t must match uint16_t size");
    struct alignas(16) MainloopSmem {
        alignas(16) uint16_t sA_raw[NUM_STAGES * BM * BK];
        alignas(16) uint16_t sB_raw[NUM_STAGES * BN * BK];
    };
    union alignas(16) SmemStorage {
        MainloopSmem mainloop;
        alignas(16) float sC[BM * BN];
    };
    static_assert(sizeof(SmemStorage) <= varlen_convolution::detail::TARGET_SMEM_BYTES,
                  "SmemStorage exceeds 32 KB target SMEM budget");

    extern __shared__ uint4 smem_raw[];
    SmemStorage& smem = *reinterpret_cast<SmemStorage*>(smem_raw);

    // 2. Block assignment and Split-K token range
    const int tid = static_cast<int>(threadIdx.x);
    const int c_tiles = (D_in + BM - 1) / BM;
    const int tap = static_cast<int>(blockIdx.x) / c_tiles;
    const int c_tile = static_cast<int>(blockIdx.x) % c_tiles;
    const int n_tile = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);

    const int ky = tap / K_SIZE;
    const int kx = tap - ky * K_SIZE;
    const int c_base = c_tile * BM;
    const int n_base = n_tile * BN;

    const int p_begin = static_cast<int>((static_cast<int64_t>(split_id) * L_out) / splits);
    const int p_end = static_cast<int>((static_cast<int64_t>(split_id + 1) * L_out) / splits);
    const int total_k_steps = (p_end > p_begin) ? ((p_end - p_begin + BK - 1) / BK) : 0;

    // 3. SMEM, Copy, and MMA definitions
    using SwizzleC = typename varlen_convolution::detail::SwizzleSelector<BN * 4, 4>::type;

    using SmemLayoutA = decltype(cute::tile_to_shape(
        varlen_convolution::detail::make_smem_atom_half_mnmajor<BM>(),
        cute::Shape<cute::Int<BM>, cute::Int<BK>, cute::Int<NUM_STAGES>>{}));

    using SmemLayoutB = decltype(cute::tile_to_shape(
        varlen_convolution::detail::make_smem_atom_half_mnmajor<BN>(),
        cute::Shape<cute::Int<BN>, cute::Int<BK>, cute::Int<NUM_STAGES>>{}));

    using SmemLayoutC = decltype(cute::composition(
        SwizzleC{},
        cute::Layout<cute::Shape<cute::Int<BM>, cute::Int<BN>>,
                     cute::Stride<cute::Int<BN>, cute::_1>>{}));

    auto sA = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(smem.mainloop.sA_raw)),
        SmemLayoutA{});
    auto sB = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<cutlass::half_t*>(smem.mainloop.sB_raw)),
        SmemLayoutB{});

    // TiledMMA balances 4 warps across (M, N) with 16-wide K permutation for LDSM_T x4
    using WarpLayout = cute::conditional_t<
        BM == 64,
        cute::Layout<cute::Shape<cute::_2, cute::_2, cute::_1>,
                     cute::Stride<cute::_1, cute::_2, cute::_4>>,
        cute::Layout<cute::Shape<cute::_1, cute::_4, cute::_1>,
                     cute::Stride<cute::_1, cute::_1, cute::_4>>>;
    using PermTile = cute::conditional_t<
        BM == 64,
        cute::Tile<cute::_32, cute::_32, cute::_16>,
        cute::Tile<cute::_16, cute::_64, cute::_16>>;
    auto tiled_mma = cute::make_tiled_mma(
        varlen_convolution::detail::Sm75MmaAtom{}, WarpLayout{}, PermTile{});
    auto thr_mma = tiled_mma.get_thread_slice(tid);

    auto tCrA = thr_mma.partition_fragment_A(sA(cute::_, cute::_, cute::_0{}));
    auto tCrB = thr_mma.partition_fragment_B(sB(cute::_, cute::_, cute::_0{}));
    auto tCrC = thr_mma.partition_fragment_C(
        cute::make_tensor(cute::make_smem_ptr(smem.sC), SmemLayoutC{}));
    cute::clear(tCrC);

    // S2R transposed ldmatrix x4 copies for M-major sA and N-major sB
    auto s2r_tiled_copy_a = cute::make_tiled_copy_A(
        cute::Copy_Atom<cute::SM75_U16x8_LDSM_T, cutlass::half_t>{}, tiled_mma);
    auto s2r_thr_copy_a = s2r_tiled_copy_a.get_thread_slice(tid);
    auto tXsA_r = s2r_thr_copy_a.partition_S(sA);
    auto tCrA_copy_view = s2r_thr_copy_a.retile_D(tCrA);

    auto s2r_tiled_copy_b = cute::make_tiled_copy_B(
        cute::Copy_Atom<cute::SM75_U16x8_LDSM_T, cutlass::half_t>{}, tiled_mma);
    auto s2r_thr_copy_b = s2r_tiled_copy_b.get_thread_slice(tid);
    auto tXsB_r = s2r_thr_copy_b.partition_S(sB);
    auto tCrB_copy_view = s2r_thr_copy_b.retile_D(tCrB);

    // G2R/R2S copies for x (A) and dy (B)
    using ThreadLayoutA = cute::conditional_t<
        BM == 64,
        cute::Layout<cute::Shape<cute::_8, cute::_16>, cute::Stride<cute::_1, cute::_8>>,
        cute::Layout<cute::Shape<cute::_2, cute::_32>, cute::Stride<cute::_1, cute::_2>>>;
    auto g2r_tiled_copy_a = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        ThreadLayoutA{},
        cute::Layout<cute::Shape<cute::_8, cute::_1>, cute::Stride<cute::_1, cute::_8>>{});
    auto g2r_thr_copy_a = g2r_tiled_copy_a.get_thread_slice(
        (tid < ACTIVE_THREADS_A) ? tid : 0);
    auto tXsA_w = g2r_thr_copy_a.partition_D(sA);

    constexpr int M_REPS_A = decltype(cute::size<1>(tXsA_w))::value;
    constexpr int K_REPS_A = decltype(cute::size<2>(tXsA_w))::value;
    uint4 tArA_u4[M_REPS_A][K_REPS_A];

    auto cA = cute::make_identity_tensor(cute::Shape<cute::Int<BM>, cute::Int<BK>>{});
    auto tAcA = g2r_thr_copy_a.partition_S(cA);

    auto g2r_tiled_copy_b = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, cutlass::half_t>{},
        cute::Layout<cute::Shape<cute::_8, cute::_16>, cute::Stride<cute::_1, cute::_8>>{},
        cute::Layout<cute::Shape<cute::_8, cute::_1>, cute::Stride<cute::_1, cute::_8>>{});
    auto g2r_thr_copy_b = g2r_tiled_copy_b.get_thread_slice(tid);
    auto tXsB_w = g2r_thr_copy_b.partition_D(sB);

    constexpr int REG_B_ELEMS = decltype(cute::size(tXsB_w(cute::_, cute::_, cute::_, cute::_0{})))::value;
    alignas(16) cutlass::half_t reg_B_buf[REG_B_ELEMS];
    auto tBrB_g2r = cute::make_tensor(
        cute::make_rmem_ptr(reg_B_buf),
        cute::make_layout(cute::shape(tXsB_w(cute::_, cute::_, cute::_, cute::_0{}))));

    auto cB = cute::make_identity_tensor(cute::Shape<cute::Int<BN>, cute::Int<BK>>{});
    auto tBcB = g2r_thr_copy_b.partition_S(cB);
    auto tBpB_full = cute::make_tensor<bool>(cute::make_shape(cute::size<1>(tBrB_g2r), cute::size<2>(tBrB_g2r)));
    auto tBpB_tail = cute::make_tensor<bool>(cute::make_shape(cute::size<1>(tBrB_g2r), cute::size<2>(tBrB_g2r)));

    // 4. Precompute static G2R predicates and image tracking state
    if (total_k_steps > 0) {
        const int p_tail_base = p_begin + (total_k_steps - 1) * BK;
        #pragma unroll
        for (int rn = 0; rn < cute::size<0>(tBpB_full); ++rn) {
            #pragma unroll
            for (int rk = 0; rk < cute::size<1>(tBpB_full); ++rk) {
                int n_local = cute::get<0>(tBcB(cute::_0{}, rn, rk));
                int k_local = cute::get<1>(tBcB(cute::_0{}, rn, rk));
                bool n_ok = (n_base + n_local < D_out);
                tBpB_full(rn, rk) = n_ok;
                tBpB_tail(rn, rk) = n_ok && (p_tail_base + k_local < p_end);
            }
        }

        static_assert(M_REPS_A == 1, "Wgrad A G2R expects M_REPS_A == 1");
        const int a_m_local = cute::get<0>(tAcA(cute::_0{}, cute::_0{}, cute::_0{}));
        const int c_global = c_base + a_m_local;
        const bool c_valid = (c_global < D_in);
        int a_k_local[K_REPS_A];
        #pragma unroll
        for (int rk = 0; rk < K_REPS_A; ++rk) {
            a_k_local[rk] = cute::get<1>(tAcA(cute::_0{}, cute::_0{}, rk));
        }

        int cur_img = varlen_convolution::detail::binary_search_cu(cu_out, B, p_begin);
        int cur_out_start = cu_out[cur_img];
        int cur_img_end = cu_out[cur_img + 1];
        int cur_in_start = cu_seqlens[cur_img];
        int cur_H = grid_hw[cur_img * 2 + 0];
        int cur_W = grid_hw[cur_img * 2 + 1];
        int cur_Wo = hw_out[cur_img * 2 + 1];
        int cur_step_dy = BK / cur_Wo;
        int cur_step_dx = BK - cur_step_dy * cur_Wo;
        int cur_oy[K_REPS_A];
        int cur_ox[K_REPS_A];
        bool coord_synced = false;

        auto load_g2r = [&](int k_step) {
            const int p_base = p_begin + k_step * BK;

            // Load dy (B) via single 128-bit TiledCopy
            auto gB_step = cute::make_tensor(
                cute::make_gmem_ptr(dy_ptr + static_cast<int64_t>(p_base) * D_out + n_base),
                cute::make_layout(cute::Shape<cute::Int<BN>, cute::Int<BK>>{},
                                  cute::make_stride(cute::_1{}, static_cast<int64_t>(D_out))));
            auto tBgB = g2r_thr_copy_b.partition_S(gB_step);
            cute::clear(tBrB_g2r);
            if (k_step + 1 < total_k_steps) {
                cute::copy_if(g2r_tiled_copy_b, tBpB_full, tBgB, tBrB_g2r);
            } else {
                cute::copy_if(g2r_tiled_copy_b, tBpB_tail, tBgB, tBrB_g2r);
            }

            // Advance image metadata fast-path if p_base crossed image boundary
            if (p_base >= cur_img_end) {
                cur_img = varlen_convolution::detail::binary_search_cu(cu_out, B, p_base);
                cur_out_start = cu_out[cur_img];
                cur_img_end = cu_out[cur_img + 1];
                cur_in_start = cu_seqlens[cur_img];
                cur_H = grid_hw[cur_img * 2 + 0];
                cur_W = grid_hw[cur_img * 2 + 1];
                cur_Wo = hw_out[cur_img * 2 + 1];
                cur_step_dy = BK / cur_Wo;
                cur_step_dx = BK - cur_step_dy * cur_Wo;
                coord_synced = false;
            }
            const bool all_same_img = (p_base + BK <= cur_img_end);

            // Load x (A) per token row with O(1) incremental coordinates in the interior fast-path
            if (tid < ACTIVE_THREADS_A) {
                if (!c_valid) {
                    #pragma unroll
                    for (int rk = 0; rk < K_REPS_A; ++rk) {
                        tArA_u4[0][rk] = uint4{0, 0, 0, 0};
                    }
                } else if (all_same_img && (p_base + BK <= p_end)) {
                    if (!coord_synced) {
                        #pragma unroll
                        for (int rk = 0; rk < K_REPS_A; ++rk) {
                            const int local_p = p_base + a_k_local[rk] - cur_out_start;
                            cur_oy[rk] = local_p / cur_Wo;
                            cur_ox[rk] = local_p - cur_oy[rk] * cur_Wo;
                        }
                        coord_synced = true;
                    } else {
                        #pragma unroll
                        for (int rk = 0; rk < K_REPS_A; ++rk) {
                            cur_ox[rk] += cur_step_dx;
                            cur_oy[rk] += cur_step_dy;
                            if (cur_ox[rk] >= cur_Wo) {
                                cur_ox[rk] -= cur_Wo;
                                cur_oy[rk] += 1;
                            }
                        }
                    }

                    #pragma unroll
                    for (int rk = 0; rk < K_REPS_A; ++rk) {
                        const int iy = cur_oy[rk] * STRIDE + ky - PAD;
                        const int ix = cur_ox[rk] * STRIDE + kx - PAD;
                        if (iy >= 0 && iy < cur_H && ix >= 0 && ix < cur_W) {
                            const int64_t x_offset =
                                static_cast<int64_t>(cur_in_start + iy * cur_W + ix) * D_in + c_global;
                            tArA_u4[0][rk] = *reinterpret_cast<const uint4*>(x_ptr + x_offset);
                        } else {
                            tArA_u4[0][rk] = uint4{0, 0, 0, 0};
                        }
                    }
                } else {
                    coord_synced = false;
                    #pragma unroll
                    for (int rk = 0; rk < K_REPS_A; ++rk) {
                        const int p = p_base + a_k_local[rk];
                        bool row_valid = false;
                        int64_t x_offset = 0;
                        if (p < p_end) {
                            int t_in_start = cur_in_start;
                            int t_out_start = cur_out_start;
                            int t_H = cur_H;
                            int t_W = cur_W;
                            int t_Wo = cur_Wo;
                            if (!all_same_img && p >= cur_img_end) {
                                int img = varlen_convolution::detail::binary_search_cu(cu_out, B, p);
                                t_in_start = cu_seqlens[img];
                                t_out_start = cu_out[img];
                                t_H = grid_hw[img * 2 + 0];
                                t_W = grid_hw[img * 2 + 1];
                                t_Wo = hw_out[img * 2 + 1];
                            }
                            const int local_p = p - t_out_start;
                            const int oy = local_p / t_Wo;
                            const int ox = local_p - oy * t_Wo;
                            const int iy = oy * STRIDE + ky - PAD;
                            const int ix = ox * STRIDE + kx - PAD;
                            if (iy >= 0 && iy < t_H && ix >= 0 && ix < t_W) {
                                row_valid = true;
                                x_offset = static_cast<int64_t>(t_in_start + iy * t_W + ix) * D_in + c_global;
                            }
                        }

                        if (row_valid) {
                            tArA_u4[0][rk] = *reinterpret_cast<const uint4*>(x_ptr + x_offset);
                        } else {
                            tArA_u4[0][rk] = uint4{0, 0, 0, 0};
                        }
                    }
                }
            }
        };

        auto store_r2s = [&](auto write_stage_tag) {
            if (tid < ACTIVE_THREADS_A) {
                #pragma unroll
                for (int rm = 0; rm < M_REPS_A; ++rm) {
                    #pragma unroll
                    for (int rk = 0; rk < K_REPS_A; ++rk) {
                        varlen_convolution::detail::st_shared_u4(
                            &tXsA_w(cute::_0{}, rm, rk, write_stage_tag),
                            tArA_u4[rm][rk]);
                    }
                }
            }
            #pragma unroll
            for (int rn = 0; rn < cute::size<1>(tBrB_g2r); ++rn) {
                #pragma unroll
                for (int rk = 0; rk < cute::size<2>(tBrB_g2r); ++rk) {
                    varlen_convolution::detail::st_shared_u4(
                        &tXsB_w(cute::_0{}, rn, rk, write_stage_tag),
                        *reinterpret_cast<const uint4*>(&tBrB_g2r(cute::_0{}, rn, rk)));
                }
            }
        };

        auto compute_mma = [&](auto read_stage_tag) {
            cute::copy(s2r_tiled_copy_a, tXsA_r(cute::_, cute::_, cute::_, read_stage_tag), tCrA_copy_view);
            cute::copy(s2r_tiled_copy_b, tXsB_r(cute::_, cute::_, cute::_, read_stage_tag), tCrB_copy_view);
            #pragma unroll
            for (int k_blk = 0; k_blk < cute::size<2>(tCrA); ++k_blk) {
                cute::gemm(tiled_mma, tCrA(cute::_, cute::_, k_blk), tCrB(cute::_, cute::_, k_blk), tCrC);
            }
        };

        // 5. Prologue (stage 0)
        load_g2r(0);
        store_r2s(cute::_0{});
        __syncthreads();

        // 6. Mainloop (2-stage ping-pong unrolled by 2 for compile-time stage tags)
        for (int k_step = 0; k_step < total_k_steps; k_step += 2) {
            if (k_step + 1 < total_k_steps) {
                load_g2r(k_step + 1);
            }
            compute_mma(cute::_0{});
            if (k_step + 1 < total_k_steps) {
                store_r2s(cute::_1{});
                __syncthreads();

                if (k_step + 2 < total_k_steps) {
                    load_g2r(k_step + 2);
                }
                compute_mma(cute::_1{});
                if (k_step + 2 < total_k_steps) {
                    store_r2s(cute::_0{});
                    __syncthreads();
                }
            }
        }
    }

    // 7. Epilogue FP32 (tCrC -> sC_fp32 -> S2G uint4)
    __syncthreads();
    auto sC = cute::make_tensor(cute::make_smem_ptr(smem.sC), SmemLayoutC{});
    auto tCsC = thr_mma.partition_C(sC);
    cute::copy(tCrC, tCsC);
    __syncthreads();

    float* dw_slice = dw_partial_ptr +
        (static_cast<int64_t>(split_id) * K_SIZE * K_SIZE + tap) * D_in * D_out;
    auto mC = cute::make_tensor(
        cute::make_gmem_ptr(dw_slice),
        cute::make_layout(cute::make_shape(D_in, D_out),
                          cute::make_stride(static_cast<int64_t>(D_out), cute::_1{})));
    auto gC = cute::local_tile(
        mC, cute::Shape<cute::Int<BM>, cute::Int<BN>>{}, cute::make_coord(c_tile, n_tile));

    auto s2g_tiled_copy_c = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, float>{},
        cute::Layout<cute::Shape<cute::_8, cute::_16>, cute::Stride<cute::_16, cute::_1>>{},
        cute::Layout<cute::Shape<cute::_1, cute::_4>, cute::Stride<cute::_4, cute::_1>>{});
    auto s2g_thr_copy_c = s2g_tiled_copy_c.get_thread_slice(tid);

    auto tXsC = s2g_thr_copy_c.partition_S(sC);
    auto tXgC = s2g_thr_copy_c.partition_D(gC);
    auto cC = cute::make_identity_tensor(cute::Shape<cute::Int<BM>, cute::Int<BN>>{});
    auto tCcC = s2g_thr_copy_c.partition_S(cC);
    auto tCpC = cute::make_tensor<bool>(cute::make_shape(cute::size<1>(tXsC), cute::size<2>(tXsC)));

    #pragma unroll
    for (int rm = 0; rm < cute::size<0>(tCpC); ++rm) {
        #pragma unroll
        for (int rn = 0; rn < cute::size<1>(tCpC); ++rn) {
            int m_local = cute::get<0>(tCcC(cute::_0{}, rm, rn));
            int n_local = cute::get<1>(tCcC(cute::_0{}, rm, rn));
            tCpC(rm, rn) = (c_base + m_local < D_in) && (n_base + n_local < D_out);
        }
    }
    cute::copy_if(s2g_tiled_copy_c, tCpC, tXsC, tXgC);
}

template <int NUM_THREADS, int VEC_ELEMS>
__global__ void __launch_bounds__(NUM_THREADS) kernel_varlen_conv_wgrad_reduce(
    const float* __restrict__ dw_partial,  // (splits, K_total, D_out) fp32
    float* __restrict__ dw_out,            // (K_total, D_out) fp32
    int splits,                            // scalar
    int64_t total_elems) {                 // scalar (K_total * D_out)
    constexpr int TILE_ELEMS = NUM_THREADS * VEC_ELEMS;

    // 1. Setup coordinates and TiledCopy
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t tile_base = static_cast<int64_t>(blockIdx.x) * TILE_ELEMS;
    if (tile_base >= total_elems) {
        return;
    }
    const bool is_interior = (tile_base + TILE_ELEMS <= total_elems);

    auto tiled_copy = cute::make_tiled_copy(
        cute::Copy_Atom<cute::UniversalCopy<varlen_convolution::detail::CopyVec128>, float>{},
        cute::Layout<cute::Shape<cute::_1, cute::Int<NUM_THREADS>>,
                     cute::Stride<cute::Int<NUM_THREADS>, cute::_1>>{},
        cute::Layout<cute::Shape<cute::_1, cute::Int<VEC_ELEMS>>,
                     cute::Stride<cute::Int<VEC_ELEMS>, cute::_1>>{});
    auto thr_copy = tiled_copy.get_thread_slice(tid);

    using TileLayout = cute::Layout<cute::Shape<cute::_1, cute::Int<TILE_ELEMS>>,
                                    cute::Stride<cute::Int<TILE_ELEMS>, cute::_1>>;
    auto gOut = cute::make_tensor(cute::make_gmem_ptr(dw_out + tile_base), TileLayout{});
    auto tXgOut = thr_copy.partition_D(gOut);

    auto rAcc = cute::make_fragment_like(tXgOut);
    auto rStage = cute::make_fragment_like(tXgOut);
    cute::clear(rAcc);

    auto cTile = cute::make_identity_tensor(cute::Shape<cute::_1, cute::Int<TILE_ELEMS>>{});
    auto tXcTile = thr_copy.partition_S(cTile);
    auto tXpTile = cute::make_tensor<bool>(cute::make_shape(cute::size<1>(tXgOut), cute::size<2>(tXgOut)));
    #pragma unroll
    for (int i = 0; i < cute::size<1>(tXpTile); ++i) {
        int elem_local = cute::get<1>(tXcTile(cute::_0{}, cute::_0{}, i));
        tXpTile(cute::_0{}, i) = (tile_base + elem_local < total_elems);
    }

    // 2. Fixed-order deterministic FP32 reduction across splits
    if (is_interior) {
        for (int s = 0; s < splits; ++s) {
            auto gIn = cute::make_tensor(
                cute::make_gmem_ptr(dw_partial + static_cast<int64_t>(s) * total_elems + tile_base),
                TileLayout{});
            auto tXgIn = thr_copy.partition_S(gIn);
            cute::copy(tiled_copy, tXgIn, rStage);
            #pragma unroll
            for (int v = 0; v < VEC_ELEMS; ++v) {
                rAcc(v, cute::_0{}, cute::_0{}) += rStage(v, cute::_0{}, cute::_0{});
            }
        }
        cute::copy(tiled_copy, rAcc, tXgOut);
    } else {
        for (int s = 0; s < splits; ++s) {
            auto gIn = cute::make_tensor(
                cute::make_gmem_ptr(dw_partial + static_cast<int64_t>(s) * total_elems + tile_base),
                TileLayout{});
            auto tXgIn = thr_copy.partition_S(gIn);
            cute::clear(rStage);
            cute::copy_if(tiled_copy, tXpTile, tXgIn, rStage);
            #pragma unroll
            for (int v = 0; v < VEC_ELEMS; ++v) {
                rAcc(v, cute::_0{}, cute::_0{}) += rStage(v, cute::_0{}, cute::_0{});
            }
        }
        cute::copy_if(tiled_copy, tXpTile, rAcc, tXgOut);
    }
}

template <int K_SIZE, int STRIDE, int BM>
void launch_wgrad_splitk(
    const cutlass::half_t* x_ptr,
    const cutlass::half_t* dy_ptr,
    float* dw_partial_ptr,
    const int32_t* cu_seqlens,
    const int32_t* grid_hw,
    const int32_t* cu_out,
    const int32_t* hw_out,
    int B,
    int L_out,
    int D_in,
    int D_out,
    int splits,
    cudaStream_t stream) {
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int NUM_THREADS = 128;
    constexpr int NUM_STAGES = 2;

    const int c_tiles = static_cast<int>(varlen_convolution::detail::ceil_div(D_in, BM));
    const int n_tiles = static_cast<int>(varlen_convolution::detail::ceil_div(D_out, BN));
    const dim3 grid(K_SIZE * K_SIZE * c_tiles, n_tiles, splits);
    const dim3 block(NUM_THREADS);

    constexpr size_t smem_a = static_cast<size_t>(NUM_STAGES) * BM * BK * sizeof(cutlass::half_t);
    constexpr size_t smem_b = static_cast<size_t>(NUM_STAGES) * BN * BK * sizeof(cutlass::half_t);
    constexpr size_t smem_c = static_cast<size_t>(BM) * BN * sizeof(float);
    constexpr size_t smem_size = std::max(smem_a + smem_b, smem_c);

    kernel_varlen_conv_wgrad_splitk<K_SIZE, STRIDE, BM, BN, BK, NUM_THREADS, NUM_STAGES>
        <<<grid, block, smem_size, stream>>>(
            x_ptr, dy_ptr, dw_partial_ptr,
            cu_seqlens, grid_hw, cu_out, hw_out,
            B, L_out, D_in, D_out, splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace varlen_conv_wgrad_detail

// --- Host Functions ---

namespace varlen_convolution {

at::Tensor varlen_conv_wgrad_reduce(
    const at::Tensor& dw_partial) {
    const c10::cuda::CUDAGuard device_guard(dw_partial.device());

    TORCH_CHECK(dw_partial.is_cuda(), "dw_partial must be a CUDA tensor");
    TORCH_CHECK(dw_partial.scalar_type() == at::kFloat, "dw_partial must be float32");
    TORCH_CHECK(dw_partial.dim() == 3, "dw_partial must have 3 dimensions (splits, K_total, D_out)");
    TORCH_CHECK(dw_partial.is_contiguous(), "dw_partial must be contiguous");
    if (dw_partial.numel() > 0) {
        TORCH_CHECK(detail::is_aligned_16b(dw_partial.data_ptr()),
                    "dw_partial data pointer must be 16-byte aligned");
    }

    const int64_t splits = dw_partial.size(0);
    const int64_t k_total = dw_partial.size(1);
    const int64_t d_out = dw_partial.size(2);
    TORCH_CHECK(splits >= 1, "dw_partial splits dimension must be >= 1");

    const int64_t total_elems = k_total * d_out;
    if (total_elems == 0) {
        return at::empty({k_total, d_out}, dw_partial.options());
    }
    TORCH_CHECK(total_elems % 4 == 0,
                "dw_partial K_total * D_out must be divisible by 4 for 128-bit vectorization");

    at::Tensor dw_out = at::empty({k_total, d_out}, dw_partial.options());

    {
        constexpr int NUM_THREADS = 256;
        constexpr int VEC_ELEMS = 4;
        constexpr int TILE_ELEMS = NUM_THREADS * VEC_ELEMS;

        const dim3 grid(static_cast<unsigned int>(detail::ceil_div(total_elems, TILE_ELEMS)));
        const dim3 block(NUM_THREADS);
        const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

        varlen_conv_wgrad_detail::kernel_varlen_conv_wgrad_reduce<NUM_THREADS, VEC_ELEMS>
            <<<grid, block, 0, stream>>>(
                dw_partial.data_ptr<float>(),
                dw_out.data_ptr<float>(),
                static_cast<int>(splits),
                total_elems);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return dw_out;
}

at::Tensor varlen_conv_wgrad(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    int64_t k_size,
    int64_t stride,
    int64_t split_k) {
    const c10::cuda::CUDAGuard device_guard(x.device());

    detail::check_cuda_fp16_aligned(x, "x", 2);
    detail::check_cuda_fp16_aligned(dy, "dy", 2);
    detail::check_cuda_int32(cu_seqlens, "cu_seqlens", 1);
    detail::check_cuda_int32(grid_hw, "grid_hw", 2);
    detail::check_cuda_int32(cu_out, "cu_out", 1);
    detail::check_cuda_int32(hw_out, "hw_out", 2);

    TORCH_CHECK(dy.device() == x.device(), "dy must be on the same device as x");
    TORCH_CHECK(cu_seqlens.device() == x.device(), "cu_seqlens must be on the same device as x");
    TORCH_CHECK(grid_hw.device() == x.device(), "grid_hw must be on the same device as x");
    TORCH_CHECK(cu_out.device() == x.device(), "cu_out must be on the same device as x");
    TORCH_CHECK(hw_out.device() == x.device(), "hw_out must be on the same device as x");

    const int64_t B = grid_hw.size(0);
    TORCH_CHECK(cu_seqlens.size(0) == B + 1, "cu_seqlens must have length B + 1");
    TORCH_CHECK(grid_hw.size(1) == 2, "grid_hw must have shape (B, 2)");
    TORCH_CHECK(cu_out.size(0) == B + 1, "cu_out must have length B + 1");
    TORCH_CHECK(hw_out.size(0) == B && hw_out.size(1) == 2, "hw_out must have shape (B, 2)");

    const int64_t in_len = x.size(0);
    const int64_t D_in = x.size(1);
    const int64_t out_len = dy.size(0);
    const int64_t D_out = dy.size(1);

    TORCH_CHECK(D_in > 0 && D_in % 16 == 0, "D_in must be positive and divisible by 16");
    TORCH_CHECK(D_out > 0 && D_out % 16 == 0, "D_out must be positive and divisible by 16");
    TORCH_CHECK(stride == 1 || stride == 2, "stride must be 1 or 2");
    if (stride == 1) {
        TORCH_CHECK(k_size == 3 || k_size == 5 || k_size == 7,
                    "For stride=1, k_size must be 3, 5, or 7");
    } else {
        TORCH_CHECK(k_size == 3, "For stride=2, k_size must be 3");
    }
    TORCH_CHECK(split_k >= 0, "split_k must be >= 0");

    const int64_t k_total = k_size * k_size * D_in;
    if (B == 0 || in_len == 0 || out_len == 0) {
        return at::zeros({k_total, D_out}, x.options().dtype(at::kFloat));
    }

    int64_t splits = 1;
    if (split_k > 0) {
        splits = std::min<int64_t>(std::max<int64_t>(split_k, 1), 8);
    } else if (out_len >= 128) {
        splits = std::clamp<int64_t>(out_len / 512, 1, 8);
    }

    const bool use_bm64 = (D_in >= 48);
    at::Tensor workspace_or_out = (splits == 1)
        ? at::empty({k_total, D_out}, x.options().dtype(at::kFloat))
        : at::empty({splits, k_total, D_out}, x.options().dtype(at::kFloat));

    {
        const auto* x_ptr = reinterpret_cast<const cutlass::half_t*>(x.data_ptr());
        const auto* dy_ptr = reinterpret_cast<const cutlass::half_t*>(dy.data_ptr());
        float* out_ptr = workspace_or_out.data_ptr<float>();
        const int32_t* cu_seqlens_ptr = cu_seqlens.data_ptr<int32_t>();
        const int32_t* grid_hw_ptr = grid_hw.data_ptr<int32_t>();
        const int32_t* cu_out_ptr = cu_out.data_ptr<int32_t>();
        const int32_t* hw_out_ptr = hw_out.data_ptr<int32_t>();
        const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

        auto dispatch_bm = [&](auto k_tag, auto s_tag) {
            constexpr int K_SZ = decltype(k_tag)::value;
            constexpr int STR = decltype(s_tag)::value;
            if (use_bm64) {
                varlen_conv_wgrad_detail::launch_wgrad_splitk<K_SZ, STR, 64>(
                    x_ptr, dy_ptr, out_ptr,
                    cu_seqlens_ptr, grid_hw_ptr, cu_out_ptr, hw_out_ptr,
                    static_cast<int>(B), static_cast<int>(out_len),
                    static_cast<int>(D_in), static_cast<int>(D_out),
                    static_cast<int>(splits), stream);
            } else {
                varlen_conv_wgrad_detail::launch_wgrad_splitk<K_SZ, STR, 16>(
                    x_ptr, dy_ptr, out_ptr,
                    cu_seqlens_ptr, grid_hw_ptr, cu_out_ptr, hw_out_ptr,
                    static_cast<int>(B), static_cast<int>(out_len),
                    static_cast<int>(D_in), static_cast<int>(D_out),
                    static_cast<int>(splits), stream);
            }
        };

        if (stride == 1) {
            if (k_size == 3) {
                dispatch_bm(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
            } else if (k_size == 5) {
                dispatch_bm(std::integral_constant<int, 5>{}, std::integral_constant<int, 1>{});
            } else {
                dispatch_bm(std::integral_constant<int, 7>{}, std::integral_constant<int, 1>{});
            }
        } else {
            dispatch_bm(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
        }
    }

    if (splits == 1) {
        return workspace_or_out;
    }

    at::Tensor dw = varlen_conv_wgrad_reduce(workspace_or_out);
    workspace_or_out.reset();
    return dw;
}

} // namespace varlen_convolution
