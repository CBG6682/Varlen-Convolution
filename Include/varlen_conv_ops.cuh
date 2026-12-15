#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>

namespace varlen_convolution {

// Computes output spatial shapes, cumulative sequence lengths, and tile schedules.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> varlen_conv_meta(
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    int64_t stride,
    int64_t tile_mode);

// Executes forward dense 2D varlen convolution (K1: s=1, k=3/5/7; K2: s=2, k=3).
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
    int64_t stem_bk_mode);

// Executes backward input-gradient (dgrad) for s=1 (K1) and s=2 (4-parity K2).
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
    int64_t tile_mode);

// Executes backward weight-gradient (wgrad) with deterministic Split-K reduction.
at::Tensor varlen_conv_wgrad(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    int64_t k_size,
    int64_t stride,
    int64_t split_k);

// Deterministically reduces Split-K partial FP32 weight gradients into final FP32 dw.
at::Tensor varlen_conv_wgrad_reduce(
    const at::Tensor& dw_partial);

} // namespace varlen_convolution
