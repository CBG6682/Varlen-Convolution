#pragma once

#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <tuple>

namespace varlen_convolution {

std::tuple<at::Tensor, at::Tensor, at::Tensor> varlen_pixel_shuffle_meta(
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const c10::optional<at::Tensor>& target_hw,
    int64_t upscale_factor);

at::Tensor varlen_pixel_shuffle_fwd(
    const at::Tensor& x,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    int64_t out_len,
    int64_t upscale_factor,
    bool has_target_hw,
    int64_t mode);

at::Tensor varlen_pixel_shuffle_bwd(
    const at::Tensor& dy,
    const at::Tensor& cu_seqlens,
    const at::Tensor& grid_hw,
    const at::Tensor& cu_out,
    const at::Tensor& hw_out,
    int64_t in_len,
    int64_t upscale_factor,
    bool has_target_hw,
    int64_t mode);

} // namespace varlen_convolution
