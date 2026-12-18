#include "varlen_conv_ops.cuh"
#include "varlen_pixel_shuffle_ops.cuh"

#include <torch/extension.h>

// Registers custom operators in the varlen_convolution namespace.
TORCH_LIBRARY(varlen_convolution, m) {
    m.def(
        "meta(Tensor cu_seqlens, Tensor grid_hw, int stride, int tile_mode) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "fwd(Tensor x, Tensor weight, Tensor cu_seqlens, Tensor grid_hw, "
        "Tensor cu_out, Tensor hw_out, Tensor cu_tiles_fwd, "
        "int out_len, int num_tiles_fwd, int k_size, int stride, "
        "int tile_mode, int k_order, int stem_bk_mode) -> Tensor");
    m.def(
        "dgrad(Tensor dy, Tensor weight, Tensor cu_seqlens, Tensor grid_hw, "
        "Tensor cu_out, Tensor hw_out, Tensor cu_tiles_fwd, Tensor cu_tiles_dgrad_parity, "
        "int in_len, int num_tiles_fwd, int num_tiles_p00, int num_tiles_p01, "
        "int num_tiles_p10, int num_tiles_p11, int k_size, int stride, int tile_mode) -> Tensor");
    m.def(
        "wgrad(Tensor x, Tensor dy, Tensor cu_seqlens, Tensor grid_hw, "
        "Tensor cu_out, Tensor hw_out, int k_size, int stride, int split_k) -> Tensor");
    m.def(
        "wgrad_reduce(Tensor dw_partial) -> Tensor");
    m.def(
        "pixel_shuffle_meta(Tensor cu_seqlens, Tensor grid_hw, Tensor? target_hw, int upscale_factor) "
        "-> (Tensor, Tensor, Tensor)");
    m.def(
        "pixel_shuffle_fwd(Tensor x, Tensor cu_seqlens, Tensor grid_hw, Tensor cu_out, Tensor hw_out, "
        "int out_len, int upscale_factor, bool has_target_hw, int mode) -> Tensor");
    m.def(
        "pixel_shuffle_bwd(Tensor dy, Tensor cu_seqlens, Tensor grid_hw, Tensor cu_out, Tensor hw_out, "
        "int in_len, int upscale_factor, bool has_target_hw, int mode) -> Tensor");
}

// Binds CUDA implementations for all varlen_convolution custom ops.
TORCH_LIBRARY_IMPL(varlen_convolution, CUDA, m) {
    m.impl("meta", &varlen_convolution::varlen_conv_meta);
    m.impl("fwd", &varlen_convolution::varlen_conv_fwd);
    m.impl("dgrad", &varlen_convolution::varlen_conv_dgrad);
    m.impl("wgrad", &varlen_convolution::varlen_conv_wgrad);
    m.impl("wgrad_reduce", &varlen_convolution::varlen_conv_wgrad_reduce);
    m.impl("pixel_shuffle_meta", &varlen_convolution::varlen_pixel_shuffle_meta);
    m.impl("pixel_shuffle_fwd", &varlen_convolution::varlen_pixel_shuffle_fwd);
    m.impl("pixel_shuffle_bwd", &varlen_convolution::varlen_pixel_shuffle_bwd);
}

// Initializes the Python C-extension module _C.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
}
