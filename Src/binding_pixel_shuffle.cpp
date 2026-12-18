#include "varlen_pixel_shuffle_ops.cuh"

#include <torch/extension.h>

// Registers K4 pixel shuffle custom operators in the varlen_convolution namespace.
TORCH_LIBRARY_FRAGMENT(varlen_convolution, m) {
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

// Binds CUDA implementations for K4 pixel shuffle custom ops.
TORCH_LIBRARY_IMPL(varlen_convolution, CUDA, m) {
    m.impl("pixel_shuffle_meta", &varlen_convolution::varlen_pixel_shuffle_meta);
    m.impl("pixel_shuffle_fwd", &varlen_convolution::varlen_pixel_shuffle_fwd);
    m.impl("pixel_shuffle_bwd", &varlen_convolution::varlen_pixel_shuffle_bwd);
}

// Initializes the Python C-extension module _C_pixel_shuffle.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
}
