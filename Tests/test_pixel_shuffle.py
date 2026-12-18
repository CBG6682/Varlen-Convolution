"""Comprehensive correctness, edge-case, VRAM, and compile tests for K4 (VarlenPixelShuffle)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import pytest
import torch
import torch.nn as nn

import varlen_convolution
from varlen_convolution import (
    VarlenConv2d,
    VarlenPixelShuffle,
    build_pixel_shuffle_meta,
    icnr_init_,
    images_to_varlen_patches,
    varlen_patches_to_images,
    varlen_pixel_shuffle,
    varlen_pixel_unshuffle,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for K4 tests")


def _make_varlen_metadata(
    hw_list: List[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build cu_seqlens (B+1,), grid_hw (B, 2), and total token count."""
    if len(hw_list) == 0:
        return (
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.empty((0, 2), dtype=torch.int32, device=device),
            0,
        )
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)
    return cu_seqlens, grid_hw, cu[-1]


def _ref_pixel_shuffle_direct(
    x: torch.Tensor,
    hw_list: List[Tuple[int, int]],
    r: int,
    target_hw: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
    """Direct per-image (r, r, C) reference implementation in FP16."""
    if len(hw_list) == 0:
        c = x.shape[1] // (r * r)
        return torch.empty((0, c), dtype=x.dtype, device=x.device), []

    c = x.shape[1] // (r * r)
    outs: List[torch.Tensor] = []
    out_hws: List[Tuple[int, int]] = []
    offset = 0
    for idx, (h_in, w_in) in enumerate(hw_list):
        n_tok = h_in * w_in
        xi = x[offset : offset + n_tok].view(h_in, w_in, r, r, c)
        # (H_in, W_in, r, r, C) -> (H_in, r, W_in, r, C) -> (r*H_in, r*W_in, C)
        yi = xi.permute(0, 2, 1, 3, 4).contiguous().view(r * h_in, r * w_in, c)
        if target_hw is not None:
            ht, wt = target_hw[idx]
            yi = yi[:ht, :wt, :].contiguous()
        else:
            ht, wt = r * h_in, r * w_in
        outs.append(yi.view(ht * wt, c))
        out_hws.append((ht, wt))
        offset += n_tok
    return torch.cat(outs, dim=0), out_hws


def _ref_pixel_shuffle_torch_nn(
    x: torch.Tensor,
    hw_list: List[Tuple[int, int]],
    r: int,
    target_hw: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """Cross-check reference using torch.nn.PixelShuffle(r) via (r*r, C) <-> (C, r*r) permute."""
    if len(hw_list) == 0:
        c = x.shape[1] // (r * r)
        return torch.empty((0, c), dtype=x.dtype, device=x.device)

    c = x.shape[1] // (r * r)
    ps = nn.PixelShuffle(r)
    outs: List[torch.Tensor] = []
    offset = 0
    for idx, (h_in, w_in) in enumerate(hw_list):
        n_tok = h_in * w_in
        # Convert (N, r*r*C) with (r, r, C) order -> (1, C*r*r, H_in, W_in) for nn.PixelShuffle.
        xi = x[offset : offset + n_tok].view(h_in, w_in, r * r, c)
        xi_nchw = xi.permute(3, 2, 0, 1).contiguous().view(1, c * r * r, h_in, w_in)
        yi_nchw = ps(xi_nchw).squeeze(0)  # (C, r*H_in, r*W_in)
        if target_hw is not None:
            ht, wt = target_hw[idx]
            yi_nchw = yi_nchw[:, :ht, :wt]
        else:
            ht, wt = r * h_in, r * w_in
        yi = yi_nchw.permute(1, 2, 0).contiguous().view(ht * wt, c)
        outs.append(yi)
        offset += n_tok
    return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# 1. Core Bit-Exact Correctness (Modes, r, C, Shapes, Autograd, Unshuffle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("r", [2, 3, 4])
@pytest.mark.parametrize("c", [16, 32, 48, 64, 96, 128])
def test_forward_backward_bit_exact_grid_sweep(mode: int, r: int, c: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(42 + mode * 100 + r * 10 + c)
    hw_list = [(1, 1), (1, 7), (2, 5), (7, 3), (16, 16)]
    cu, grid_hw, n_in = _make_varlen_metadata(hw_list, device)

    x_ref = torch.randn((n_in, r * r * c), dtype=torch.float16, device=device, requires_grad=True)
    x_cus = x_ref.detach().clone().requires_grad_(True)

    y_direct, out_hws = _ref_pixel_shuffle_direct(x_ref, hw_list, r)
    y_torch_nn = _ref_pixel_shuffle_torch_nn(x_ref.detach(), hw_list, r)
    assert torch.equal(y_direct, y_torch_nn)

    y_cus, cu_out, hw_out = varlen_pixel_shuffle(x_cus, cu, grid_hw, upscale_factor=r, mode=mode)
    assert torch.equal(y_cus, y_direct), f"Forward mismatch for mode={mode}, r={r}, c={c}"
    assert hw_out.tolist() == [list(hw) for hw in out_hws]

    dy = torch.randn_like(y_direct)
    y_direct.backward(dy)
    y_cus.backward(dy)
    assert x_cus.grad is not None and x_ref.grad is not None
    assert torch.equal(x_cus.grad, x_ref.grad), f"Backward mismatch for mode={mode}, r={r}, c={c}"

    dx_unshuffle = varlen_pixel_unshuffle(dy, cu, grid_hw, upscale_factor=r, mode=mode)
    assert torch.equal(dx_unshuffle, x_ref.grad)


@pytest.mark.parametrize("mode", [0, 1])
def test_mixed_extreme_aspect_and_single_image(mode: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(7)
    r, c = 2, 48

    # B = 1 single image
    cu1, hw1, n1 = _make_varlen_metadata([(1, 1)], device)
    x1 = torch.randn((n1, r * r * c), dtype=torch.float16, device=device)
    y1, _, _ = varlen_pixel_shuffle(x1, cu1, hw1, upscale_factor=r, mode=mode)
    y1_ref, _ = _ref_pixel_shuffle_direct(x1, [(1, 1)], r)
    assert torch.equal(y1, y1_ref)

    # Mixed 1x1, 64x64, 1x7, 2x5
    hw_mix = [(1, 1), (64, 64), (1, 7), (2, 5)]
    cu_m, hw_m, nm = _make_varlen_metadata(hw_mix, device)
    xm = torch.randn((nm, r * r * c), dtype=torch.float16, device=device, requires_grad=True)
    xm_ref = xm.detach().clone().requires_grad_(True)

    ym, _, _ = varlen_pixel_shuffle(xm, cu_m, hw_m, upscale_factor=r, mode=mode)
    ym_ref, _ = _ref_pixel_shuffle_direct(xm_ref, hw_mix, r)
    assert torch.equal(ym, ym_ref)

    dy = torch.randn_like(ym)
    ym.backward(dy)
    ym_ref.backward(dy)
    assert torch.equal(xm.grad, xm_ref.grad)


def test_empty_batch_b0() -> None:
    device = torch.device("cuda")
    r, c = 2, 32
    cu, grid_hw, n_in = _make_varlen_metadata([], device)
    x = torch.empty((n_in, r * r * c), dtype=torch.float16, device=device, requires_grad=True)

    for mode in (0, 1):
        y, cu_out, hw_out = varlen_pixel_shuffle(x, cu, grid_hw, upscale_factor=r, mode=mode)
        assert y.shape == (0, c)
        assert cu_out.tolist() == [0]
        assert hw_out.shape == (0, 2)
        y.sum().backward()
        assert x.grad is not None and x.grad.shape == (0, r * r * c)
        x.grad = None


# ---------------------------------------------------------------------------
# 2. target_hw Cropping & Zero-Gradient at Cropped Sub-Pixels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("r", [2, 3, 4])
def test_target_hw_cropping_and_zero_grad(mode: int, r: int) -> None:
    device = torch.device("cuda")
    torch.manual_seed(123 + mode + r)
    c = 32
    # Mix: crop H only, crop W only, crop both, and uncropped in same batch.
    hw_list = [(4, 5), (3, 4), (5, 3), (4, 4)]
    tgt_list = [
        (r * 4 - 1, r * 5),      # odd H crop
        (r * 3, r * 4 - 1),      # odd W crop
        (r * 5 - 1, r * 3 - 1),  # both cropped
        (r * 4, r * 4),          # uncropped
    ]
    cu, grid_hw, n_in = _make_varlen_metadata(hw_list, device)
    target_hw = torch.tensor(tgt_list, dtype=torch.int32, device=device)

    x_ref = torch.randn((n_in, r * r * c), dtype=torch.float16, device=device, requires_grad=True)
    x_cus = x_ref.detach().clone().requires_grad_(True)

    y_ref, _ = _ref_pixel_shuffle_direct(x_ref, hw_list, r, tgt_list)
    y_nn = _ref_pixel_shuffle_torch_nn(x_ref.detach(), hw_list, r, tgt_list)
    assert torch.equal(y_ref, y_nn)

    y_cus, cu_out, hw_out = varlen_pixel_shuffle(
        x_cus, cu, grid_hw, upscale_factor=r, target_hw=target_hw, mode=mode
    )
    assert torch.equal(y_cus, y_ref)
    assert hw_out.tolist() == [list(t) for t in tgt_list]

    # Use non-zero gradient everywhere in dy to verify cropped sub-pixels get exact 0.0.
    dy = torch.ones_like(y_cus) * 3.5
    y_ref.backward(dy)
    y_cus.backward(dy)
    assert torch.equal(x_cus.grad, x_ref.grad)

    # Explicitly verify cropped boundary sub-pixels in image 2 (both H and W cropped) are 0.0.
    h2, w2 = hw_list[2]
    ht2, wt2 = tgt_list[2]
    off2 = cu[2].item()
    grad_img2 = x_cus.grad[off2 : off2 + h2 * w2].view(h2, w2, r, r, c)
    # Last row (y_in = h2 - 1, ry = r - 1) has r*y_in + ry == r*h2 - 1 >= ht2.
    assert torch.all(grad_img2[h2 - 1, :, r - 1, :, :] == 0.0)
    # Last col (x_in = w2 - 1, rx = r - 1) has r*x_in + rx == r*w2 - 1 >= wt2.
    assert torch.all(grad_img2[:, w2 - 1, :, r - 1, :] == 0.0)


# ---------------------------------------------------------------------------
# 3. Batch Isolation (No Cross-Batch Leakage)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [0, 1])
def test_batch_isolation_marker_sentinel(mode: int) -> None:
    device = torch.device("cuda")
    r, c = 2, 16
    hw_list = [(3, 4), (5, 2), (2, 3)]
    cu, grid_hw, n_in = _make_varlen_metadata(hw_list, device)
    target_hw = torch.tensor([[5, 7], [10, 4], [3, 5]], dtype=torch.int32, device=device)

    x = torch.zeros((n_in, r * r * c), dtype=torch.float16, device=device)
    # Fill each image with a distinct marker value; leave image 1 as 0.0 sentinel.
    x[cu[0] : cu[1]] = 1.25
    x[cu[1] : cu[2]] = 0.0
    x[cu[2] : cu[3]] = -2.5

    y, cu_out, _ = varlen_pixel_shuffle(x, cu, grid_hw, upscale_factor=r, target_hw=target_hw, mode=mode)
    assert torch.all(y[cu_out[0] : cu_out[1]] == 1.25)
    assert torch.all(y[cu_out[1] : cu_out[2]] == 0.0)
    assert torch.all(y[cu_out[2] : cu_out[3]] == -2.5)

    dy = torch.zeros_like(y)
    dy[cu_out[0] : cu_out[1]] = 7.0
    dy[cu_out[2] : cu_out[3]] = -4.0
    dx = varlen_pixel_unshuffle(dy, cu, grid_hw, upscale_factor=r, target_hw=target_hw, mode=mode)
    assert torch.all(dx[cu[1] : cu[2]] == 0.0)


# ---------------------------------------------------------------------------
# 4. ESPCN Pipeline, ICNR Init, and RGB <-> Patch Round-Trip
# ---------------------------------------------------------------------------


def test_espcn_icnr_init_and_patch_roundtrip() -> None:
    device = torch.device("cuda")
    torch.manual_seed(99)
    r, c = 2, 48

    conv = VarlenConv2d(c, r * r * c, kernel_size=3, stride=1, bias=False).to(device=device, dtype=torch.float16)
    icnr_init_(conv, upscale_factor=r)
    ps = VarlenPixelShuffle(upscale_factor=r)

    # Create 2 variable-size RGB images and pack to C=48 patches.
    img0 = torch.randn((3, 13, 19), dtype=torch.float16, device=device)
    img1 = torch.randn((3, 8, 12), dtype=torch.float16, device=device)
    x_pack, cu, grid_hw, orig_hw = images_to_varlen_patches([img0, img1], patch_size=4, pad_mode="zero")
    assert x_pack.shape[1] == 48

    # Verify round-trip RGB <-> Patches is exact.
    rec_imgs = varlen_patches_to_images(x_pack, cu, grid_hw, patch_size=4, orig_hw=orig_hw)
    assert torch.equal(rec_imgs[0], img0)
    assert torch.equal(rec_imgs[1], img1)

    # ESPCN forward: at init, ICNR guarantees all r*r sub-pixels per input pixel are identical.
    feat, cu_c, hw_c = conv(x_pack, cu, grid_hw)
    y, cu_y, hw_y = ps(feat, cu_c, hw_c)

    for b in range(2):
        h_in, w_in = hw_c[b].tolist()
        yb = y[cu_y[b] : cu_y[b + 1]].view(h_in, r, w_in, r, c)
        base_sub = yb[:, 0, :, 0, :]
        for ry in range(r):
            for rx in range(r):
                assert torch.equal(yb[:, ry, :, rx, :], base_sub)

    # Backward through ESPCN chain produces finite gradients.
    y.sum().backward()
    assert conv.weight.grad is not None
    assert torch.isfinite(conv.weight.grad).all()


# ---------------------------------------------------------------------------
# 5. Error Validation
# ---------------------------------------------------------------------------


def test_validation_errors() -> None:
    device = torch.device("cuda")
    cu, grid_hw, n_in = _make_varlen_metadata([(4, 4)], device)

    # D_in not divisible by r^2
    x_bad_r = torch.empty((n_in, 32), dtype=torch.float16, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        varlen_pixel_shuffle(x_bad_r, cu, grid_hw, upscale_factor=3)

    # C not divisible by 16 (r=2, D_in=4*8=32 -> C=8)
    x_bad_c = torch.empty((n_in, 32), dtype=torch.float16, device=device)
    with pytest.raises((RuntimeError, ValueError)):
        varlen_pixel_shuffle(x_bad_c, cu, grid_hw, upscale_factor=2)

    # target_hw > r * grid_hw
    x_ok = torch.empty((n_in, 4 * 16), dtype=torch.float16, device=device)
    bad_tgt = torch.tensor([[9, 8]], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        varlen_pixel_shuffle(x_ok, cu, grid_hw, upscale_factor=2, target_hw=bad_tgt)

    # Mismatched cu_seqlens vs grid_hw
    bad_cu = torch.tensor([0, 15], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        varlen_pixel_shuffle(x_ok, bad_cu, grid_hw, upscale_factor=2)

    # Non-contiguous and wrong dtype at raw op level
    x_non_contig = torch.empty((n_in, 64 * 2), dtype=torch.float16, device=device)[:, ::2]
    meta = build_pixel_shuffle_meta(cu, grid_hw, upscale_factor=2)
    with pytest.raises(RuntimeError):
        torch.ops.varlen_convolution.pixel_shuffle_fwd(
            x_non_contig, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, meta.out_len, 2, False, 0
        )

    x_fp32 = torch.empty((n_in, 64), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops.varlen_convolution.pixel_shuffle_fwd(
            x_fp32, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, meta.out_len, 2, False, 0
        )


# ---------------------------------------------------------------------------
# 6. Zero Activation VRAM Peak Check
# ---------------------------------------------------------------------------


def test_zero_activation_vram_peak() -> None:
    device = torch.device("cuda")
    r, c = 2, 64
    cu, grid_hw, n_in = _make_varlen_metadata([(64, 64), (32, 32)], device)
    meta = build_pixel_shuffle_meta(cu, grid_hw, upscale_factor=r)

    x = torch.randn((n_in, r * r * c), dtype=torch.float16, device=device, requires_grad=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before_fwd = torch.cuda.memory_allocated(device)

    y, _, _ = varlen_pixel_shuffle(x, cu, grid_hw, upscale_factor=r, meta=meta)
    torch.cuda.synchronize()
    peak_fwd = torch.cuda.max_memory_allocated(device) - mem_before_fwd
    expected_y_bytes = y.numel() * y.element_size()
    # Allow tiny allocator rounding (< 64 KB), no extra x copy or workspace.
    assert peak_fwd <= expected_y_bytes + 65536

    dy = torch.randn_like(y)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    mem_before_bwd = torch.cuda.memory_allocated(device)

    y.backward(dy)
    torch.cuda.synchronize()
    peak_bwd = torch.cuda.max_memory_allocated(device) - mem_before_bwd
    expected_dx_bytes = x.numel() * x.element_size()
    assert peak_bwd <= expected_dx_bytes + 65536


# ---------------------------------------------------------------------------
# 7. MetaTensor & torch.compile Compatibility
# ---------------------------------------------------------------------------


def test_meta_tensor_and_torch_compile() -> None:
    # MetaTensor fake op check
    cu_m = torch.empty((3,), dtype=torch.int32, device="meta")
    hw_m = torch.empty((2, 2), dtype=torch.int32, device="meta")
    cu_out_m, hw_out_m, sum_m = torch.ops.varlen_convolution.pixel_shuffle_meta(cu_m, hw_m, None, 2)
    assert cu_out_m.shape == (3,) and cu_out_m.is_meta
    assert hw_out_m.shape == (2, 2) and hw_out_m.is_meta
    assert sum_m.shape == (4,) and sum_m.device.type == "cpu"

    x_m = torch.empty((20, 4 * 32), dtype=torch.float16, device="meta")
    y_m = torch.ops.varlen_convolution.pixel_shuffle_fwd(x_m, cu_m, hw_m, cu_out_m, hw_out_m, 80, 2, False, 0)
    assert y_m.shape == (80, 32) and y_m.is_meta

    dx_m = torch.ops.varlen_convolution.pixel_shuffle_bwd(y_m, cu_m, hw_m, cu_out_m, hw_out_m, 20, 2, False, 0)
    assert dx_m.shape == (20, 4 * 32) and dx_m.is_meta

    # torch.compile smoke test on CUDA
    device = torch.device("cuda")
    cu, grid_hw, n_in = _make_varlen_metadata([(4, 4), (2, 6)], device)
    meta = build_pixel_shuffle_meta(cu, grid_hw, upscale_factor=2)
    x = torch.randn((n_in, 4 * 32), dtype=torch.float16, device=device)

    def _fn(inp: torch.Tensor) -> torch.Tensor:
        return torch.ops.varlen_convolution.pixel_shuffle_fwd(
            inp, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, meta.out_len, 2, False, 0
        )

    compiled_fn = torch.compile(_fn, fullgraph=True)
    y_comp = compiled_fn(x)
    y_eager = _fn(x)
    assert torch.equal(y_comp, y_eager)
