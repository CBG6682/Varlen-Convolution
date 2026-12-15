import math
from typing import List, Sequence, Tuple

import pytest
import torch
import torch.nn.functional as F

import varlen_convolution
from varlen_convolution import (
    PatchEmbed,
    VarlenConv2d,
    build_meta,
    varlen_conv2d,
    weight_from_torch,
    weight_to_torch,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device is required to execute varlen_convolution kernels.",
)


# ---------------------------------------------------------------------------
# Reference & Fixture Helpers
# ---------------------------------------------------------------------------


def make_varlen_batch(
    hw_list: Sequence[Tuple[int, int]],
    d_in: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    seed: int = 42,
    scale: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed varlen input x, cu_seqlens, and grid_hw from a list of (H, W)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lengths = [h * w for h, w in hw_list]
    total_l = sum(lengths)

    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)

    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    if len(hw_list) == 0:
        grid_hw = torch.empty((0, 2), dtype=torch.int32, device=device)
    else:
        grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)

    x_cpu = torch.randn((total_l, d_in), generator=gen, dtype=torch.float32) * scale
    x = x_cpu.to(device=device, dtype=dtype)
    return x, cu_seqlens, grid_hw


def make_weight(
    k_size: int,
    d_in: int,
    d_out: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    seed: int = 123,
) -> torch.Tensor:
    """Build Kaiming-scaled packed convolution weight (k*k*d_in, d_out)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fan_in = k_size * k_size * d_in
    std = 1.0 / math.sqrt(fan_in)
    w_cpu = torch.randn((fan_in, d_out), generator=gen, dtype=torch.float32) * std
    return w_cpu.to(device=device, dtype=dtype)


def ref_varlen_conv2d_fwd(
    x: torch.Tensor,
    weight_flat: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    k_size: int,
    stride: int,
) -> torch.Tensor:
    """FP32 per-image F.conv2d forward reference."""
    d_in = x.shape[1]
    d_out = weight_flat.shape[1]
    pad = k_size // 2
    w_oihw = weight_to_torch(weight_flat.float(), k_size, d_in, d_out)

    cu = cu_seqlens.tolist()
    hw = grid_hw.tolist()
    outs: List[torch.Tensor] = []

    # Disable cuDNN locally so PyTorch uses exact ATen im2col + cuBLAS SGEMM,
    # avoiding cuDNN Winograd 5x5 numerical drift in FP32 reference.
    with torch.backends.cudnn.flags(enabled=False, benchmark=False, deterministic=True, allow_tf32=False):
        for i, (h, w) in enumerate(hw):
            start, end = cu[i], cu[i + 1]
            if h == 0 or w == 0:
                continue
            x_img = x[start:end].float().view(1, h, w, d_in).permute(0, 3, 1, 2).contiguous()
            y_img = F.conv2d(x_img, w_oihw, bias=None, stride=stride, padding=pad)
            ho, wo = y_img.shape[2], y_img.shape[3]
            outs.append(y_img.permute(0, 2, 3, 1).reshape(ho * wo, d_out))

    if not outs:
        return torch.empty((0, d_out), dtype=torch.float32, device=x.device)
    return torch.cat(outs, dim=0)


def ref_varlen_conv2d_bwd(
    x: torch.Tensor,
    weight_flat: torch.Tensor,
    dy: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    k_size: int,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FP32 per-image F.conv2d backward reference returning (dx_ref, dw_ref)."""
    d_in = x.shape[1]
    d_out = weight_flat.shape[1]
    pad = k_size // 2

    w_oihw = weight_to_torch(weight_flat.float(), k_size, d_in, d_out).detach().requires_grad_(True)
    cu = cu_seqlens.tolist()
    hw = grid_hw.tolist()

    dx_parts: List[torch.Tensor] = []
    dw_accum = torch.zeros_like(w_oihw)
    dy_offset = 0

    # Disable cuDNN locally so dgrad/wgrad reference also avoids Winograd 5x5 drift.
    with torch.backends.cudnn.flags(enabled=False, benchmark=False, deterministic=True, allow_tf32=False):
        for i, (h, w) in enumerate(hw):
            start, end = cu[i], cu[i + 1]
            if h == 0 or w == 0:
                continue
            x_img = (
                x[start:end]
                .float()
                .view(1, h, w, d_in)
                .permute(0, 3, 1, 2)
                .contiguous()
                .detach()
                .requires_grad_(True)
            )
            y_img = F.conv2d(x_img, w_oihw, bias=None, stride=stride, padding=pad)
            ho, wo = y_img.shape[2], y_img.shape[3]
            out_tokens = ho * wo
            dy_img = (
                dy[dy_offset : dy_offset + out_tokens]
                .float()
                .view(1, ho, wo, d_out)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            dy_offset += out_tokens

            grad_x_img, grad_w_img = torch.autograd.grad(y_img, (x_img, w_oihw), dy_img)
            dx_parts.append(grad_x_img.permute(0, 2, 3, 1).reshape(h * w, d_in))
            dw_accum = dw_accum + grad_w_img

    if dx_parts:
        dx_ref = torch.cat(dx_parts, dim=0)
    else:
        dx_ref = torch.empty((0, d_in), dtype=torch.float32, device=x.device)

    dw_ref = weight_from_torch(dw_accum)
    return dx_ref, dw_ref


def run_fwd_bwd_check(
    hw_list: Sequence[Tuple[int, int]],
    k_size: int,
    stride: int,
    d_in: int,
    d_out: int,
    tile_mode: int = 0,
    k_order: int = 0,
    stem_bk_mode: int = 0,
    split_k: int = 0,
    seed: int = 42,
) -> None:
    """Run forward, dgrad, and wgrad checks against FP32 F.conv2d reference."""
    x_raw, cu_seqlens, grid_hw = make_varlen_batch(hw_list, d_in, seed=seed)
    w_raw = make_weight(k_size, d_in, d_out, seed=seed + 1)

    x = x_raw.clone().detach().requires_grad_(True)
    w = w_raw.clone().detach().requires_grad_(True)

    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)
    y, cu_out, hw_out = varlen_conv2d(
        x,
        w,
        cu_seqlens,
        grid_hw,
        k_size=k_size,
        stride=stride,
        meta=meta,
        tile_mode=tile_mode,
        k_order=k_order,
        stem_bk_mode=stem_bk_mode,
        split_k=split_k,
    )

    assert y.dtype == torch.float16
    assert y.shape == (meta.out_len, d_out)

    y_ref = ref_varlen_conv2d_fwd(x_raw, w_raw, cu_seqlens, grid_hw, k_size, stride)
    torch.testing.assert_close(y.float(), y_ref, atol=2e-3, rtol=2e-3)

    if meta.out_len > 0:
        gen = torch.Generator(device="cpu").manual_seed(seed + 2)
        dy = (torch.randn(y.shape, generator=gen, dtype=torch.float32) * 0.5).to(
            device="cuda", dtype=torch.float16
        )
    else:
        dy = torch.empty_like(y)

    y.backward(dy)
    assert x.grad is not None and w.grad is not None
    assert x.grad.dtype == torch.float16
    assert w.grad.dtype == torch.float16

    dx_ref, dw_ref = ref_varlen_conv2d_bwd(x_raw, w_raw, dy, cu_seqlens, grid_hw, k_size, stride)
    torch.testing.assert_close(x.grad.float(), dx_ref, atol=2e-3, rtol=2e-3)

    wgrad_atol = max(2e-3, 5e-4 * math.sqrt(max(meta.out_len, 1)))
    torch.testing.assert_close(w.grad.float(), dw_ref, atol=wgrad_atol, rtol=2e-3)

    # Verify raw FP32 wgrad op directly as well.
    dw_fp32 = torch.ops.varlen_convolution.wgrad(
        x_raw,
        dy,
        cu_seqlens,
        grid_hw,
        cu_out,
        hw_out,
        k_size,
        stride,
        split_k,
    )
    assert dw_fp32.dtype == torch.float32
    wgrad_fp32_atol = max(1e-3, 1e-4 * math.sqrt(max(meta.out_len, 1)))
    torch.testing.assert_close(dw_fp32, dw_ref, atol=wgrad_fp32_atol, rtol=1e-3)


# ---------------------------------------------------------------------------
# Metadata & Guard Tests
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("tile_mode", [0, 1])
def test_meta_schedule_and_validation(stride: int, tile_mode: int) -> None:
    hw_list = [(1, 1), (1, 7), (2, 5), (9, 13), (32, 24)]
    _, cu_seqlens, grid_hw = make_varlen_batch(hw_list, d_in=16)

    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)
    assert meta.in_len == sum(h * w for h, w in hw_list)

    expected_hw_out = [
        ((h + 1) // 2, (w + 1) // 2) if stride == 2 else (h, w)
        for h, w in hw_list
    ]
    assert meta.hw_out.tolist() == [list(hw) for hw in expected_hw_out]

    exp_cu_out = [0]
    for ho, wo in expected_hw_out:
        exp_cu_out.append(exp_cu_out[-1] + ho * wo)
    assert meta.cu_out.tolist() == exp_cu_out
    assert meta.out_len == exp_cu_out[-1]

    if stride == 2:
        assert meta.cu_tiles_dgrad_parity.shape == (4, len(hw_list) + 1)
        # First image is 1x1 -> only parity (0,0) has 1 pixel; others have 0 tiles.
        p_first = [meta.cu_tiles_dgrad_parity[p, 1].item() for p in range(4)]
        assert p_first == [1, 0, 0, 0]
    else:
        assert meta.cu_tiles_dgrad_parity.shape == (0, 0)

    # Mismatched cu_seqlens vs grid_hw must trigger TORCH_CHECK error.
    bad_cu = cu_seqlens.clone()
    bad_cu[-1] += 1
    with pytest.raises(RuntimeError):
        build_meta(bad_cu, grid_hw, stride=stride, tile_mode=tile_mode)


# ---------------------------------------------------------------------------
# Parametrized Forward / Dgrad / Wgrad Correctness
# ---------------------------------------------------------------------------


MULTI_RES_EDGE_BATCH = [(1, 1), (1, 7), (2, 5), (7, 3), (9, 11), (17, 15), (32, 24), (8, 8)]


@requires_cuda
@pytest.mark.parametrize("k_size,stride", [(3, 1), (5, 1), (7, 1), (3, 2)])
@pytest.mark.parametrize("d_in,d_out", [(16, 16), (48, 64), (64, 64), (64, 128), (96, 64)])
def test_multi_res_b8_configs(k_size: int, stride: int, d_in: int, d_out: int) -> None:
    run_fwd_bwd_check(
        hw_list=MULTI_RES_EDGE_BATCH,
        k_size=k_size,
        stride=stride,
        d_in=d_in,
        d_out=d_out,
        tile_mode=0,
        k_order=0,
    )


@requires_cuda
@pytest.mark.parametrize("k_size,stride", [(3, 1), (7, 1), (3, 2)])
@pytest.mark.parametrize("tile_mode", [0, 1])
@pytest.mark.parametrize("k_order", [0, 1])
def test_tile_mode_and_k_order(k_size: int, stride: int, tile_mode: int, k_order: int) -> None:
    run_fwd_bwd_check(
        hw_list=MULTI_RES_EDGE_BATCH,
        k_size=k_size,
        stride=stride,
        d_in=64,
        d_out=64,
        tile_mode=tile_mode,
        k_order=k_order,
    )


@requires_cuda
@pytest.mark.parametrize(
    "hw",
    [(1, 1), (1, 7), (2, 5), (3, 2), (4, 4), (5, 1), (7, 9), (13, 17), (33, 19)],
)
@pytest.mark.parametrize("k_size,stride", [(3, 1), (5, 1), (7, 1), (3, 2)])
def test_b1_edge_shapes(hw: Tuple[int, int], k_size: int, stride: int) -> None:
    run_fwd_bwd_check(
        hw_list=[hw],
        k_size=k_size,
        stride=stride,
        d_in=64,
        d_out=64,
        tile_mode=0,
    )


@requires_cuda
@pytest.mark.parametrize("k_size", [3, 5, 7])
@pytest.mark.parametrize("stem_bk_mode", [0, 1])
@pytest.mark.parametrize("d_out", [16, 64, 128])
def test_stem_d_in_48_bk_modes(k_size: int, stem_bk_mode: int, d_out: int) -> None:
    run_fwd_bwd_check(
        hw_list=[(1, 1), (2, 5), (15, 21), (32, 32)],
        k_size=k_size,
        stride=1,
        d_in=48,
        d_out=d_out,
        stem_bk_mode=stem_bk_mode,
    )

    # Also verify PatchEmbed nn.Module wrapper for stem_bk_mode.
    x, cu_seqlens, grid_hw = make_varlen_batch([(16, 24), (9, 11)], d_in=48)
    patch_embed = PatchEmbed(
        out_channels=d_out,
        kernel_size=k_size,
        stem_bk_mode=stem_bk_mode,
        device="cuda",
        dtype=torch.float16,
    )
    y, cu_out, hw_out = patch_embed(x, cu_seqlens, grid_hw)
    y_ref = ref_varlen_conv2d_fwd(x, patch_embed.weight.detach(), cu_seqlens, grid_hw, k_size, 1)
    torch.testing.assert_close(y.float(), y_ref, atol=2e-3, rtol=2e-3)
    assert cu_out.tolist() == cu_seqlens.tolist()
    assert hw_out.tolist() == grid_hw.tolist()


@requires_cuda
@pytest.mark.parametrize("d_in,d_out", [(16, 64), (64, 16), (128, 256), (192, 192)])
def test_channel_widths(d_in: int, d_out: int) -> None:
    run_fwd_bwd_check(
        hw_list=[(7, 9), (16, 24), (25, 19)],
        k_size=3,
        stride=1,
        d_in=d_in,
        d_out=d_out,
    )


# ---------------------------------------------------------------------------
# Empty Batch / L=0 Edge Cases
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("k_size,stride", [(3, 1), (7, 1), (3, 2)])
@pytest.mark.parametrize("d_in,d_out", [(16, 16), (48, 64), (64, 128)])
def test_empty_batch_l0(k_size: int, stride: int, d_in: int, d_out: int) -> None:
    # Case 1: B = 0
    x = torch.empty((0, d_in), dtype=torch.float16, device="cuda", requires_grad=True)
    cu = torch.zeros((1,), dtype=torch.int32, device="cuda")
    hw = torch.empty((0, 2), dtype=torch.int32, device="cuda")

    layer = VarlenConv2d(d_in, d_out, kernel_size=k_size, stride=stride, device="cuda", dtype=torch.float16)
    y, cu_out, hw_out = layer(x, cu, hw)
    assert y.shape == (0, d_out)
    assert cu_out.tolist() == [0]
    assert hw_out.shape == (0, 2)

    y.sum().backward()
    assert x.grad is not None and x.grad.shape == (0, d_in)
    assert layer.weight.grad is not None
    assert torch.equal(layer.weight.grad, torch.zeros_like(layer.weight))

    # Case 2: B = 2 with 0x0 images (L = 0)
    layer.zero_grad()
    x2 = torch.empty((0, d_in), dtype=torch.float16, device="cuda", requires_grad=True)
    cu2 = torch.zeros((3,), dtype=torch.int32, device="cuda")
    hw2 = torch.zeros((2, 2), dtype=torch.int32, device="cuda")
    y2, cu_out2, hw_out2 = layer(x2, cu2, hw2)
    assert y2.shape == (0, d_out)
    assert cu_out2.tolist() == [0, 0, 0]
    assert hw_out2.tolist() == [[0, 0], [0, 0]]
    y2.sum().backward()
    assert x2.grad is not None and x2.grad.shape == (0, d_in)
    assert torch.equal(layer.weight.grad, torch.zeros_like(layer.weight))


# ---------------------------------------------------------------------------
# Wgrad Split-K & Non-Contiguous / Alignment Guards
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("split_k", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("hw_list", [[(1, 5)], [(24, 32), (32, 32)]])
@pytest.mark.parametrize("d_in", [16, 48, 64])
def test_wgrad_split_k(split_k: int, hw_list: List[Tuple[int, int]], d_in: int) -> None:
    run_fwd_bwd_check(
        hw_list=hw_list,
        k_size=3,
        stride=1,
        d_in=d_in,
        d_out=64,
        split_k=split_k,
    )


@requires_cuda
def test_non_contiguous_and_alignment_guards() -> None:
    hw_list = [(13, 17), (20, 12)]
    d_in, d_out, k_size, stride = 64, 64, 3, 1
    x_orig, cu_seqlens, grid_hw = make_varlen_batch(hw_list, d_in)
    total_l = x_orig.shape[0]

    # Create a non-contiguous sliced input tensor.
    x_wide = torch.randn((total_l, d_in * 2), dtype=torch.float16, device="cuda")
    x_wide[:, ::2].copy_(x_orig)
    x_nc = x_wide[:, ::2]
    assert not x_nc.is_contiguous()

    # VarlenConv2d automatically normalizes non-contiguous inputs.
    layer = VarlenConv2d(d_in, d_out, kernel_size=k_size, stride=stride, device="cuda", dtype=torch.float16)
    x_nc_grad = x_nc.detach().requires_grad_(True)
    y_nc, _, _ = layer(x_nc_grad, cu_seqlens, grid_hw)
    y_ref = ref_varlen_conv2d_fwd(x_orig, layer.weight.detach(), cu_seqlens, grid_hw, k_size, stride)
    torch.testing.assert_close(y_nc.float(), y_ref, atol=2e-3, rtol=2e-3)
    y_nc.sum().backward()
    assert x_nc_grad.grad is not None and x_nc_grad.grad.shape == x_nc.shape

    # Raw C++ op must reject non-contiguous tensor.
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=0)
    with pytest.raises(RuntimeError):
        torch.ops.varlen_convolution.fwd(
            x_nc,
            layer.weight.detach(),
            meta.cu_seqlens,
            meta.grid_hw,
            meta.cu_out,
            meta.hw_out,
            meta.cu_tiles_fwd,
            meta.out_len,
            meta.num_tiles_fwd,
            k_size,
            stride,
            0,
            0,
            0,
        )

    # Raw C++ op must reject contiguous tensor whose storage_offset breaks 16B alignment.
    buf = torch.randn(total_l * d_in + 1, dtype=torch.float16, device="cuda")
    x_unaligned = buf[1:].view(total_l, d_in)
    assert x_unaligned.is_contiguous()
    assert x_unaligned.data_ptr() % 16 != 0
    with pytest.raises(RuntimeError):
        torch.ops.varlen_convolution.fwd(
            x_unaligned,
            layer.weight.detach(),
            meta.cu_seqlens,
            meta.grid_hw,
            meta.cu_out,
            meta.hw_out,
            meta.cu_tiles_fwd,
            meta.out_len,
            meta.num_tiles_fwd,
            k_size,
            stride,
            0,
            0,
            0,
        )


# ---------------------------------------------------------------------------
# Bit-Exact Determinism
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("k_size,stride", [(3, 1), (7, 1), (3, 2)])
@pytest.mark.parametrize("tile_mode", [0, 1])
@pytest.mark.parametrize("split_k", [1, 4, 8])
def test_determinism_bit_exact(k_size: int, stride: int, tile_mode: int, split_k: int) -> None:
    x, cu_seqlens, grid_hw = make_varlen_batch([(17, 23), (32, 48), (9, 11)], d_in=64)
    w = make_weight(k_size, 64, 64)
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)
    dy = torch.randn((meta.out_len, 64), dtype=torch.float16, device="cuda") * 0.5

    y1 = torch.ops.varlen_convolution.fwd(
        x, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.out_len, meta.num_tiles_fwd,
        k_size, stride, tile_mode, 0, 0,
    )
    y2 = torch.ops.varlen_convolution.fwd(
        x, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.out_len, meta.num_tiles_fwd,
        k_size, stride, tile_mode, 0, 0,
    )
    assert torch.equal(y1, y2)

    dx1 = torch.ops.varlen_convolution.dgrad(
        dy, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.cu_tiles_dgrad_parity,
        meta.in_len, meta.num_tiles_fwd, *meta.num_tiles_parity,
        k_size, stride, tile_mode,
    )
    dx2 = torch.ops.varlen_convolution.dgrad(
        dy, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.cu_tiles_dgrad_parity,
        meta.in_len, meta.num_tiles_fwd, *meta.num_tiles_parity,
        k_size, stride, tile_mode,
    )
    assert torch.equal(dx1, dx2)

    dw1 = torch.ops.varlen_convolution.wgrad(
        x, dy, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        k_size, stride, split_k,
    )
    dw2 = torch.ops.varlen_convolution.wgrad(
        x, dy, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        k_size, stride, split_k,
    )
    assert torch.equal(dw1, dw2)


# ---------------------------------------------------------------------------
# Exact Peak VRAM Checks
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("stride", [1, 2])
def test_vram_peak_exact(stride: int) -> None:
    # Dimensions chosen so x, w, y, dx, dw, dw_partial are exact multiples of 512 bytes.
    hw_list = [(32, 32), (24, 32)]
    d_in, d_out, k_size = 64, 64, 3

    x, cu_seqlens, grid_hw = make_varlen_batch(hw_list, d_in)
    w = make_weight(k_size, d_in, d_out)
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=0)
    dy = torch.randn((meta.out_len, d_out), dtype=torch.float16, device="cuda") * 0.5

    # Warm up CUDA context / kernel attributes before resetting stats.
    _ = torch.ops.varlen_convolution.fwd(
        x, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.out_len, meta.num_tiles_fwd, k_size, stride, 0, 0, 0,
    )
    _ = torch.ops.varlen_convolution.dgrad(
        dy, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.cu_tiles_dgrad_parity,
        meta.in_len, meta.num_tiles_fwd, *meta.num_tiles_parity, k_size, stride, 0,
    )
    _ = torch.ops.varlen_convolution.wgrad(
        x, dy, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, k_size, stride, 4,
    )
    del _
    torch.cuda.synchronize()

    # 1. Forward peak VRAM delta: peak_alloc - base_pre_xw == x + w + y (0 B extra).
    del x, w
    torch.cuda.synchronize()
    x_cpu = torch.randn((meta.in_len, d_in), dtype=torch.float16) * 0.5
    w_cpu = make_weight(k_size, d_in, d_out, device="cpu")
    base_pre_xw = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    x = x_cpu.to("cuda")
    w = w_cpu.to("cuda")
    y = torch.ops.varlen_convolution.fwd(
        x, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.out_len, meta.num_tiles_fwd, k_size, stride, 0, 0, 0,
    )
    torch.cuda.synchronize()
    peak_fwd = torch.cuda.max_memory_allocated()
    assert peak_fwd - base_pre_xw == x.nbytes + w.nbytes + y.nbytes
    del y

    # 2. Dgrad peak VRAM delta == dx (0 B extra).
    torch.cuda.synchronize()
    base_dgrad = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    dx = torch.ops.varlen_convolution.dgrad(
        dy, w, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out,
        meta.cu_tiles_fwd, meta.cu_tiles_dgrad_parity,
        meta.in_len, meta.num_tiles_fwd, *meta.num_tiles_parity, k_size, stride, 0,
    )
    torch.cuda.synchronize()
    peak_dgrad = torch.cuda.max_memory_allocated()
    assert peak_dgrad - base_dgrad == dx.nbytes
    del dx

    # 3. Wgrad split_k=1 peak VRAM delta == dw (0 B workspace).
    expected_dw_bytes = k_size * k_size * d_in * d_out * 4
    torch.cuda.synchronize()
    base_wgrad1 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    dw1 = torch.ops.varlen_convolution.wgrad(
        x, dy, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, k_size, stride, 1,
    )
    torch.cuda.synchronize()
    peak_wgrad1 = torch.cuda.max_memory_allocated()
    assert dw1.nbytes == expected_dw_bytes
    assert peak_wgrad1 - base_wgrad1 == expected_dw_bytes
    del dw1

    # 4. Wgrad split_k=4 peak VRAM delta == dw_partial + dw.
    splits = 4
    torch.cuda.synchronize()
    base_wgrad4 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    dw4 = torch.ops.varlen_convolution.wgrad(
        x, dy, meta.cu_seqlens, meta.grid_hw, meta.cu_out, meta.hw_out, k_size, stride, splits,
    )
    torch.cuda.synchronize()
    peak_wgrad4 = torch.cuda.max_memory_allocated()
    assert peak_wgrad4 - base_wgrad4 == (splits * expected_dw_bytes) + expected_dw_bytes
    del dw4


# ---------------------------------------------------------------------------
# MetaTensor & torch.compile Compatibility
# ---------------------------------------------------------------------------


def test_meta_tensor_fake_registrations() -> None:
    b_size, in_len, out_len, d_in, d_out, k_size = 3, 128, 40, 64, 128, 3
    cu_seqlens = torch.empty((b_size + 1,), dtype=torch.int32, device="meta")
    grid_hw = torch.empty((b_size, 2), dtype=torch.int32, device="meta")

    cu_out, hw_out, cu_tiles_fwd, cu_tiles_parity, summary = torch.ops.varlen_convolution.meta(
        cu_seqlens, grid_hw, 2, 0
    )
    assert cu_out.device.type == "meta" and cu_out.shape == (b_size + 1,) and cu_out.dtype == torch.int32
    assert hw_out.device.type == "meta" and hw_out.shape == (b_size, 2) and hw_out.dtype == torch.int32
    assert cu_tiles_fwd.device.type == "meta" and cu_tiles_fwd.shape == (b_size + 1,)
    assert cu_tiles_parity.device.type == "meta" and cu_tiles_parity.shape == (4, b_size + 1)
    assert summary.device.type == "cpu" and summary.shape == (8,)

    x = torch.empty((in_len, d_in), dtype=torch.float16, device="meta")
    w = torch.empty((k_size * k_size * d_in, d_out), dtype=torch.float16, device="meta")
    y = torch.ops.varlen_convolution.fwd(
        x, w, cu_seqlens, grid_hw, cu_out, hw_out, cu_tiles_fwd,
        out_len, 4, k_size, 2, 0, 0, 0,
    )
    assert y.device.type == "meta" and y.shape == (out_len, d_out) and y.dtype == torch.float16

    dy = torch.empty((out_len, d_out), dtype=torch.float16, device="meta")
    dx = torch.ops.varlen_convolution.dgrad(
        dy, w, cu_seqlens, grid_hw, cu_out, hw_out, cu_tiles_fwd, cu_tiles_parity,
        in_len, 4, 1, 1, 1, 1, k_size, 2, 0,
    )
    assert dx.device.type == "meta" and dx.shape == (in_len, d_in) and dx.dtype == torch.float16

    dw = torch.ops.varlen_convolution.wgrad(
        x, dy, cu_seqlens, grid_hw, cu_out, hw_out, k_size, 2, 4,
    )
    assert dw.device.type == "meta" and dw.shape == (k_size * k_size * d_in, d_out) and dw.dtype == torch.float32

    dw_partial = torch.empty((4, k_size * k_size * d_in, d_out), dtype=torch.float32, device="meta")
    dw_red = torch.ops.varlen_convolution.wgrad_reduce(dw_partial)
    assert dw_red.device.type == "meta" and dw_red.shape == (k_size * k_size * d_in, d_out) and dw_red.dtype == torch.float32


@requires_cuda
@pytest.mark.parametrize("stride", [1, 2])
def test_torch_compile_fwd_bwd(stride: int) -> None:
    torch._dynamo.reset()
    hw_list = [(12, 16), (9, 11)]
    d_in, d_out, k_size = 64, 64, 3

    x_base, cu_seqlens, grid_hw = make_varlen_batch(hw_list, d_in)
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=0)
    layer = VarlenConv2d(d_in, d_out, kernel_size=k_size, stride=stride, device="cuda", dtype=torch.float16)

    # Eager reference run.
    x_eager = x_base.clone().detach().requires_grad_(True)
    y_eager, _, _ = layer(x_eager, cu_seqlens, grid_hw, meta=meta)
    dy = torch.randn_like(y_eager) * 0.5
    y_eager.backward(dy)
    dx_eager = x_eager.grad.detach().clone()
    dw_eager = layer.weight.grad.detach().clone()
    layer.zero_grad()

    # Compiled run with precomputed ConvMeta (no CPU sync inside graph).
    def compiled_step(inp: torch.Tensor) -> torch.Tensor:
        out, _, _ = layer(inp, cu_seqlens, grid_hw, meta=meta)
        return out

    compiled_fn = torch.compile(compiled_step)
    x_comp = x_base.clone().detach().requires_grad_(True)
    y_comp = compiled_fn(x_comp)
    y_comp.backward(dy)

    torch.testing.assert_close(y_comp.float(), y_eager.detach().float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(x_comp.grad.float(), dx_eager.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(layer.weight.grad.float(), dw_eager.float(), atol=2e-3, rtol=2e-3)
    torch._dynamo.reset()


# ---------------------------------------------------------------------------
# High-Batch & Extreme Aspect-Ratio Correctness
# ---------------------------------------------------------------------------


HIGH_BATCH_POOL: List[Tuple[int, int]] = [
    (16, 16),
    (16, 24),
    (24, 16),
    (24, 32),
    (32, 24),
    (32, 32),
    (20, 40),
    (32, 48),
]


@requires_cuda
@pytest.mark.parametrize(
    "batch_size,k_size,stride",
    [(32, 3, 1), (32, 7, 1), (32, 3, 2), (64, 3, 1), (64, 3, 2)],
)
def test_high_batch_varlen_configs(batch_size: int, k_size: int, stride: int) -> None:
    hw_list = [HIGH_BATCH_POOL[i % len(HIGH_BATCH_POOL)] for i in range(batch_size)]
    d_in = 48 if (batch_size == 32 and k_size == 3 and stride == 1) else 64
    run_fwd_bwd_check(
        hw_list=hw_list,
        k_size=k_size,
        stride=stride,
        d_in=d_in,
        d_out=64,
        seed=100 + batch_size + k_size * 10 + stride,
    )


@requires_cuda
@pytest.mark.parametrize("k_size,stride", [(3, 1), (5, 1), (7, 1), (3, 2)])
def test_extreme_aspect_ratio_batch(k_size: int, stride: int) -> None:
    hw_list = [
        (1, 64),
        (64, 1),
        (3, 127),
        (127, 3),
        (16, 256),
        (256, 16),
        (17, 19),
        (64, 64),
    ]
    run_fwd_bwd_check(
        hw_list=hw_list,
        k_size=k_size,
        stride=stride,
        d_in=64,
        d_out=64,
        seed=200 + k_size * 10 + stride,
    )
