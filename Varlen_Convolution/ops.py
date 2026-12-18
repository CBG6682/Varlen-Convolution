from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# Load the compiled CUDA extension to register TORCH_LIBRARY ops.
import varlen_convolution._C  # noqa: F401


@dataclass
class ConvMeta:
    """Precomputed metadata and tile schedules for a packed varlen image batch."""

    cu_seqlens: torch.Tensor
    grid_hw: torch.Tensor
    cu_out: torch.Tensor
    hw_out: torch.Tensor
    cu_tiles_fwd: torch.Tensor
    cu_tiles_dgrad_parity: torch.Tensor
    in_len: int
    out_len: int
    num_tiles_fwd: int
    num_tiles_parity: Tuple[int, int, int, int]
    stride: int
    tile_mode: int


# ---------------------------------------------------------------------------
# FakeTensor / MetaTensor Registrations (for torch.compile & export)
# ---------------------------------------------------------------------------


@torch.library.register_fake("varlen_convolution::meta")
def _fake_meta(
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    stride: int,
    tile_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(cu_seqlens.ndim == 1 and cu_seqlens.shape[0] >= 1)
    b_size = cu_seqlens.shape[0] - 1
    torch._check(grid_hw.ndim == 2 and grid_hw.shape[0] == b_size and grid_hw.shape[1] == 2)
    torch._check(stride in (1, 2))
    torch._check(tile_mode in (0, 1))

    dev = cu_seqlens.device
    cu_out = torch.empty((b_size + 1,), dtype=torch.int32, device=dev)
    hw_out = torch.empty((b_size, 2), dtype=torch.int32, device=dev)
    cu_tiles_fwd = torch.empty((b_size + 1,), dtype=torch.int32, device=dev)
    parity_shape = (4, b_size + 1) if stride == 2 else (0, 0)
    cu_tiles_dgrad_parity = torch.empty(parity_shape, dtype=torch.int32, device=dev)
    summary = torch.empty((8,), dtype=torch.int32, device="cpu")
    return cu_out, hw_out, cu_tiles_fwd, cu_tiles_dgrad_parity, summary


@torch.library.register_fake("varlen_convolution::fwd")
def _fake_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    cu_out: torch.Tensor,
    hw_out: torch.Tensor,
    cu_tiles_fwd: torch.Tensor,
    out_len: int,
    num_tiles_fwd: int,
    k_size: int,
    stride: int,
    tile_mode: int,
    k_order: int,
    stem_bk_mode: int,
) -> torch.Tensor:
    torch._check(x.ndim == 2 and weight.ndim == 2)
    d_out = weight.shape[1]
    return torch.empty((out_len, d_out), dtype=x.dtype, device=x.device)


@torch.library.register_fake("varlen_convolution::dgrad")
def _fake_dgrad(
    dy: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    cu_out: torch.Tensor,
    hw_out: torch.Tensor,
    cu_tiles_fwd: torch.Tensor,
    cu_tiles_dgrad_parity: torch.Tensor,
    in_len: int,
    num_tiles_fwd: int,
    num_tiles_p00: int,
    num_tiles_p01: int,
    num_tiles_p10: int,
    num_tiles_p11: int,
    k_size: int,
    stride: int,
    tile_mode: int,
) -> torch.Tensor:
    torch._check(dy.ndim == 2 and weight.ndim == 2)
    d_in = weight.shape[0] // (k_size * k_size)
    return torch.empty((in_len, d_in), dtype=dy.dtype, device=dy.device)


@torch.library.register_fake("varlen_convolution::wgrad")
def _fake_wgrad(
    x: torch.Tensor,
    dy: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    cu_out: torch.Tensor,
    hw_out: torch.Tensor,
    k_size: int,
    stride: int,
    split_k: int,
) -> torch.Tensor:
    torch._check(x.ndim == 2 and dy.ndim == 2)
    d_in = x.shape[1]
    d_out = dy.shape[1]
    return torch.empty((k_size * k_size * d_in, d_out), dtype=torch.float32, device=x.device)


@torch.library.register_fake("varlen_convolution::wgrad_reduce")
def _fake_wgrad_reduce(dw_partial: torch.Tensor) -> torch.Tensor:
    torch._check(dw_partial.ndim == 3)
    return torch.empty((dw_partial.shape[1], dw_partial.shape[2]), dtype=torch.float32, device=dw_partial.device)


# ---------------------------------------------------------------------------
# Public Functional API & Autograd Function
# ---------------------------------------------------------------------------


def build_meta(
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    stride: int = 1,
    tile_mode: int = 0,
) -> ConvMeta:
    """Compute output shapes, cumulative sequence lengths, and tile schedules."""
    cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
    grid_hw = grid_hw.to(torch.int32).contiguous()
    cu_out, hw_out, cu_tiles_fwd, cu_tiles_dgrad_parity, summary = (
        torch.ops.varlen_convolution.meta(
            cu_seqlens,
            grid_hw,
            int(stride),
            int(tile_mode),
        )
    )
    s = summary.tolist()
    return ConvMeta(
        cu_seqlens=cu_seqlens,
        grid_hw=grid_hw,
        cu_out=cu_out,
        hw_out=hw_out,
        cu_tiles_fwd=cu_tiles_fwd,
        cu_tiles_dgrad_parity=cu_tiles_dgrad_parity,
        in_len=int(s[0]),
        out_len=int(s[1]),
        num_tiles_fwd=int(s[2]),
        num_tiles_parity=(int(s[3]), int(s[4]), int(s[5]), int(s[6])),
        stride=int(stride),
        tile_mode=int(tile_mode),
    )


class VarlenConv2dFn(torch.autograd.Function):
    """Autograd bridge for dense 2D varlen convolution (fp16 fwd/dgrad, fp32->fp16 wgrad)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
        cu_out: torch.Tensor,
        hw_out: torch.Tensor,
        cu_tiles_fwd: torch.Tensor,
        cu_tiles_dgrad_parity: torch.Tensor,
        in_len: int,
        out_len: int,
        num_tiles_fwd: int,
        num_tiles_p00: int,
        num_tiles_p01: int,
        num_tiles_p10: int,
        num_tiles_p11: int,
        k_size: int,
        stride: int,
        tile_mode: int,
        k_order: int,
        stem_bk_mode: int,
        split_k: int,
    ) -> torch.Tensor:
        weight_dtype = weight.dtype
        x_fp16 = x if (x.dtype == torch.float16 and x.is_contiguous()) else x.to(torch.float16).contiguous()
        w_fp16 = (
            weight
            if (weight.dtype == torch.float16 and weight.is_contiguous())
            else weight.to(torch.float16).contiguous()
        )

        y = torch.ops.varlen_convolution.fwd(
            x_fp16,
            w_fp16,
            cu_seqlens,
            grid_hw,
            cu_out,
            hw_out,
            cu_tiles_fwd,
            out_len,
            num_tiles_fwd,
            k_size,
            stride,
            tile_mode,
            k_order,
            stem_bk_mode,
        )
        ctx.save_for_backward(
            x_fp16,
            w_fp16,
            cu_seqlens,
            grid_hw,
            cu_out,
            hw_out,
            cu_tiles_fwd,
            cu_tiles_dgrad_parity,
        )
        ctx.weight_dtype = weight_dtype
        ctx.in_len = in_len
        ctx.num_tiles_fwd = num_tiles_fwd
        ctx.num_tiles_p00 = num_tiles_p00
        ctx.num_tiles_p01 = num_tiles_p01
        ctx.num_tiles_p10 = num_tiles_p10
        ctx.num_tiles_p11 = num_tiles_p11
        ctx.k_size = k_size
        ctx.stride = stride
        ctx.tile_mode = tile_mode
        ctx.split_k = split_k
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            x_fp16,
            w_fp16,
            cu_seqlens,
            grid_hw,
            cu_out,
            hw_out,
            cu_tiles_fwd,
            cu_tiles_dgrad_parity,
        ) = ctx.saved_tensors

        dy_fp16 = (
            grad_out
            if (grad_out.dtype == torch.float16 and grad_out.is_contiguous())
            else grad_out.to(torch.float16).contiguous()
        )

        dx: Optional[torch.Tensor] = None
        dw: Optional[torch.Tensor] = None

        if ctx.needs_input_grad[0]:
            dx = torch.ops.varlen_convolution.dgrad(
                dy_fp16,
                w_fp16,
                cu_seqlens,
                grid_hw,
                cu_out,
                hw_out,
                cu_tiles_fwd,
                cu_tiles_dgrad_parity,
                ctx.in_len,
                ctx.num_tiles_fwd,
                ctx.num_tiles_p00,
                ctx.num_tiles_p01,
                ctx.num_tiles_p10,
                ctx.num_tiles_p11,
                ctx.k_size,
                ctx.stride,
                ctx.tile_mode,
            )

        if ctx.needs_input_grad[1]:
            dw_fp32 = torch.ops.varlen_convolution.wgrad(
                x_fp16,
                dy_fp16,
                cu_seqlens,
                grid_hw,
                cu_out,
                hw_out,
                ctx.k_size,
                ctx.stride,
                ctx.split_k,
            )
            dw = dw_fp32.to(ctx.weight_dtype)

        return (dx, dw, *([None] * 19))


def varlen_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    k_size: int,
    stride: int = 1,
    meta: Optional[ConvMeta] = None,
    tile_mode: int = 0,
    k_order: int = 0,
    stem_bk_mode: int = 0,
    split_k: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run dense 2D varlen convolution and return (y, cu_out, hw_out)."""
    if meta is None:
        meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)
    else:
        if meta.stride != stride or meta.tile_mode != tile_mode:
            raise ValueError(
                f"ConvMeta (stride={meta.stride}, tile_mode={meta.tile_mode}) "
                f"does not match call arguments (stride={stride}, tile_mode={tile_mode})."
            )

    y = VarlenConv2dFn.apply(
        x,
        weight,
        meta.cu_seqlens,
        meta.grid_hw,
        meta.cu_out,
        meta.hw_out,
        meta.cu_tiles_fwd,
        meta.cu_tiles_dgrad_parity,
        meta.in_len,
        meta.out_len,
        meta.num_tiles_fwd,
        meta.num_tiles_parity[0],
        meta.num_tiles_parity[1],
        meta.num_tiles_parity[2],
        meta.num_tiles_parity[3],
        int(k_size),
        int(stride),
        int(tile_mode),
        int(k_order),
        int(stem_bk_mode),
        int(split_k),
    )
    return y, meta.cu_out, meta.hw_out


from .pixel_shuffle import (  # noqa: E402, F401
    PixelShuffleMeta,
    VarlenPixelShuffleFn,
    build_pixel_shuffle_meta,
    varlen_pixel_shuffle,
    varlen_pixel_unshuffle,
)
