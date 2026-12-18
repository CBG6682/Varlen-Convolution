from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .ops import ConvMeta, varlen_conv2d


def weight_from_torch(w_oihw: torch.Tensor) -> torch.Tensor:
    """Convert standard PyTorch conv weight (D_out, D_in, k, k) to (k*k*D_in, D_out)."""
    if w_oihw.ndim != 4:
        raise ValueError(f"Expected 4D OIHW weight tensor, got shape {tuple(w_oihw.shape)}.")
    if w_oihw.shape[2] != w_oihw.shape[3]:
        raise ValueError(f"Expected square kernel, got ({w_oihw.shape[2]}, {w_oihw.shape[3]}).")
    d_out = w_oihw.shape[0]
    return w_oihw.permute(2, 3, 1, 0).contiguous().view(-1, d_out)


def weight_to_torch(
    w_flat: torch.Tensor,
    k_size: int,
    in_channels: int,
    out_channels: int,
) -> torch.Tensor:
    """Convert flat varlen conv weight (k*k*D_in, D_out) to (D_out, D_in, k, k)."""
    expected_shape = (k_size * k_size * in_channels, out_channels)
    if tuple(w_flat.shape) != expected_shape:
        raise ValueError(f"Expected weight shape {expected_shape}, got {tuple(w_flat.shape)}.")
    return w_flat.view(k_size, k_size, in_channels, out_channels).permute(3, 2, 0, 1).contiguous()


class VarlenConv2d(nn.Module):
    """Dense 2D variable-length convolution layer without bias (FP16 Tensor Core)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        tile_mode: int = 0,
        k_order: int = 0,
        stem_bk_mode: int = 0,
        split_k: int = 0,
        dtype: torch.dtype = torch.float16,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or in_channels % 16 != 0:
            raise ValueError(f"in_channels must be > 0 and divisible by 16, got {in_channels}.")
        if out_channels <= 0 or out_channels % 16 != 0:
            raise ValueError(f"out_channels must be > 0 and divisible by 16, got {out_channels}.")
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}.")
        if stride == 1 and kernel_size not in (3, 5, 7):
            raise ValueError(f"For stride=1, kernel_size must be in {{3, 5, 7}}, got {kernel_size}.")
        if stride == 2 and kernel_size != 3:
            raise ValueError(f"For stride=2, kernel_size must be 3, got {kernel_size}.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.tile_mode = int(tile_mode)
        self.k_order = int(k_order)
        self.stem_bk_mode = int(stem_bk_mode)
        self.split_k = int(split_k)

        self.weight = nn.Parameter(
            torch.empty(
                (self.kernel_size * self.kernel_size * self.in_channels, self.out_channels),
                dtype=dtype,
                device=device,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            w_tmp = torch.empty(
                (self.out_channels, self.in_channels, self.kernel_size, self.kernel_size),
                dtype=torch.float32,
                device=self.weight.device,
            )
            nn.init.kaiming_uniform_(w_tmp, a=math.sqrt(5))
            self.weight.copy_(weight_from_torch(w_tmp).to(self.weight.dtype))

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
        meta: Optional[ConvMeta] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        if not x.is_contiguous():
            x = x.contiguous()

        return varlen_conv2d(
            x=x,
            weight=self.weight,
            cu_seqlens=cu_seqlens,
            grid_hw=grid_hw,
            k_size=self.kernel_size,
            stride=self.stride,
            meta=meta,
            tile_mode=self.tile_mode,
            k_order=self.k_order,
            stem_bk_mode=self.stem_bk_mode,
            split_k=self.split_k,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"tile_mode={self.tile_mode}, bias=False"
        )


class PatchEmbed(VarlenConv2d):
    """Stem patch-embedding convolution for packed varlen inputs (in_channels=48, stride=1)."""

    def __init__(
        self,
        out_channels: int,
        kernel_size: int = 3,
        in_channels: int = 48,
        **kwargs,
    ) -> None:
        kwargs.pop("stride", None)
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            **kwargs,
        )


from .pixel_shuffle import (  # noqa: E402, F401
    VarlenPixelShuffle,
    icnr_init_,
    images_to_varlen_patches,
    varlen_patches_to_images,
)
