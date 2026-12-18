from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure the compiled CUDA extensions are loaded so TORCH_LIBRARY ops exist.
import varlen_convolution._C  # noqa: F401
import varlen_convolution._C_pixel_shuffle  # noqa: F401


@dataclass
class PixelShuffleMeta:
    """Precomputed metadata for packed varlen pixel shuffle and unshuffle."""

    cu_seqlens: torch.Tensor
    grid_hw: torch.Tensor
    cu_out: torch.Tensor
    hw_out: torch.Tensor
    in_len: int
    out_len: int
    upscale_factor: int
    has_target_hw: bool


# ---------------------------------------------------------------------------
# FakeTensor / MetaTensor Registrations (for torch.compile & export)
# ---------------------------------------------------------------------------


@torch.library.register_fake("varlen_convolution::pixel_shuffle_meta")
def _fake_pixel_shuffle_meta(
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    target_hw: Optional[torch.Tensor],
    upscale_factor: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch._check(cu_seqlens.ndim == 1 and cu_seqlens.shape[0] >= 1)
    b_size = cu_seqlens.shape[0] - 1
    torch._check(grid_hw.ndim == 2 and grid_hw.shape[0] == b_size and grid_hw.shape[1] == 2)
    torch._check(upscale_factor >= 2)
    if target_hw is not None:
        torch._check(target_hw.ndim == 2 and target_hw.shape[0] == b_size and target_hw.shape[1] == 2)

    dev = cu_seqlens.device
    cu_out = torch.empty((b_size + 1,), dtype=torch.int32, device=dev)
    hw_out = torch.empty((b_size, 2), dtype=torch.int32, device=dev)
    summary = torch.empty((4,), dtype=torch.int32, device="cpu")
    return cu_out, hw_out, summary


@torch.library.register_fake("varlen_convolution::pixel_shuffle_fwd")
def _fake_pixel_shuffle_fwd(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    cu_out: torch.Tensor,
    hw_out: torch.Tensor,
    out_len: int,
    upscale_factor: int,
    has_target_hw: bool,
    mode: int,
) -> torch.Tensor:
    torch._check(x.ndim == 2)
    torch._check(upscale_factor >= 2)
    r2 = upscale_factor * upscale_factor
    torch._check(x.shape[1] % r2 == 0)
    c_out = x.shape[1] // r2
    torch._check(c_out > 0 and c_out % 16 == 0)
    return torch.empty((out_len, c_out), dtype=x.dtype, device=x.device)


@torch.library.register_fake("varlen_convolution::pixel_shuffle_bwd")
def _fake_pixel_shuffle_bwd(
    dy: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    cu_out: torch.Tensor,
    hw_out: torch.Tensor,
    in_len: int,
    upscale_factor: int,
    has_target_hw: bool,
    mode: int,
) -> torch.Tensor:
    torch._check(dy.ndim == 2)
    torch._check(upscale_factor >= 2)
    torch._check(dy.shape[1] > 0 and dy.shape[1] % 16 == 0)
    d_in = dy.shape[1] * upscale_factor * upscale_factor
    return torch.empty((in_len, d_in), dtype=dy.dtype, device=dy.device)


# ---------------------------------------------------------------------------
# Metadata Builder, Autograd Function & Functional API
# ---------------------------------------------------------------------------


def build_pixel_shuffle_meta(
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    upscale_factor: int = 2,
    target_hw: Optional[torch.Tensor] = None,
) -> PixelShuffleMeta:
    """Compute output shapes and cumulative sequence lengths for varlen pixel shuffle."""
    if upscale_factor < 2:
        raise ValueError(f"upscale_factor must be >= 2, got {upscale_factor}.")

    cu_seqlens = cu_seqlens.to(torch.int32).contiguous()
    grid_hw = grid_hw.to(torch.int32).contiguous()
    target_hw_i32 = target_hw.to(torch.int32).contiguous() if target_hw is not None else None

    cu_out, hw_out, summary = torch.ops.varlen_convolution.pixel_shuffle_meta(
        cu_seqlens,
        grid_hw,
        target_hw_i32,
        int(upscale_factor),
    )
    s = summary.tolist()
    return PixelShuffleMeta(
        cu_seqlens=cu_seqlens,
        grid_hw=grid_hw,
        cu_out=cu_out,
        hw_out=hw_out,
        in_len=int(s[0]),
        out_len=int(s[1]),
        upscale_factor=int(upscale_factor),
        has_target_hw=(target_hw is not None),
    )


class VarlenPixelShuffleFn(torch.autograd.Function):
    """Zero-activation-VRAM autograd bridge for varlen pixel shuffle (FP16)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
        cu_out: torch.Tensor,
        hw_out: torch.Tensor,
        in_len: int,
        out_len: int,
        upscale_factor: int,
        has_target_hw: bool,
        mode: int,
    ) -> torch.Tensor:
        x_dtype = x.dtype
        x_fp16 = x if (x.dtype == torch.float16 and x.is_contiguous()) else x.to(torch.float16).contiguous()

        y = torch.ops.varlen_convolution.pixel_shuffle_fwd(
            x_fp16,
            cu_seqlens,
            grid_hw,
            cu_out,
            hw_out,
            out_len,
            upscale_factor,
            has_target_hw,
            mode,
        )
        # Do not save x: backward is a pure index-rearrange of dy (0 B activation VRAM).
        ctx.save_for_backward(cu_seqlens, grid_hw, cu_out, hw_out)
        ctx.in_len = in_len
        ctx.upscale_factor = upscale_factor
        ctx.has_target_hw = has_target_hw
        ctx.mode = mode
        ctx.x_dtype = x_dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cu_seqlens, grid_hw, cu_out, hw_out = ctx.saved_tensors
        dx: Optional[torch.Tensor] = None

        if ctx.needs_input_grad[0]:
            dy_fp16 = (
                grad_out
                if (grad_out.dtype == torch.float16 and grad_out.is_contiguous())
                else grad_out.to(torch.float16).contiguous()
            )
            dx = torch.ops.varlen_convolution.pixel_shuffle_bwd(
                dy_fp16,
                cu_seqlens,
                grid_hw,
                cu_out,
                hw_out,
                ctx.in_len,
                ctx.upscale_factor,
                ctx.has_target_hw,
                ctx.mode,
            )
            if ctx.x_dtype != torch.float16:
                dx = dx.to(ctx.x_dtype)

        return (dx, *([None] * 9))


def varlen_pixel_shuffle(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    upscale_factor: int = 2,
    target_hw: Optional[torch.Tensor] = None,
    meta: Optional[PixelShuffleMeta] = None,
    mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rearrange packed varlen tensor (N_in, r^2*C) -> (N_out, C) in (r, r, C) layout."""
    if upscale_factor < 2:
        raise ValueError(f"upscale_factor must be >= 2, got {upscale_factor}.")
    if mode not in (0, 1):
        raise ValueError(f"mode must be 0 or 1, got {mode}.")

    if meta is None:
        meta = build_pixel_shuffle_meta(
            cu_seqlens=cu_seqlens,
            grid_hw=grid_hw,
            upscale_factor=upscale_factor,
            target_hw=target_hw,
        )
    else:
        if meta.upscale_factor != int(upscale_factor):
            raise ValueError(
                f"PixelShuffleMeta (upscale_factor={meta.upscale_factor}) "
                f"does not match upscale_factor={upscale_factor}."
            )
        if target_hw is not None and not meta.has_target_hw:
            raise ValueError("target_hw was provided, but meta was built without target_hw.")

    y = VarlenPixelShuffleFn.apply(
        x,
        meta.cu_seqlens,
        meta.grid_hw,
        meta.cu_out,
        meta.hw_out,
        meta.in_len,
        meta.out_len,
        meta.upscale_factor,
        meta.has_target_hw,
        int(mode),
    )
    return y, meta.cu_out, meta.hw_out


def varlen_pixel_unshuffle(
    dy: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    upscale_factor: int = 2,
    target_hw: Optional[torch.Tensor] = None,
    meta: Optional[PixelShuffleMeta] = None,
    mode: int = 0,
) -> torch.Tensor:
    """Inverse rearrange (N_out, C) -> (N_in, r^2*C) in (r, r, C) layout."""
    if upscale_factor < 2:
        raise ValueError(f"upscale_factor must be >= 2, got {upscale_factor}.")
    if mode not in (0, 1):
        raise ValueError(f"mode must be 0 or 1, got {mode}.")

    if meta is None:
        meta = build_pixel_shuffle_meta(
            cu_seqlens=cu_seqlens,
            grid_hw=grid_hw,
            upscale_factor=upscale_factor,
            target_hw=target_hw,
        )
    else:
        if meta.upscale_factor != int(upscale_factor):
            raise ValueError(
                f"PixelShuffleMeta (upscale_factor={meta.upscale_factor}) "
                f"does not match upscale_factor={upscale_factor}."
            )
        if target_hw is not None and not meta.has_target_hw:
            raise ValueError("target_hw was provided, but meta was built without target_hw.")

    dy_fp16 = dy if (dy.dtype == torch.float16 and dy.is_contiguous()) else dy.to(torch.float16).contiguous()
    return torch.ops.varlen_convolution.pixel_shuffle_bwd(
        dy_fp16,
        meta.cu_seqlens,
        meta.grid_hw,
        meta.cu_out,
        meta.hw_out,
        meta.in_len,
        meta.upscale_factor,
        meta.has_target_hw,
        int(mode),
    )


# ---------------------------------------------------------------------------
# nn.Module, ICNR Initialization & Patch <-> RGB Helpers
# ---------------------------------------------------------------------------


class VarlenPixelShuffle(nn.Module):
    """Parameter-free sub-pixel rearrange layer for packed varlen tensors."""

    def __init__(self, upscale_factor: int = 2, mode: int = 0) -> None:
        super().__init__()
        if upscale_factor < 2:
            raise ValueError(f"upscale_factor must be >= 2, got {upscale_factor}.")
        if mode not in (0, 1):
            raise ValueError(f"mode must be 0 or 1, got {mode}.")
        self.upscale_factor = int(upscale_factor)
        self.mode = int(mode)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
        target_hw: Optional[torch.Tensor] = None,
        meta: Optional[PixelShuffleMeta] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return varlen_pixel_shuffle(
            x=x,
            cu_seqlens=cu_seqlens,
            grid_hw=grid_hw,
            upscale_factor=self.upscale_factor,
            target_hw=target_hw,
            meta=meta,
            mode=self.mode,
        )

    def extra_repr(self) -> str:
        return f"upscale_factor={self.upscale_factor}, mode={self.mode}"


def icnr_init_(
    conv_layer: nn.Module,
    upscale_factor: int = 2,
    initializer: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> nn.Module:
    """Initialize a sub-pixel convolution layer with ICNR to prevent checkerboard artifacts."""
    if upscale_factor < 2:
        raise ValueError(f"upscale_factor must be >= 2, got {upscale_factor}.")
    if not hasattr(conv_layer, "weight") or not isinstance(conv_layer.weight, torch.Tensor):
        raise TypeError("conv_layer must have a Tensor 'weight' attribute.")

    init_fn = initializer if initializer is not None else (
        lambda t: nn.init.kaiming_normal_(t, nonlinearity="relu")
    )
    r2 = int(upscale_factor) * int(upscale_factor)
    w = conv_layer.weight

    with torch.no_grad():
        if w.ndim == 2:
            # VarlenConv2d weight layout: (k^2 * D_in, r^2 * C_out) with (r, r, C_out) channel order.
            if w.shape[1] % r2 != 0:
                raise ValueError(
                    f"VarlenConv2d weight out_channels ({w.shape[1]}) must be divisible by r^2 ({r2})."
                )
            c_out = w.shape[1] // r2
            sub_w = torch.empty((w.shape[0], c_out), dtype=torch.float32, device=w.device)
            init_fn(sub_w)
            w.copy_(sub_w.repeat(1, r2).to(dtype=w.dtype))
        elif w.ndim == 4:
            # Standard nn.Conv2d weight layout: (r^2 * C_out, D_in, kH, kW).
            if w.shape[0] % r2 != 0:
                raise ValueError(
                    f"nn.Conv2d weight out_channels ({w.shape[0]}) must be divisible by r^2 ({r2})."
                )
            c_out = w.shape[0] // r2
            sub_w = torch.empty(
                (c_out, w.shape[1], w.shape[2], w.shape[3]),
                dtype=torch.float32,
                device=w.device,
            )
            init_fn(sub_w)
            w.copy_(sub_w.repeat_interleave(r2, dim=0).to(dtype=w.dtype))
        else:
            raise ValueError(f"Unsupported conv_layer.weight ndim={w.ndim}; expected 2 or 4.")

    return conv_layer


def _normalize_rgb_image(img: torch.Tensor) -> torch.Tensor:
    """Normalize an RGB image tensor to shape (3, H, W)."""
    if img.ndim == 4 and img.shape[0] == 1:
        img = img.squeeze(0)
    if img.ndim != 3:
        raise ValueError(f"Expected 3D RGB image (3, H, W) or (H, W, 3), got shape {tuple(img.shape)}.")
    if img.shape[0] == 3:
        return img
    if img.shape[2] == 3:
        return img.permute(2, 0, 1).contiguous()
    raise ValueError(f"Expected RGB image with 3 channels, got shape {tuple(img.shape)}.")


def images_to_varlen_patches(
    images: Sequence[torch.Tensor],
    patch_size: int = 4,
    pad_mode: str = "zero",
    dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a list of variable-size RGB images into (N_total, patch_size^2 * 3) patches."""
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
    if pad_mode not in ("zero", "replicate"):
        raise ValueError(f"pad_mode must be 'zero' or 'replicate', got {pad_mode!r}.")

    p = int(patch_size)
    if len(images) == 0:
        return (
            torch.empty((0, p * p * 3), dtype=dtype),
            torch.zeros((1,), dtype=torch.int32),
            torch.empty((0, 2), dtype=torch.int32),
            torch.empty((0, 2), dtype=torch.int32),
        )

    dev = images[0].device
    patch_chunks: List[torch.Tensor] = []
    cu_list: List[int] = [0]
    grid_list: List[List[int]] = []
    orig_list: List[List[int]] = []

    for raw_img in images:
        img = _normalize_rgb_image(raw_img).to(device=dev)
        h_orig, w_orig = int(img.shape[1]), int(img.shape[2])
        orig_list.append([h_orig, w_orig])

        pad_h = (p - h_orig % p) % p
        pad_w = (p - w_orig % p) % p
        if pad_h > 0 or pad_w > 0:
            if pad_mode == "zero":
                img = F.pad(img, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
            else:
                img = F.pad(img.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)

        h_p = img.shape[1] // p
        w_p = img.shape[2] // p
        # Order (H_p, W_p, py, px, 3) matches K4's (r, r, C) layout with r=patch_size, C=3.
        patches = (
            img.view(3, h_p, p, w_p, p)
            .permute(1, 3, 2, 4, 0)
            .contiguous()
            .view(h_p * w_p, p * p * 3)
            .to(dtype=dtype)
        )
        patch_chunks.append(patches)
        grid_list.append([h_p, w_p])
        cu_list.append(cu_list[-1] + h_p * w_p)

    x_packed = torch.cat(patch_chunks, dim=0).contiguous()
    cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=dev)
    grid_hw = torch.tensor(grid_list, dtype=torch.int32, device=dev)
    orig_hw = torch.tensor(orig_list, dtype=torch.int32, device=dev)
    return x_packed, cu_seqlens, grid_hw, orig_hw


def varlen_patches_to_images(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    grid_hw: torch.Tensor,
    patch_size: int = 4,
    orig_hw: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    """Unpack (N_total, patch_size^2 * 3) patches back into a list of RGB images (3, H_i, W_i)."""
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
    p = int(patch_size)
    expected_dim = p * p * 3
    if x.ndim != 2 or x.shape[1] != expected_dim:
        raise ValueError(f"Expected x shape (N, {expected_dim}), got {tuple(x.shape)}.")

    b_size = int(grid_hw.shape[0])
    cu_cpu = cu_seqlens.detach().cpu().tolist()
    hw_cpu = grid_hw.detach().cpu().tolist()
    orig_cpu = orig_hw.detach().cpu().tolist() if orig_hw is not None else None

    out_images: List[torch.Tensor] = []
    for b in range(b_size):
        start, end = int(cu_cpu[b]), int(cu_cpu[b + 1])
        h_p, w_p = int(hw_cpu[b][0]), int(hw_cpu[b][1])
        patches = x[start:end]
        img = (
            patches.view(h_p, w_p, p, p, 3)
            .permute(4, 0, 2, 1, 3)
            .contiguous()
            .view(3, h_p * p, w_p * p)
        )
        if orig_cpu is not None:
            h_orig, w_orig = int(orig_cpu[b][0]), int(orig_cpu[b][1])
            img = img[:, :h_orig, :w_orig].contiguous()
        out_images.append(img)

    return out_images
