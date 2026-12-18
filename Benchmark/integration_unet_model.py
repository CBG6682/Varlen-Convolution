"""Hierarchical Encoder-Decoder U-Net combining K1-K4, Vision-GDN, and Varlen-Attention."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from varlen_convolution import PatchEmbed, VarlenConv2d, VarlenPixelShuffle, icnr_init_

try:
    from vision_deltanet import VisionDeltaBlock
except ImportError:  # pragma: no cover - optional external dependency
    VisionDeltaBlock = None

try:
    from varlen_transformer import VarlenCrossAttention1D
except ImportError:  # pragma: no cover - optional external dependency
    VarlenCrossAttention1D = None


class HierarchicalVarlenUNet(nn.Module):
    """Encoder-Decoder U-Net using K1-K4 varlen conv/pixel-shuffle, VisionDeltaBlock, and VarlenCrossAttention1D."""

    def __init__(
        self,
        in_channels: int = 48,
        base_channels: int = 64,
        out_channels: int = 48,
        fuse: str = "add",
        tile_mode: int = 0,
        stem_bk_mode: int = 0,
        pixel_shuffle_mode: int = 0,
    ) -> None:
        super().__init__()
        if VisionDeltaBlock is None:
            raise ImportError(
                "vision_deltanet is required for HierarchicalVarlenUNet. "
                "Install Vision-Gated-DeltaNet before instantiating this model."
            )
        if VarlenCrossAttention1D is None:
            raise ImportError(
                "varlen_transformer is required for HierarchicalVarlenUNet. "
                "Install Varlen-Attention before instantiating this model."
            )
        if fuse not in ("add", "concat_linear"):
            raise ValueError(f"Unsupported fuse mode: {fuse!r}; expected 'add' or 'concat_linear'.")
        if base_channels % 64 != 0:
            raise ValueError(f"base_channels must be a multiple of 64 for attention/deltanet heads, got {base_channels}.")

        self.fuse = fuse
        c1 = base_channels
        c2 = base_channels * 2
        heads_s1 = c1 // 64
        heads_s2 = c2 // 64

        # Encoder Stage 1: PatchEmbed + local VarlenConv2d + VisionDeltaBlock
        self.patch_embed = PatchEmbed(
            out_channels=c1,
            kernel_size=3,
            in_channels=in_channels,
            tile_mode=tile_mode,
            stem_bk_mode=stem_bk_mode,
        )
        self.enc1_conv = VarlenConv2d(c1, c1, kernel_size=3, stride=1, tile_mode=tile_mode)
        self.enc1_delta = VisionDeltaBlock(
            d_model=c1,
            num_q_heads=heads_s1,
            num_kv_heads=heads_s1,
            d_k=64,
            d_v=64,
        )

        # Downscale -> Encoder Stage 2: SRA-style VarlenCrossAttention1D + VisionDeltaBlock
        self.down_conv = VarlenConv2d(c1, c2, kernel_size=3, stride=2, tile_mode=tile_mode)
        self.enc2_ctx_conv = VarlenConv2d(c2, c2, kernel_size=3, stride=2, tile_mode=tile_mode)
        self.enc2_xattn = VarlenCrossAttention1D(
            d_model=c2,
            num_heads_q=heads_s2,
            num_heads_kv=heads_s2,
            context_dim=c2,
        )
        self.enc2_delta = VisionDeltaBlock(
            d_model=c2,
            num_q_heads=heads_s2,
            num_kv_heads=heads_s2,
            d_k=64,
            d_v=64,
        )

        # Decoder: ICNR-initialized sub-pixel conv + K4 VarlenPixelShuffle with target_hw=hw_skip
        self.up_conv = VarlenConv2d(c2, 4 * c1, kernel_size=3, stride=1, tile_mode=tile_mode)
        icnr_init_(self.up_conv, upscale_factor=2)
        self.pixel_shuffle = VarlenPixelShuffle(upscale_factor=2, mode=pixel_shuffle_mode)

        self.fuse_proj = nn.Linear(2 * c1, c1, bias=False) if self.fuse == "concat_linear" else None
        self.dec_refine = VarlenConv2d(c1, c1, kernel_size=3, stride=1, tile_mode=tile_mode)
        self.head = nn.Linear(c1, out_channels, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Stage 1
        x1, cu1, hw1 = self.patch_embed(x, cu_seqlens, grid_hw)
        x1_conv, cu1, hw1 = self.enc1_conv(F.gelu(x1), cu1, hw1)
        x1 = x1 + x1_conv
        x_skip = x1 + self.enc1_delta(x1, cu_seqlens=cu1, grid_hw=hw1)

        # Downscale -> Stage 2
        x2, cu2, hw2 = self.down_conv(x_skip, cu1, hw1)
        ctx2, cu_ctx2, _ = self.enc2_ctx_conv(F.gelu(x2), cu2, hw2)
        x2 = x2 + self.enc2_xattn(x2, ctx2, cu2, cu_ctx2)
        x2 = x2 + self.enc2_delta(x2, cu_seqlens=cu2, grid_hw=hw2)

        # Upscale and align to skip resolution hw1 via K4 target_hw
        up_feat, cu_up, hw_up = self.up_conv(x2, cu2, hw2)
        x_up, cu_out, hw_out = self.pixel_shuffle(up_feat, cu_up, hw_up, target_hw=hw1)

        if self.fuse == "add":
            x_fused = x_up + x_skip
        else:
            x_fused = self.fuse_proj(torch.cat([x_up, x_skip], dim=-1))

        x_dec_conv, cu_dec, hw_dec = self.dec_refine(F.gelu(x_fused), cu_out, hw_out)
        x_dec = x_fused + x_dec_conv
        out = self.head(x_dec)
        return out, cu_dec, hw_dec
