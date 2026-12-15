from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from varlen_convolution import PatchEmbed, VarlenConv2d

try:
    from vision_deltanet import VisionDeltaBlock
except ImportError:  # pragma: no cover - optional external dependency
    VisionDeltaBlock = None

try:
    from varlen_transformer import VarlenCrossAttention1D
except ImportError:  # pragma: no cover - optional external dependency
    VarlenCrossAttention1D = None


class HierarchicalVarlenVisionNet(nn.Module):
    """Hierarchical varlen vision network combining VarlenConv2d, VisionDeltaBlock, and VarlenCrossAttention1D."""

    def __init__(
        self,
        num_classes: int = 32,
        tile_mode: int = 0,
        stem_bk_mode: int = 0,
    ) -> None:
        super().__init__()
        if VisionDeltaBlock is None:
            raise ImportError(
                "vision_deltanet is required for HierarchicalVarlenVisionNet. "
                "Install Vision-Gated-DeltaNet before instantiating this model."
            )
        if VarlenCrossAttention1D is None:
            raise ImportError(
                "varlen_transformer is required for HierarchicalVarlenVisionNet. "
                "Install Varlen-Attention before instantiating this model."
            )

        # Stem: packed 4x4x3 patches (D_in=48) -> D=64
        self.stem = PatchEmbed(
            out_channels=64,
            kernel_size=3,
            in_channels=48,
            tile_mode=tile_mode,
            stem_bk_mode=stem_bk_mode,
        )
        self.stem_norm = nn.LayerNorm(64)

        # Stage 1: local 2D varlen conv + Vision-Gated-DeltaNet block
        self.stage1_conv = VarlenConv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            stride=1,
            tile_mode=tile_mode,
        )
        self.stage1_norm = nn.LayerNorm(64)
        self.stage1_gdn = VisionDeltaBlock(
            d_model=64,
            num_q_heads=2,
            num_kv_heads=1,
            d_k=64,
            d_v=64,
            chunk_size=64,
            conv_size=4,
            hidden_dim=128,
        )

        # Downscale: stride-2 varlen conv (64 -> 128)
        self.downscale = VarlenConv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=2,
            tile_mode=tile_mode,
        )
        self.down_norm = nn.LayerNorm(128)

        # Stage 2: SRA spatial-reduction context conv (stride=2) + cross-attention
        self.sra_conv = VarlenConv2d(
            in_channels=128,
            out_channels=128,
            kernel_size=3,
            stride=2,
            tile_mode=tile_mode,
        )
        self.sra_norm = nn.LayerNorm(128)
        self.stage2_cross_attn = VarlenCrossAttention1D(
            d_model=128,
            num_heads_q=2,
            num_heads_kv=1,
            context_dim=128,
        )

        self.head_norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, num_classes, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_hw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Stem
        x1, cu1, hw1 = self.stem(x, cu_seqlens, grid_hw)
        x1 = self.stem_norm(x1)

        # 2. Stage 1
        s1_c, cu1, hw1 = self.stage1_conv(x1, cu1, hw1)
        x1 = x1 + self.stage1_norm(s1_c)
        x1 = self.stage1_gdn(x1, cu_seqlens=cu1, grid_hw=hw1)

        # 3. Downscale (stride=2)
        x2, cu2, hw2 = self.downscale(x1, cu1, hw1)
        x2 = self.down_norm(x2)

        # 4. Stage 2 SRA Cross-Attention: x_q = X, x_kv = Conv_s2(X)
        x_kv, cu_kv, _ = self.sra_conv(x2, cu2, hw2)
        x_kv = self.sra_norm(x_kv)
        x2_attn = self.stage2_cross_attn(
            x_q=x2,
            x_kv=x_kv,
            cu_seqlens_q=cu2,
            cu_seqlens_k=cu_kv,
        )

        # 5. Classification / token head
        out = self.head_norm(x2 + x2_attn)
        logits = self.head(out)
        return logits, cu2, hw2


def run_smoke_check(device: Optional[str] = None) -> None:
    """Run a quick forward/backward smoke test when all dependencies are present."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev != "cuda":
        raise RuntimeError("CUDA is required to run HierarchicalVarlenVisionNet.")

    hw_list = [(32, 48), (64, 48), (24, 36)]
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)

    x = (torch.randn((cu[-1], 48), device="cuda", dtype=torch.float16) * 0.5).requires_grad_(True)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device="cuda")
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device="cuda")

    model = HierarchicalVarlenVisionNet(num_classes=16).to(device="cuda", dtype=torch.float16)
    logits, cu_out, hw_out = model(x, cu_seqlens, grid_hw)
    loss = logits.float().pow(2).mean()
    loss.backward()
    print(
        f"Smoke OK | logits={tuple(logits.shape)} | cu_out={cu_out.tolist()} | "
        f"hw_out={hw_out.tolist()} | loss={loss.item():.6f}"
    )


if __name__ == "__main__":
    run_smoke_check()
