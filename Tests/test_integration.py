from typing import List, Sequence, Tuple

import pytest
import torch
import torch.nn as nn

from varlen_convolution import PatchEmbed, VarlenConv2d

vision_deltanet = pytest.importorskip(
    "vision_deltanet",
    reason="vision_deltanet is not installed; skipping integration test.",
)
varlen_transformer = pytest.importorskip(
    "varlen_transformer",
    reason="varlen_transformer is not installed; skipping integration test.",
)

VisionDeltaBlock = vision_deltanet.VisionDeltaBlock
VarlenCrossAttention1D = varlen_transformer.VarlenCrossAttention1D

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device is required to execute varlen_convolution integration tests.",
)


# ---------------------------------------------------------------------------
# 2-Stage Hierarchical Vision Network (VarlenConv2d + VisionGDN + VarlenAttn)
# ---------------------------------------------------------------------------


class TwoStageHierarchicalVisionNet(nn.Module):
    """2-stage varlen vision backbone combining VarlenConv2d, VisionDeltaBlock, and VarlenCrossAttention1D."""

    def __init__(self, num_classes: int = 32) -> None:
        super().__init__()
        self.stem = PatchEmbed(out_channels=64, kernel_size=3, in_channels=48)
        self.stem_norm = nn.LayerNorm(64)

        self.stage1_conv = VarlenConv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)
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

        self.downscale = VarlenConv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2)
        self.down_norm = nn.LayerNorm(128)

        # SRA-style spatial-reduction context branch + cross-attention.
        self.sra_conv = VarlenConv2d(in_channels=128, out_channels=128, kernel_size=3, stride=2)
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
        x1, cu1, hw1 = self.stem(x, cu_seqlens, grid_hw)
        x1 = self.stem_norm(x1)

        s1_c, cu1, hw1 = self.stage1_conv(x1, cu1, hw1)
        x1 = x1 + self.stage1_norm(s1_c)
        x1 = self.stage1_gdn(x1, cu_seqlens=cu1, grid_hw=hw1)

        x2, cu2, hw2 = self.downscale(x1, cu1, hw1)
        x2 = self.down_norm(x2)

        x_kv, cu_kv, _ = self.sra_conv(x2, cu2, hw2)
        x_kv = self.sra_norm(x_kv)

        x2_attn = self.stage2_cross_attn(
            x_q=x2,
            x_kv=x_kv,
            cu_seqlens_q=cu2,
            cu_seqlens_k=cu_kv,
        )
        out = self.head_norm(x2 + x2_attn)
        logits = self.head(out)
        return logits, cu2, hw2


def make_patch_batch(
    hw_list: Sequence[Tuple[int, int]],
    in_channels: int = 48,
    seed: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate packed patch tokens (L, 48) fp16 with cu_seqlens and grid_hw."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    total_l = cu[-1]

    x_cpu = torch.randn((total_l, in_channels), generator=gen, dtype=torch.float32) * 0.5
    x = x_cpu.to(device="cuda", dtype=torch.float16)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device="cuda")
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device="cuda")
    return x, cu_seqlens, grid_hw


# ---------------------------------------------------------------------------
# End-to-End Forward / Backward / Optimizer Integration Tests
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize(
    "hw_list",
    [
        [(32, 48), (64, 48), (24, 36)],
        [(17, 25), (31, 19), (9, 13)],
    ],
)
def test_hierarchical_varlen_forward_backward_step(hw_list: List[Tuple[int, int]]) -> None:
    if hasattr(varlen_transformer, "HAS_CUDA_EXT") and not varlen_transformer.HAS_CUDA_EXT:
        pytest.skip("varlen_transformer CUDA extension is not compiled; skipping GPU integration test.")

    torch.manual_seed(0)
    model = TwoStageHierarchicalVisionNet(num_classes=16).to(device="cuda", dtype=torch.float16)
    # Use eps=1e-4 because default eps=1e-8 underflows to 0.0 in pure FP16, causing division by zero.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, eps=1e-4)

    x, cu_seqlens, grid_hw = make_patch_batch(hw_list, in_channels=48)
    x = x.detach().requires_grad_(True)

    # Run two full forward + backward + optimizer steps to verify stability.
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None

        logits, cu_out, hw_out = model(x, cu_seqlens, grid_hw)
        expected_hw = [[(h + 1) // 2, (w + 1) // 2] for h, w in hw_list]
        assert hw_out.tolist() == expected_hw
        expected_len = sum(h * w for h, w in expected_hw)
        assert logits.shape == (expected_len, 16)
        assert cu_out[-1].item() == expected_len
        assert torch.isfinite(logits).all(), f"Non-finite logits at step {step}"

        loss = logits.float().pow(2).mean()
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        loss.backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all(), f"Non-finite input grad at step {step}"
        assert x.grad.abs().max().item() < 1e4, f"Exploding input grad at step {step}"

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, f"Missing gradient for {name} at step {step}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name} at step {step}"
            max_grad = param.grad.abs().max().item()
            assert max_grad < 1e4, f"Gradient explosion in {name} at step {step}: max={max_grad}"

        optimizer.step()

        for name, param in model.named_parameters():
            assert torch.isfinite(param).all(), f"Non-finite weight in {name} after step {step}"
