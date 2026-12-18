"""End-to-end Encoder-Decoder U-Net integration tests for K4 with Vision-GDN and Varlen-Attention."""

from __future__ import annotations

from typing import List, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

vision_deltanet = pytest.importorskip(
    "vision_deltanet", reason="vision_deltanet package is required for U-Net integration test"
)
varlen_transformer = pytest.importorskip(
    "varlen_transformer", reason="varlen_transformer package is required for U-Net integration test"
)

from varlen_convolution import PatchEmbed, VarlenConv2d, VarlenPixelShuffle, icnr_init_
from varlen_transformer import VarlenCrossAttention1D
from vision_deltanet import VisionDeltaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for U-Net integration test")


class _FallbackHierarchicalVarlenUNet(nn.Module):
    """Hierarchical Encoder-Decoder U-Net combining K1-K4, VisionDeltaBlock, and VarlenCrossAttention1D."""

    def __init__(self, fuse: str = "add") -> None:
        super().__init__()
        if fuse not in ("add", "concat_linear"):
            raise ValueError(f"Unsupported fuse mode: {fuse!r}")
        self.fuse = fuse

        # Encoder
        self.patch_embed = PatchEmbed(out_channels=64, kernel_size=3, in_channels=48)
        self.enc1_conv = VarlenConv2d(64, 64, kernel_size=3, stride=1)
        self.enc1_delta = VisionDeltaBlock(d_model=64, num_q_heads=1, num_kv_heads=1, d_k=64, d_v=64)

        self.down_conv = VarlenConv2d(64, 128, kernel_size=3, stride=2)
        self.enc2_ctx_conv = VarlenConv2d(128, 128, kernel_size=3, stride=2)
        self.enc2_xattn = VarlenCrossAttention1D(d_model=128, num_heads_q=2, num_heads_kv=2, context_dim=128)
        self.enc2_delta = VisionDeltaBlock(d_model=128, num_q_heads=2, num_kv_heads=2, d_k=64, d_v=64)

        # Decoder
        self.up_conv = VarlenConv2d(128, 4 * 64, kernel_size=3, stride=1)
        icnr_init_(self.up_conv, upscale_factor=2)
        self.pixel_shuffle = VarlenPixelShuffle(upscale_factor=2)

        if self.fuse == "concat_linear":
            self.fuse_proj = nn.Linear(128, 64, bias=False)
        else:
            self.fuse_proj = None

        self.dec_refine = VarlenConv2d(64, 64, kernel_size=3, stride=1)
        self.head = nn.Linear(64, 48, bias=True)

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

        # Upscale with exact target_hw=hw1 (skip resolution)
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


def _build_unet(fuse: str) -> nn.Module:
    try:
        from Benchmark.integration_unet_model import HierarchicalVarlenUNet  # type: ignore

        return HierarchicalVarlenUNet(fuse=fuse)
    except ImportError:
        return _FallbackHierarchicalVarlenUNet(fuse=fuse)


def _make_patch_batch(
    hw_list: List[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    n_tok = cu[-1]
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)
    x = torch.randn((n_tok, 48), dtype=torch.float16, device=device) * 0.5
    target = torch.randn((n_tok, 48), dtype=torch.float16, device=device) * 0.5
    return x, target, cu_seqlens, grid_hw


@pytest.mark.parametrize("fuse", ["add", "concat_linear"])
@pytest.mark.parametrize(
    "hw_list",
    [
        [(16, 16), (24, 32)],                  # Even patch grids
        [(17, 23), (11, 15)],                  # Odd patch grids
        [(17, 23), (32, 48), (5, 7)],          # Mixed even/odd/small patch grids
    ],
)
def test_hierarchical_varlen_unet_training_loop(fuse: str, hw_list: List[Tuple[int, int]]) -> None:
    device = torch.device("cuda")
    torch.manual_seed(2026)

    model = _build_unet(fuse=fuse).to(device=device, dtype=torch.float16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, eps=1e-4)
    loss_scale = 1024.0

    x, target, cu, grid_hw = _make_patch_batch(hw_list, device)
    mem_history: List[int] = []

    for step in range(5):
        optimizer.zero_grad(set_to_none=True)

        k4_grad_seen = False
        hook_handle = None
        if step == 0:
            def _k4_bwd_hook(_module, grad_input, grad_output):
                nonlocal k4_grad_seen
                g_in = [g for g in grad_input if g is not None]
                g_out = [g for g in grad_output if g is not None]
                assert len(g_in) > 0 and len(g_out) > 0, "Missing K4 backward gradients"
                for g in (*g_in, *g_out):
                    assert torch.isfinite(g).all(), "Non-finite grad in pixel_shuffle"
                assert any(g.abs().max().item() > 0.0 for g in g_in), "Zero grad_input in pixel_shuffle"
                assert any(g.abs().max().item() > 0.0 for g in g_out), "Zero grad_output in pixel_shuffle"
                k4_grad_seen = True

            hook_handle = model.pixel_shuffle.register_full_backward_hook(_k4_bwd_hook)

        try:
            out, cu_out, hw_out = model(x, cu, grid_hw)
            assert out.shape == target.shape
            assert torch.equal(cu_out, cu)
            assert torch.equal(hw_out, grid_hw)
            assert torch.isfinite(out).all(), f"Non-finite output at step {step}"

            loss = F.mse_loss(out.float(), target.float())
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            (loss * loss_scale).backward()
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        # Verify finite, non-zero gradients across all architectural blocks on step 0.
        if step == 0:
            assert k4_grad_seen, "Backward hook on pixel_shuffle (K4) did not fire"
            required_blocks = {
                "patch_embed": model.patch_embed,
                "enc1_conv": model.enc1_conv,
                "enc1_delta": model.enc1_delta,
                "down_conv": model.down_conv,
                "enc2_ctx_conv": model.enc2_ctx_conv,
                "enc2_xattn": model.enc2_xattn,
                "enc2_delta": model.enc2_delta,
                "up_conv": model.up_conv,
                "dec_refine": model.dec_refine,
                "head": model.head,
            }
            for name, mod in required_blocks.items():
                grads = [p.grad for p in mod.parameters() if p.grad is not None]
                assert len(grads) > 0, f"No gradients in {name}"
                for g in grads:
                    assert torch.isfinite(g).all(), f"Non-finite grad in {name}"
                assert any(g.abs().max().item() > 0.0 for g in grads), f"Zero grad in {name}"

        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(loss_scale)

        optimizer.step()
        torch.cuda.synchronize()
        mem_history.append(torch.cuda.memory_allocated(device))

    # Allocated VRAM should stabilize after step 1 (AdamW state allocation) and not leak.
    assert mem_history[-1] <= mem_history[1] + 65536
