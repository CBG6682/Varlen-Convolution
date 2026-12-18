"""Single-target profiling script for Nsight Compute (ncu) on K4 VarlenPixelShuffle kernels."""

from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch

import varlen_convolution  # noqa: F401 - registers torch.ops.varlen_convolution
from varlen_convolution import build_pixel_shuffle_meta

CONFIGS: Dict[str, dict] = {
    "r2_c16": {
        "op": "fwd",
        "r": 2,
        "c_out": 16,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
        "use_target_hw": False,
    },
    "r2_c64": {
        "op": "fwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
        "use_target_hw": False,
    },
    "r4_c32": {
        "op": "fwd",
        "r": 4,
        "c_out": 32,
        "hw_list": [(64, 64), (96, 128), (128, 128), (80, 96)],
        "use_target_hw": False,
    },
    "r2_c64_target_hw": {
        "op": "fwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
        "use_target_hw": True,
    },
    "r2_c64_b_small": {
        "op": "fwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(17, 23), (32, 48), (11, 15), (24, 32)],
        "use_target_hw": True,
    },
    "r2_c64_b_large": {
        "op": "fwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(64, 64)] * 32,
        "use_target_hw": False,
    },
    "bwd_r2_c64": {
        "op": "bwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
        "use_target_hw": False,
    },
    "bwd_r2_c64_target_hw": {
        "op": "bwd",
        "r": 2,
        "c_out": 64,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
        "use_target_hw": True,
    },
}


def make_meta_tensors(
    hw_list: List[Tuple[int, int]],
    r: int,
    use_target_hw: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)
    if not use_target_hw:
        return cu_seqlens, grid_hw, None

    target = [[max(1, h * r - (idx % r)), max(1, w * r - ((idx + 1) % r))] for idx, (h, w) in enumerate(hw_list)]
    target_hw = torch.tensor(target, dtype=torch.int32, device=device)
    return cu_seqlens, grid_hw, target_hw


def run_target(config_name: str, mode: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for Nsight Compute profiling.")

    cfg = CONFIGS[config_name]
    device = torch.device("cuda")
    torch.manual_seed(42)

    r: int = cfg["r"]
    c_out: int = cfg["c_out"]
    d_in: int = r * r * c_out
    op_kind: str = cfg["op"]

    cu_seqlens, grid_hw, target_hw = make_meta_tensors(
        cfg["hw_list"],
        r=r,
        use_target_hw=cfg["use_target_hw"],
        device=device,
    )
    meta = build_pixel_shuffle_meta(
        cu_seqlens=cu_seqlens,
        grid_hw=grid_hw,
        upscale_factor=r,
        target_hw=target_hw,
    )

    x = torch.randn((meta.in_len, d_in), device=device, dtype=torch.float16)
    dy = torch.randn((meta.out_len, c_out), device=device, dtype=torch.float16)

    def invoke() -> torch.Tensor:
        if op_kind == "fwd":
            return torch.ops.varlen_convolution.pixel_shuffle_fwd(
                x,
                meta.cu_seqlens,
                meta.grid_hw,
                meta.cu_out,
                meta.hw_out,
                meta.out_len,
                meta.upscale_factor,
                meta.has_target_hw,
                mode,
            )
        return torch.ops.varlen_convolution.pixel_shuffle_bwd(
            dy,
            meta.cu_seqlens,
            meta.grid_hw,
            meta.cu_out,
            meta.hw_out,
            meta.in_len,
            meta.upscale_factor,
            meta.has_target_hw,
            mode,
        )

    # 1 warmup + 1 target launch for clean Nsight Compute capture
    _ = invoke()
    torch.cuda.synchronize()
    _ = invoke()
    torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-target Nsight Compute (ncu) driver for K4 VarlenPixelShuffle.")
    parser.add_argument(
        "--config",
        type=str,
        default="r2_c64",
        choices=sorted(CONFIGS.keys()),
        help="Target K4 profiling configuration.",
    )
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1], help="Kernel mode: 0=Input-row, 1=Output-gather.")
    parser.add_argument("--list-configs", action="store_true", help="Print available profiling configs and exit.")
    args = parser.parse_args()

    if args.list_configs:
        for name, cfg in CONFIGS.items():
            print(f"{name}: {cfg}")
        return

    run_target(config_name=args.config, mode=args.mode)


if __name__ == "__main__":
    main()
