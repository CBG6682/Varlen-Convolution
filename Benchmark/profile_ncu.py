from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import torch

import varlen_convolution  # noqa: F401 - registers torch.ops.varlen_convolution
from varlen_convolution import build_meta

CONFIGS: Dict[str, dict] = {
    "stem_k3": {
        "op": "fwd",
        "d_in": 48,
        "d_out": 64,
        "k_size": 3,
        "stride": 1,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
    "s1_k3_d128": {
        "op": "fwd",
        "d_in": 128,
        "d_out": 128,
        "k_size": 3,
        "stride": 1,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
    "s1_k7_d256": {
        "op": "fwd",
        "d_in": 256,
        "d_out": 256,
        "k_size": 7,
        "stride": 1,
        "hw_list": [(64, 64), (96, 128), (128, 128), (80, 96)],
    },
    "s2_k3_d128": {
        "op": "fwd",
        "d_in": 64,
        "d_out": 128,
        "k_size": 3,
        "stride": 2,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
    "bwd_s1_k3": {
        "op": "dgrad",
        "d_in": 128,
        "d_out": 128,
        "k_size": 3,
        "stride": 1,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
    "bwd_s2_k3": {
        "op": "dgrad",
        "d_in": 64,
        "d_out": 128,
        "k_size": 3,
        "stride": 2,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
    "wgrad_s1_k3": {
        "op": "wgrad",
        "d_in": 128,
        "d_out": 128,
        "k_size": 3,
        "stride": 1,
        "hw_list": [(128, 128), (192, 256), (256, 256), (160, 192)],
    },
}


def make_meta_tensors(
    hw_list: List[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)
    return cu_seqlens, grid_hw


def run_target(
    config_name: str,
    tile_mode: int,
    k_order: int,
    stem_bk_mode: int,
    split_k: int,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for Nsight Compute profiling.")

    cfg = CONFIGS[config_name]
    device = torch.device("cuda")
    torch.manual_seed(42)

    d_in: int = cfg["d_in"]
    d_out: int = cfg["d_out"]
    k_size: int = cfg["k_size"]
    stride: int = cfg["stride"]
    op_kind: str = cfg["op"]

    cu_seqlens, grid_hw = make_meta_tensors(cfg["hw_list"], device)
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)

    x = torch.randn((meta.in_len, d_in), device=device, dtype=torch.float16)
    weight = torch.randn((k_size * k_size * d_in, d_out), device=device, dtype=torch.float16)
    dy = torch.randn((meta.out_len, d_out), device=device, dtype=torch.float16)

    def invoke() -> torch.Tensor:
        if op_kind == "fwd":
            return torch.ops.varlen_convolution.fwd(
                x,
                weight,
                meta.cu_seqlens,
                meta.grid_hw,
                meta.cu_out,
                meta.hw_out,
                meta.cu_tiles_fwd,
                meta.out_len,
                meta.num_tiles_fwd,
                k_size,
                stride,
                tile_mode,
                k_order,
                stem_bk_mode,
            )
        if op_kind == "dgrad":
            p00, p01, p10, p11 = meta.num_tiles_parity
            return torch.ops.varlen_convolution.dgrad(
                dy,
                weight,
                meta.cu_seqlens,
                meta.grid_hw,
                meta.cu_out,
                meta.hw_out,
                meta.cu_tiles_fwd,
                meta.cu_tiles_dgrad_parity,
                meta.in_len,
                meta.num_tiles_fwd,
                p00,
                p01,
                p10,
                p11,
                k_size,
                stride,
                tile_mode,
            )
        if op_kind == "wgrad":
            return torch.ops.varlen_convolution.wgrad(
                x,
                dy,
                meta.cu_seqlens,
                meta.grid_hw,
                meta.cu_out,
                meta.hw_out,
                k_size,
                stride,
                split_k,
            )
        raise ValueError(f"Unsupported op_kind: {op_kind}")

    # 1 warmup iteration
    _ = invoke()
    torch.cuda.synchronize()

    # 1 target iteration for Nsight Compute (!ncu)
    torch.cuda.nvtx.range_push(f"ncu_target_{config_name}")
    out = invoke()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    print(
        f"NCU Target Done | config={config_name} | op={op_kind} | "
        f"in_len={meta.in_len} | out_len={meta.out_len} | out_shape={tuple(out.shape)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-target launcher for Nsight Compute (ncu).")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        choices=sorted(CONFIGS.keys()),
        help="Target kernel configuration to profile.",
    )
    parser.add_argument("--tile-mode", type=int, default=0, choices=[0, 1])
    parser.add_argument("--k-order", type=int, default=0, choices=[0, 1])
    parser.add_argument("--stem-bk-mode", type=int, default=0, choices=[0, 1])
    parser.add_argument("--split-k", type=int, default=0)
    args = parser.parse_args()

    run_target(
        config_name=args.config,
        tile_mode=args.tile_mode,
        k_order=args.k_order,
        stem_bk_mode=args.stem_bk_mode,
        split_k=args.split_k,
    )


if __name__ == "__main__":
    main()
