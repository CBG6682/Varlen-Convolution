from __future__ import annotations

import argparse
import json
import os
import statistics
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from varlen_convolution import build_meta, varlen_conv2d, weight_to_torch

DEFAULT_MIXED_HW: List[Tuple[int, int]] = [
    (64, 96),
    (128, 160),
    (224, 224),
    (256, 256),
    (320, 384),
    (448, 320),
    (160, 128),
    (384, 288),
]


def make_varlen_inputs(
    hw_list: Sequence[Tuple[int, int]],
    d_in: int,
    d_out: int,
    k_size: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[torch.Tensor],
    torch.Tensor,
]:
    """Create packed varlen inputs and equivalent per-image NCHW inputs."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    total_l = cu[-1]

    x_packed = (torch.randn((total_l, d_in), generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.float16
    )
    w_flat = (
        torch.randn((k_size * k_size * d_in, d_out), generator=gen, dtype=torch.float32) * 0.1
    ).to(device=device, dtype=torch.float16)

    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)

    imgs_nchw: List[torch.Tensor] = []
    for idx, (h, w) in enumerate(hw_list):
        sl = x_packed[cu[idx] : cu[idx + 1]]
        img = sl.view(1, h, w, d_in).permute(0, 3, 1, 2).contiguous()
        imgs_nchw.append(img)

    w_oihw = weight_to_torch(w_flat, k_size, d_in, d_out).contiguous()
    return x_packed, w_flat, cu_seqlens, grid_hw, imgs_nchw, w_oihw


def compute_conv_flops(
    hw_list: Sequence[Tuple[int, int]],
    d_in: int,
    d_out: int,
    k_size: int,
    stride: int,
    include_bwd: bool,
) -> int:
    """Compute exact MAC*2 FLOPs for varlen 2D convolution (Fwd=1x, Fwd+Bwd=3x)."""
    total_out_tokens = 0
    for h, w in hw_list:
        ho = h if stride == 1 else (h + 1) // 2
        wo = w if stride == 1 else (w + 1) // 2
        total_out_tokens += ho * wo
    fwd_flops = 2 * total_out_tokens * (k_size * k_size * d_in) * d_out
    return fwd_flops * 3 if include_bwd else fwd_flops


def measure_cuda(
    fn: Callable[[], None],
    warmup: int,
    iters: int,
    flops: int,
) -> Dict[str, float]:
    """Measure median latency (ms), TFLOPs, and peak VRAM (MB) via CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_events[i].record()
        fn()
        end_events[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    median_ms = float(statistics.median(times_ms))
    peak_bytes = max(torch.cuda.max_memory_allocated() - base_alloc, 0)
    peak_mb = peak_bytes / (1024.0 * 1024.0)
    tflops = (flops / (median_ms * 1e-3)) / 1e12 if median_ms > 0 else 0.0

    return {
        "latency_ms": median_ms,
        "tflops": tflops,
        "peak_vram_mb": peak_mb,
    }


def bench_single_config(
    hw_list: Sequence[Tuple[int, int]],
    d_in: int,
    d_out: int,
    k_size: int,
    stride: int,
    warmup: int,
    iters: int,
    include_compile: bool = False,
    tile_mode: int = 0,
    stem_bk_mode: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Benchmark varlen_conv2d and PyTorch baselines for one configuration."""
    device = torch.device("cuda")
    pad = k_size // 2

    x_packed, w_flat, cu_seqlens, grid_hw, imgs_nchw, w_oihw = make_varlen_inputs(
        hw_list, d_in, d_out, k_size, device
    )
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)

    fwd_flops = compute_conv_flops(hw_list, d_in, d_out, k_size, stride, include_bwd=False)
    fb_flops = compute_conv_flops(hw_list, d_in, d_out, k_size, stride, include_bwd=True)

    results: Dict[str, Dict[str, float]] = {}

    # 1. Custom Varlen-Convolution (Forward & Fwd+Bwd)
    def varlen_fwd() -> None:
        with torch.no_grad():
            _ = varlen_conv2d(
                x_packed,
                w_flat,
                cu_seqlens,
                grid_hw,
                k_size=k_size,
                stride=stride,
                meta=meta,
                tile_mode=tile_mode,
                stem_bk_mode=stem_bk_mode,
            )

    x_req = x_packed.detach().clone().requires_grad_(True)
    w_req = w_flat.detach().clone().requires_grad_(True)

    def varlen_fwd_bwd() -> None:
        x_req.grad = None
        w_req.grad = None
        y, _, _ = varlen_conv2d(
            x_req,
            w_req,
            cu_seqlens,
            grid_hw,
            k_size=k_size,
            stride=stride,
            meta=meta,
            tile_mode=tile_mode,
            stem_bk_mode=stem_bk_mode,
        )
        y.sum().backward()

    results["varlen_fwd"] = measure_cuda(varlen_fwd, warmup, iters, fwd_flops)
    results["varlen_fwd_bwd"] = measure_cuda(varlen_fwd_bwd, warmup, iters, fb_flops)

    # 2. PyTorch Per-Image Loop FP16
    def loop_fwd() -> None:
        with torch.no_grad():
            for img in imgs_nchw:
                _ = F.conv2d(img, w_oihw, padding=pad, stride=stride)

    imgs_req = [img.detach().clone().requires_grad_(True) for img in imgs_nchw]
    w_oihw_req = w_oihw.detach().clone().requires_grad_(True)

    def loop_fwd_bwd() -> None:
        w_oihw_req.grad = None
        loss = torch.zeros((), device=device, dtype=torch.float32)
        for img in imgs_req:
            img.grad = None
            loss = loss + F.conv2d(img, w_oihw_req, padding=pad, stride=stride).sum()
        loss.backward()

    results["pytorch_loop_fwd"] = measure_cuda(loop_fwd, warmup, iters, fwd_flops)
    results["pytorch_loop_fwd_bwd"] = measure_cuda(loop_fwd_bwd, warmup, iters, fb_flops)

    # 3. Resize to Fixed Avg Size (256x256) + Batched F.conv2d
    avg_hw = (256, 256)

    def resize_avg_fwd() -> None:
        with torch.no_grad():
            batched = torch.cat(
                [F.interpolate(img, size=avg_hw, mode="bilinear", align_corners=False) for img in imgs_nchw],
                dim=0,
            )
            _ = F.conv2d(batched, w_oihw, padding=pad, stride=stride)

    def resize_avg_fwd_bwd() -> None:
        w_oihw_req.grad = None
        for img in imgs_req:
            img.grad = None
        batched = torch.cat(
            [F.interpolate(img, size=avg_hw, mode="bilinear", align_corners=False) for img in imgs_req],
            dim=0,
        )
        out = F.conv2d(batched, w_oihw_req, padding=pad, stride=stride)
        out.sum().backward()

    results["resize_avg_fwd"] = measure_cuda(resize_avg_fwd, warmup, iters, fwd_flops)
    results["resize_avg_fwd_bwd"] = measure_cuda(resize_avg_fwd_bwd, warmup, iters, fb_flops)

    # 4. Resize to Max Size in Batch + Batched F.conv2d
    max_h = max(h for h, _ in hw_list)
    max_w = max(w for _, w in hw_list)
    max_hw = (max_h, max_w)

    def resize_max_fwd() -> None:
        with torch.no_grad():
            batched = torch.cat(
                [F.interpolate(img, size=max_hw, mode="bilinear", align_corners=False) for img in imgs_nchw],
                dim=0,
            )
            _ = F.conv2d(batched, w_oihw, padding=pad, stride=stride)

    def resize_max_fwd_bwd() -> None:
        w_oihw_req.grad = None
        for img in imgs_req:
            img.grad = None
        batched = torch.cat(
            [F.interpolate(img, size=max_hw, mode="bilinear", align_corners=False) for img in imgs_req],
            dim=0,
        )
        out = F.conv2d(batched, w_oihw_req, padding=pad, stride=stride)
        out.sum().backward()

    results["resize_max_fwd"] = measure_cuda(resize_max_fwd, warmup, iters, fwd_flops)
    results["resize_max_fwd_bwd"] = measure_cuda(resize_max_fwd_bwd, warmup, iters, fb_flops)

    # 5. Optional torch.compile baseline
    if include_compile and hasattr(torch, "compile"):
        compiled_fn = torch.compile(varlen_conv2d, fullgraph=False)

        def compile_fwd() -> None:
            with torch.no_grad():
                _ = compiled_fn(
                    x_packed,
                    w_flat,
                    cu_seqlens,
                    grid_hw,
                    k_size=k_size,
                    stride=stride,
                    meta=meta,
                    tile_mode=tile_mode,
                    stem_bk_mode=stem_bk_mode,
                )

        def compile_fwd_bwd() -> None:
            x_req.grad = None
            w_req.grad = None
            y, _, _ = compiled_fn(
                x_req,
                w_req,
                cu_seqlens,
                grid_hw,
                k_size=k_size,
                stride=stride,
                meta=meta,
                tile_mode=tile_mode,
                stem_bk_mode=stem_bk_mode,
            )
            y.sum().backward()

        results["compile_fwd"] = measure_cuda(compile_fwd, warmup, iters, fwd_flops)
        results["compile_fwd_bwd"] = measure_cuda(compile_fwd_bwd, warmup, iters, fb_flops)

    return results


def plot_benchmarks(
    d_sweep: Dict[int, Dict[str, Dict[str, float]]],
    k_sweep: Dict[int, Dict[str, Dict[str, float]]],
    special_sweep: Dict[str, Dict[str, Dict[str, float]]],
    save_dir: str,
) -> None:
    """Generate Latency, Peak VRAM, and TFLOPs comparison charts into Assets/."""
    os.makedirs(save_dir, exist_ok=True)
    d_vals = sorted(d_sweep.keys())
    k_vals = sorted(k_sweep.keys())

    methods_fwd = [
        ("varlen_fwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd", "PyTorch Loop", "#ff7f0e", "--s"),
        ("resize_avg_fwd", "Resize 256x256", "#2ca02c", "-.^"),
        ("resize_max_fwd", "Resize Max", "#d62728", ":d"),
    ]
    if "compile_fwd" in d_sweep[d_vals[0]]:
        methods_fwd.append(("compile_fwd", "torch.compile", "#9467bd", "-x"))

    methods_fb = [
        ("varlen_fwd_bwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd_bwd", "PyTorch Loop", "#ff7f0e", "--s"),
        ("resize_avg_fwd_bwd", "Resize 256x256", "#2ca02c", "-.^"),
        ("resize_max_fwd_bwd", "Resize Max", "#d62728", ":d"),
    ]
    if "compile_fwd_bwd" in d_sweep[d_vals[0]]:
        methods_fb.append(("compile_fwd_bwd", "torch.compile", "#9467bd", "-x"))

    # 1. Latency Plot (Fwd & Fwd+Bwd vs D, plus Kernel Size Sweep)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for key, label, color, fmt in methods_fwd:
        axes[0].plot(d_vals, [d_sweep[d][key]["latency_ms"] for d in d_vals], fmt, label=label, color=color)
    axes[0].set_title("Forward Latency vs Channels (k=3, s=1)")
    axes[0].set_xlabel("Channels (D)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for key, label, color, fmt in methods_fb:
        axes[1].plot(d_vals, [d_sweep[d][key]["latency_ms"] for d in d_vals], fmt, label=label, color=color)
    axes[1].set_title("Fwd+Bwd Latency vs Channels (k=3, s=1)")
    axes[1].set_xlabel("Channels (D)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    x_k = range(len(k_vals))
    width = 0.2
    for idx, (key, label, color, _) in enumerate(methods_fwd[:4]):
        offsets = [i + (idx - 1.5) * width for i in x_k]
        axes[2].bar(offsets, [k_sweep[k][key]["latency_ms"] for k in k_vals], width=width, label=label, color=color)
    axes[2].set_xticks(list(x_k))
    axes[2].set_xticklabels([f"k={k}" for k in k_vals])
    axes[2].set_title("Forward Latency vs Kernel Size (D=128)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_latency.png"), dpi=150)
    plt.close(fig)

    # 2. Peak VRAM Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for key, label, color, fmt in methods_fwd:
        axes[0].plot(d_vals, [d_sweep[d][key]["peak_vram_mb"] for d in d_vals], fmt, label=label, color=color)
    axes[0].set_title("Forward Peak VRAM vs Channels (k=3, s=1)")
    axes[0].set_xlabel("Channels (D)")
    axes[0].set_ylabel("Peak VRAM (MB)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for key, label, color, fmt in methods_fb:
        axes[1].plot(d_vals, [d_sweep[d][key]["peak_vram_mb"] for d in d_vals], fmt, label=label, color=color)
    axes[1].set_title("Fwd+Bwd Peak VRAM vs Channels (k=3, s=1)")
    axes[1].set_xlabel("Channels (D)")
    axes[1].set_ylabel("Peak VRAM (MB)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_vram.png"), dpi=150)
    plt.close(fig)

    # 3. TFLOPs Plot (D sweep + Special Configs Ablation)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for key, label, color, fmt in methods_fwd:
        axes[0].plot(d_vals, [d_sweep[d][key]["tflops"] for d in d_vals], fmt, label=label, color=color)
    axes[0].set_title("Forward Throughput (TFLOPs) vs Channels")
    axes[0].set_xlabel("Channels (D)")
    axes[0].set_ylabel("TFLOPs")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for key, label, color, fmt in methods_fb:
        axes[1].plot(d_vals, [d_sweep[d][key]["tflops"] for d in d_vals], fmt, label=label, color=color)
    axes[1].set_title("Fwd+Bwd Throughput (TFLOPs) vs Channels")
    axes[1].set_xlabel("Channels (D)")
    axes[1].set_ylabel("TFLOPs")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    sp_names = list(special_sweep.keys())
    sp_x = range(len(sp_names))
    fwd_tflops = [special_sweep[name]["varlen_fwd"]["tflops"] for name in sp_names]
    fb_tflops = [special_sweep[name]["varlen_fwd_bwd"]["tflops"] for name in sp_names]
    axes[2].bar([i - 0.18 for i in sp_x], fwd_tflops, width=0.35, label="Varlen Fwd", color="#1f77b4")
    axes[2].bar([i + 0.18 for i in sp_x], fb_tflops, width=0.35, label="Varlen Fwd+Bwd", color="#ff7f0e")
    axes[2].set_xticks(list(sp_x))
    axes[2].set_xticklabels(sp_names, rotation=20, ha="right", fontsize=8)
    axes[2].set_title("Stem / Downscale / Tile-Mode Ablation")
    axes[2].set_ylabel("TFLOPs")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_tflops.png"), dpi=150)
    plt.close(fig)


def print_markdown_summary(
    d_sweep: Dict[int, Dict[str, Dict[str, float]]],
    k_sweep: Dict[int, Dict[str, Dict[str, float]]],
    special_sweep: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    """Print structured Markdown benchmark tables."""
    print("\n### Channel Sweep (k=3, stride=1, Mixed Varlen Batch)")
    print("| D | Varlen Fwd (ms / TFLOPs / MB) | Loop Fwd (ms / TFLOPs / MB) | Resize-256 Fwd (ms / MB) | Resize-Max Fwd (ms / MB) | Varlen Fwd+Bwd (ms / TFLOPs / MB) |")
    print("|---|---|---|---|---|---|")
    for d, res in sorted(d_sweep.items()):
        vf = res["varlen_fwd"]
        lf = res["pytorch_loop_fwd"]
        af = res["resize_avg_fwd"]
        mf = res["resize_max_fwd"]
        vfb = res["varlen_fwd_bwd"]
        print(
            f"| {d} | {vf['latency_ms']:.3f} / {vf['tflops']:.2f} / {vf['peak_vram_mb']:.1f} | "
            f"{lf['latency_ms']:.3f} / {lf['tflops']:.2f} / {lf['peak_vram_mb']:.1f} | "
            f"{af['latency_ms']:.3f} / {af['peak_vram_mb']:.1f} | "
            f"{mf['latency_ms']:.3f} / {mf['peak_vram_mb']:.1f} | "
            f"{vfb['latency_ms']:.3f} / {vfb['tflops']:.2f} / {vfb['peak_vram_mb']:.1f} |"
        )

    print("\n### Kernel Size Sweep (D=128, stride=1)")
    print("| k | Varlen Fwd (ms / TFLOPs) | Loop Fwd (ms / TFLOPs) | Varlen Fwd+Bwd (ms / TFLOPs) |")
    print("|---|---|---|---|")
    for k, res in sorted(k_sweep.items()):
        vf = res["varlen_fwd"]
        lf = res["pytorch_loop_fwd"]
        vfb = res["varlen_fwd_bwd"]
        print(
            f"| {k} | {vf['latency_ms']:.3f} / {vf['tflops']:.2f} | "
            f"{lf['latency_ms']:.3f} / {lf['tflops']:.2f} | "
            f"{vfb['latency_ms']:.3f} / {vfb['tflops']:.2f} |"
        )

    print("\n### Stem, Downscale & Tile-Mode Ablations")
    print("| Config | Varlen Fwd (ms / TFLOPs / MB) | Loop Fwd (ms / TFLOPs) | Varlen Fwd+Bwd (ms / TFLOPs / MB) |")
    print("|---|---|---|---|")
    for name, res in special_sweep.items():
        vf = res["varlen_fwd"]
        lf = res["pytorch_loop_fwd"]
        vfb = res["varlen_fwd_bwd"]
        print(
            f"| {name} | {vf['latency_ms']:.3f} / {vf['tflops']:.2f} / {vf['peak_vram_mb']:.1f} | "
            f"{lf['latency_ms']:.3f} / {lf['tflops']:.2f} | "
            f"{vfb['latency_ms']:.3f} / {vfb['tflops']:.2f} / {vfb['peak_vram_mb']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark varlen_convolution vs PyTorch baselines.")
    parser.add_argument("--save-dir", type=str, default="Assets", help="Directory to save PNG plots and JSON.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--include-compile", action="store_true", help="Include torch.compile baseline.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run benchmarks.")

    hw_list = DEFAULT_MIXED_HW

    # 1. Sweep channels D in {64, 96, 128, 192, 256}
    d_sweep: Dict[int, Dict[str, Dict[str, float]]] = {}
    for d in (64, 96, 128, 192, 256):
        print(f"Benchmarking D={d}, k=3, s=1...")
        d_sweep[d] = bench_single_config(
            hw_list, d_in=d, d_out=d, k_size=3, stride=1,
            warmup=args.warmup, iters=args.iters, include_compile=args.include_compile,
        )

    # 2. Sweep kernel sizes k in {3, 5, 7} at D=128
    k_sweep: Dict[int, Dict[str, Dict[str, float]]] = {}
    for k in (3, 5, 7):
        print(f"Benchmarking D=128, k={k}, s=1...")
        k_sweep[k] = bench_single_config(
            hw_list, d_in=128, d_out=128, k_size=k, stride=1,
            warmup=args.warmup, iters=args.iters, include_compile=args.include_compile,
        )

    # 3. Special configs: Stem (BK=16 vs BK=64), Downscale (s=2), TileMode (8x8 vs Linear64)
    special_sweep: Dict[str, Dict[str, Dict[str, float]]] = {}
    special_configs = [
        ("stem_bk16", 48, 64, 3, 1, 0, 0),
        ("stem_bk64", 48, 64, 3, 1, 0, 1),
        ("downscale_s2", 64, 128, 3, 2, 0, 0),
        ("tile_2d_8x8", 128, 128, 3, 1, 0, 0),
        ("tile_linear_64", 128, 128, 3, 1, 1, 0),
    ]
    for name, d_in, d_out, k, s, tmode, sbk in special_configs:
        print(f"Benchmarking {name}...")
        special_sweep[name] = bench_single_config(
            hw_list, d_in=d_in, d_out=d_out, k_size=k, stride=s,
            warmup=args.warmup, iters=args.iters, include_compile=False,
            tile_mode=tmode, stem_bk_mode=sbk,
        )

    print_markdown_summary(d_sweep, k_sweep, special_sweep)
    plot_benchmarks(d_sweep, k_sweep, special_sweep, args.save_dir)

    os.makedirs(args.save_dir, exist_ok=True)
    json_path = os.path.join(args.save_dir, "bench_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "hw_list": hw_list,
                "d_sweep": {str(k): v for k, v in d_sweep.items()},
                "k_sweep": {str(k): v for k, v in k_sweep.items()},
                "special_sweep": special_sweep,
            },
            f,
            indent=2,
        )
    print(f"\nSaved plots and JSON summary to {args.save_dir}/")


if __name__ == "__main__":
    main()
