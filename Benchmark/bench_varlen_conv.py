from __future__ import annotations

import argparse
import json
import math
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

NAN_METRIC: Dict[str, float] = {
    "latency_ms": float("nan"),
    "tflops": float("nan"),
    "peak_vram_mb": float("nan"),
}


def make_mixed_hw(batch_size: int, pool: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Deterministically build a batch of (H, W) shapes by cycling through pool."""
    return [pool[i % len(pool)] for i in range(batch_size)]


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
    before_measure: Optional[Callable[[], None]] = None,
) -> Dict[str, float]:
    """Measure median latency (ms), TFLOPs, and peak VRAM (MB) via CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if before_measure is not None:
        before_measure()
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


def _safe_measure_cuda(
    fn: Callable[[], None],
    warmup: int,
    iters: int,
    flops: int,
    before_measure: Optional[Callable[[], None]] = None,
) -> Dict[str, float]:
    """Run measure_cuda and return NaN metrics on CUDA OOM instead of aborting."""
    try:
        return measure_cuda(fn, warmup, iters, flops, before_measure=before_measure)
    except torch.cuda.OutOfMemoryError:
        if before_measure is not None:
            before_measure()
        torch.cuda.empty_cache()
        return dict(NAN_METRIC)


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
    avg_hw: Tuple[int, int] = (256, 256),
    skip_resize_max: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Benchmark varlen_conv2d and PyTorch baselines for one configuration."""
    device = torch.device("cuda")
    pad = k_size // 2

    x_packed, w_flat, cu_seqlens, grid_hw, imgs_nchw, w_oihw = make_varlen_inputs(
        hw_list, d_in, d_out, k_size, device
    )
    meta = build_meta(cu_seqlens, grid_hw, stride=stride, tile_mode=tile_mode)
    cu_list = cu_seqlens.tolist()

    hw_out_list = [
        (h if stride == 1 else (h + 1) // 2, w if stride == 1 else (w + 1) // 2)
        for h, w in hw_list
    ]
    out_len = sum(ho * wo for ho, wo in hw_out_list)

    fwd_flops = compute_conv_flops(hw_list, d_in, d_out, k_size, stride, include_bwd=False)
    fb_flops = compute_conv_flops(hw_list, d_in, d_out, k_size, stride, include_bwd=True)

    # Pre-allocate contiguous fp16 upstream gradients outside measured regions
    dy_packed = torch.randn((out_len, d_out), device=device, dtype=torch.float16) * 0.1
    dy_nchw_list = [
        torch.randn((1, d_out, ho, wo), device=device, dtype=torch.float16) * 0.1
        for ho, wo in hw_out_list
    ]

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

    def clear_varlen_grads() -> None:
        x_req.grad = None
        w_req.grad = None

    def varlen_fwd_bwd() -> None:
        clear_varlen_grads()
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
        y.backward(dy_packed)
        del y

    results["varlen_fwd"] = measure_cuda(varlen_fwd, warmup, iters, fwd_flops)
    results["varlen_fwd_bwd"] = measure_cuda(
        varlen_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_varlen_grads
    )
    clear_varlen_grads()

    # 2. PyTorch Per-Image Loop FP16 (Pre-split NCHW)
    def loop_fwd() -> None:
        with torch.no_grad():
            outs = [F.conv2d(img, w_oihw, padding=pad, stride=stride) for img in imgs_nchw]
            del outs

    imgs_req = [img.detach().clone().requires_grad_(True) for img in imgs_nchw]
    w_oihw_req = w_oihw.detach().clone().requires_grad_(True)

    def clear_loop_grads() -> None:
        w_oihw_req.grad = None
        for img in imgs_req:
            img.grad = None

    def loop_fwd_bwd() -> None:
        clear_loop_grads()
        outs = [F.conv2d(img, w_oihw_req, padding=pad, stride=stride) for img in imgs_req]
        torch.autograd.backward(outs, dy_nchw_list)
        del outs

    results["pytorch_loop_fwd"] = measure_cuda(loop_fwd, warmup, iters, fwd_flops)
    results["pytorch_loop_fwd_bwd"] = measure_cuda(
        loop_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_loop_grads
    )
    clear_loop_grads()

    # 3. PyTorch Per-Image Loop FP16 (Packed (L, D) End-to-End)
    def loop_packed_fwd() -> None:
        with torch.no_grad():
            out_parts = []
            for idx, (h, w) in enumerate(hw_list):
                sl = x_packed[cu_list[idx] : cu_list[idx + 1]]
                img = sl.view(1, h, w, d_in).permute(0, 3, 1, 2).contiguous()
                out = F.conv2d(img, w_oihw, padding=pad, stride=stride)
                out_parts.append(out.permute(0, 2, 3, 1).reshape(-1, d_out))
            y_cat = torch.cat(out_parts, dim=0)
            del y_cat

    def clear_packed_loop_grads() -> None:
        x_req.grad = None
        w_oihw_req.grad = None

    def loop_packed_fwd_bwd() -> None:
        clear_packed_loop_grads()
        out_parts = []
        for idx, (h, w) in enumerate(hw_list):
            sl = x_req[cu_list[idx] : cu_list[idx + 1]]
            img = sl.view(1, h, w, d_in).permute(0, 3, 1, 2).contiguous()
            out = F.conv2d(img, w_oihw_req, padding=pad, stride=stride)
            out_parts.append(out.permute(0, 2, 3, 1).reshape(-1, d_out))
        y_cat = torch.cat(out_parts, dim=0)
        y_cat.backward(dy_packed)
        del y_cat

    results["loop_packed_fwd"] = measure_cuda(loop_packed_fwd, warmup, iters, fwd_flops)
    results["loop_packed_fwd_bwd"] = measure_cuda(
        loop_packed_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_packed_loop_grads
    )
    clear_packed_loop_grads()

    # 4. Resize to Fixed Avg Size (default 256x256) + Batched F.conv2d
    avg_ho = avg_hw[0] if stride == 1 else (avg_hw[0] + 1) // 2
    avg_wo = avg_hw[1] if stride == 1 else (avg_hw[1] + 1) // 2
    avg_bytes = len(hw_list) * max(d_in, d_out) * avg_hw[0] * avg_hw[1] * 2
    if avg_bytes > 2.5 * (1024**3):
        results["resize_avg_fwd"] = dict(NAN_METRIC)
        results["resize_avg_fwd_bwd"] = dict(NAN_METRIC)
    else:
        try:
            dy_avg = torch.randn((len(hw_list), d_out, avg_ho, avg_wo), device=device, dtype=torch.float16) * 0.1

            def resize_avg_fwd() -> None:
                with torch.no_grad():
                    batched = torch.cat(
                        [F.interpolate(img, size=avg_hw, mode="bilinear", align_corners=False) for img in imgs_nchw],
                        dim=0,
                    )
                    out = F.conv2d(batched, w_oihw, padding=pad, stride=stride)
                    del out, batched

            def resize_avg_fwd_bwd() -> None:
                clear_loop_grads()
                batched = torch.cat(
                    [F.interpolate(img, size=avg_hw, mode="bilinear", align_corners=False) for img in imgs_req],
                    dim=0,
                )
                out = F.conv2d(batched, w_oihw_req, padding=pad, stride=stride)
                out.backward(dy_avg)
                del out, batched

            results["resize_avg_fwd"] = _safe_measure_cuda(resize_avg_fwd, warmup, iters, fwd_flops)
            results["resize_avg_fwd_bwd"] = _safe_measure_cuda(
                resize_avg_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_loop_grads
            )
            del dy_avg
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results["resize_avg_fwd"] = dict(NAN_METRIC)
            results["resize_avg_fwd_bwd"] = dict(NAN_METRIC)
        clear_loop_grads()

    # 5. Resize to Max Size in Batch + Batched F.conv2d
    max_h = max(h for h, _ in hw_list)
    max_w = max(w for _, w in hw_list)
    max_hw = (max_h, max_w)
    max_ho = max_h if stride == 1 else (max_h + 1) // 2
    max_wo = max_w if stride == 1 else (max_w + 1) // 2
    max_bytes = len(hw_list) * max(d_in, d_out) * max_h * max_w * 2

    if skip_resize_max or max_bytes > 2.5 * (1024**3):
        results["resize_max_fwd"] = dict(NAN_METRIC)
        results["resize_max_fwd_bwd"] = dict(NAN_METRIC)
    else:
        try:
            dy_max = torch.randn((len(hw_list), d_out, max_ho, max_wo), device=device, dtype=torch.float16) * 0.1

            def resize_max_fwd() -> None:
                with torch.no_grad():
                    batched = torch.cat(
                        [F.interpolate(img, size=max_hw, mode="bilinear", align_corners=False) for img in imgs_nchw],
                        dim=0,
                    )
                    out = F.conv2d(batched, w_oihw, padding=pad, stride=stride)
                    del out, batched

            def resize_max_fwd_bwd() -> None:
                clear_loop_grads()
                batched = torch.cat(
                    [F.interpolate(img, size=max_hw, mode="bilinear", align_corners=False) for img in imgs_req],
                    dim=0,
                )
                out = F.conv2d(batched, w_oihw_req, padding=pad, stride=stride)
                out.backward(dy_max)
                del out, batched

            results["resize_max_fwd"] = _safe_measure_cuda(resize_max_fwd, warmup, iters, fwd_flops)
            results["resize_max_fwd_bwd"] = _safe_measure_cuda(
                resize_max_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_loop_grads
            )
            del dy_max
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            results["resize_max_fwd"] = dict(NAN_METRIC)
            results["resize_max_fwd_bwd"] = dict(NAN_METRIC)
        clear_loop_grads()

    # 6. Optional torch.compile baseline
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
            clear_varlen_grads()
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
            y.backward(dy_packed)
            del y

        results["compile_fwd"] = measure_cuda(compile_fwd, warmup, iters, fwd_flops)
        results["compile_fwd_bwd"] = measure_cuda(
            compile_fwd_bwd, warmup, iters, fb_flops, before_measure=clear_varlen_grads
        )
        clear_varlen_grads()

    return results


def _is_valid(metric: Dict[str, float]) -> bool:
    return not math.isnan(metric["latency_ms"])


def _fmt_triple(metric: Dict[str, float], show_tflops: bool = True) -> str:
    if not _is_valid(metric):
        return "OOM / Skip"
    if show_tflops:
        return f"{metric['latency_ms']:.3f} / {metric['tflops']:.2f} / {metric['peak_vram_mb']:.1f}"
    return f"{metric['latency_ms']:.3f} / {metric['peak_vram_mb']:.1f}"


def _fmt_pair(metric: Dict[str, float]) -> str:
    if not _is_valid(metric):
        return "OOM / Skip"
    return f"{metric['latency_ms']:.3f} / {metric['tflops']:.2f}"


def _fmt_ratio(num: float, den: float, suffix: str = "x") -> str:
    if math.isnan(num) or math.isnan(den) or den <= 0:
        return "N/A"
    return f"{num / den:.2f}{suffix}"


def plot_benchmarks(
    d_sweep: Dict[int, Dict[str, Dict[str, float]]],
    k_sweep: Dict[int, Dict[str, Dict[str, float]]],
    batch_sweep: Dict[int, Dict[str, Dict[str, float]]],
    scenario_sweep: Dict[str, Dict[str, Dict[str, float]]],
    special_sweep: Dict[str, Dict[str, Dict[str, float]]],
    save_dir: str,
) -> None:
    """Generate 5 comparison charts (Latency, VRAM, TFLOPs, Batch Scaling, Scenarios) into save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    d_vals = sorted(d_sweep.keys())
    k_vals = sorted(k_sweep.keys())
    b_vals = sorted(batch_sweep.keys())

    methods_fwd = [
        ("varlen_fwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd", "Loop (NCHW)", "#ff7f0e", "--s"),
        ("loop_packed_fwd", "Loop (Packed E2E)", "#8c564b", "-.P"),
        ("resize_avg_fwd", "Resize 256x256", "#2ca02c", "-.^"),
        ("resize_max_fwd", "Resize Max", "#d62728", ":d"),
    ]
    if "compile_fwd" in d_sweep[d_vals[0]]:
        methods_fwd.append(("compile_fwd", "torch.compile", "#9467bd", "-x"))

    methods_fb = [
        ("varlen_fwd_bwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd_bwd", "Loop (NCHW)", "#ff7f0e", "--s"),
        ("loop_packed_fwd_bwd", "Loop (Packed E2E)", "#8c564b", "-.P"),
        ("resize_avg_fwd_bwd", "Resize 256x256", "#2ca02c", "-.^"),
        ("resize_max_fwd_bwd", "Resize Max", "#d62728", ":d"),
    ]
    if "compile_fwd_bwd" in d_sweep[d_vals[0]]:
        methods_fb.append(("compile_fwd_bwd", "torch.compile", "#9467bd", "-x"))

    # 1. Latency Plot (Fwd & Fwd+Bwd vs D, plus Kernel Size Sweep)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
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
    bar_methods = methods_fwd[:5]
    width = 0.16
    for idx, (key, label, color, _) in enumerate(bar_methods):
        offsets = [i + (idx - 2.0) * width for i in x_k]
        axes[2].bar(offsets, [k_sweep[k][key]["latency_ms"] for k in k_vals], width=width, label=label, color=color)
    axes[2].set_xticks(list(x_k))
    axes[2].set_xticklabels([f"k={k}" for k in k_vals])
    axes[2].set_title("Forward Latency vs Kernel Size (D=128)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_latency.png"), dpi=150)
    plt.close(fig)

    # 2. Peak VRAM Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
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
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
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

    # 4. Batch-Size Scaling Plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    batch_methods_fwd = [
        ("varlen_fwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd", "Loop (NCHW)", "#ff7f0e", "--s"),
        ("loop_packed_fwd", "Loop (Packed E2E)", "#8c564b", "-.P"),
    ]
    batch_methods_fb = [
        ("varlen_fwd_bwd", "VarlenConv (Ours)", "#1f77b4", "-o"),
        ("pytorch_loop_fwd_bwd", "Loop (NCHW)", "#ff7f0e", "--s"),
        ("loop_packed_fwd_bwd", "Loop (Packed E2E)", "#8c564b", "-.P"),
    ]
    for key, label, color, fmt in batch_methods_fwd:
        axes[0].plot(b_vals, [batch_sweep[b][key]["latency_ms"] for b in b_vals], fmt, label=label, color=color)
    axes[0].set_title("Forward Latency vs Batch Size (D=128, k=3)")
    axes[0].set_xlabel("Batch Size (B)")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_xticks(b_vals)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for key, label, color, fmt in batch_methods_fb:
        axes[1].plot(b_vals, [batch_sweep[b][key]["latency_ms"] for b in b_vals], fmt, label=label, color=color)
    axes[1].set_title("Fwd+Bwd Latency vs Batch Size (D=128, k=3)")
    axes[1].set_xlabel("Batch Size (B)")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_xticks(b_vals)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    sp_fwd_nchw = [
        batch_sweep[b]["pytorch_loop_fwd"]["latency_ms"] / batch_sweep[b]["varlen_fwd"]["latency_ms"]
        for b in b_vals
    ]
    sp_fwd_e2e = [
        batch_sweep[b]["loop_packed_fwd"]["latency_ms"] / batch_sweep[b]["varlen_fwd"]["latency_ms"]
        for b in b_vals
    ]
    sp_fb_nchw = [
        batch_sweep[b]["pytorch_loop_fwd_bwd"]["latency_ms"] / batch_sweep[b]["varlen_fwd_bwd"]["latency_ms"]
        for b in b_vals
    ]
    sp_fb_e2e = [
        batch_sweep[b]["loop_packed_fwd_bwd"]["latency_ms"] / batch_sweep[b]["varlen_fwd_bwd"]["latency_ms"]
        for b in b_vals
    ]
    axes[2].plot(b_vals, sp_fwd_nchw, "--s", label="Fwd vs Loop (NCHW)", color="#ff7f0e")
    axes[2].plot(b_vals, sp_fwd_e2e, "-.P", label="Fwd vs Loop (Packed E2E)", color="#8c564b")
    axes[2].plot(b_vals, sp_fb_nchw, "-o", label="Fwd+Bwd vs Loop (NCHW)", color="#1f77b4")
    axes[2].plot(b_vals, sp_fb_e2e, "-^", label="Fwd+Bwd vs Loop (Packed E2E)", color="#2ca02c")
    axes[2].axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    axes[2].set_title("VarlenConv Speedup Across Batch Sizes")
    axes[2].set_xlabel("Batch Size (B)")
    axes[2].set_ylabel("Speedup (x)")
    axes[2].set_xticks(b_vals)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_batch_scaling.png"), dpi=150)
    plt.close(fig)

    # 5. Real-World Scenarios & Extreme Aspect-Ratio Plot
    sc_names = list(scenario_sweep.keys())
    sc_x = range(len(sc_names))
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    sc_sp_nchw = [
        scenario_sweep[n]["pytorch_loop_fwd_bwd"]["latency_ms"] / scenario_sweep[n]["varlen_fwd_bwd"]["latency_ms"]
        for n in sc_names
    ]
    sc_sp_e2e = [
        scenario_sweep[n]["loop_packed_fwd_bwd"]["latency_ms"] / scenario_sweep[n]["varlen_fwd_bwd"]["latency_ms"]
        for n in sc_names
    ]
    axes[0].bar([i - 0.18 for i in sc_x], sc_sp_nchw, width=0.35, label="Speedup vs Loop (NCHW)", color="#ff7f0e")
    axes[0].bar([i + 0.18 for i in sc_x], sc_sp_e2e, width=0.35, label="Speedup vs Loop (Packed E2E)", color="#1f77b4")
    axes[0].axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_xticks(list(sc_x))
    axes[0].set_xticklabels(sc_names, rotation=20, ha="right", fontsize=8)
    axes[0].set_title("Fwd+Bwd Speedup Across Vision Scenarios")
    axes[0].set_ylabel("Speedup (x)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    vram_varlen = [scenario_sweep[n]["varlen_fwd_bwd"]["peak_vram_mb"] for n in sc_names]
    vram_e2e = [scenario_sweep[n]["loop_packed_fwd_bwd"]["peak_vram_mb"] for n in sc_names]
    vram_rmax = [
        scenario_sweep[n]["resize_max_fwd_bwd"]["peak_vram_mb"]
        if _is_valid(scenario_sweep[n]["resize_max_fwd_bwd"])
        else 0.0
        for n in sc_names
    ]
    w_bar = 0.25
    axes[1].bar([i - w_bar for i in sc_x], vram_varlen, width=w_bar, label="VarlenConv (Ours)", color="#1f77b4")
    axes[1].bar(list(sc_x), vram_e2e, width=w_bar, label="Loop (Packed E2E)", color="#8c564b")
    axes[1].bar([i + w_bar for i in sc_x], vram_rmax, width=w_bar, label="Resize Max (0 = OOM/Skip)", color="#d62728")
    axes[1].set_xticks(list(sc_x))
    axes[1].set_xticklabels(sc_names, rotation=20, ha="right", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_title("Fwd+Bwd Peak VRAM Comparison (Log Scale)")
    axes[1].set_ylabel("Peak VRAM (MB, log)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "bench_scenarios.png"), dpi=150)
    plt.close(fig)


def print_markdown_summary(
    d_sweep: Dict[int, Dict[str, Dict[str, float]]],
    k_sweep: Dict[int, Dict[str, Dict[str, float]]],
    batch_sweep: Dict[int, Dict[str, Dict[str, float]]],
    scenario_sweep: Dict[str, Dict[str, Dict[str, float]]],
    special_sweep: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    """Print complete structured Markdown benchmark tables for Fwd and Fwd+Bwd."""
    print("\n### Table 1A: Channel Sweep — Forward (k=3, stride=1, Mixed Varlen Batch)")
    print("| D | Varlen Fwd (ms / TFLOPs / MB) | Loop NCHW Fwd (ms / TFLOPs / MB) | Loop Packed E2E Fwd (ms / TFLOPs / MB) | Resize-256 Fwd (ms / MB) | Resize-Max Fwd (ms / MB) |")
    print("|---|---|---|---|---|---|")
    for d, res in sorted(d_sweep.items()):
        print(
            f"| {d} | {_fmt_triple(res['varlen_fwd'])} | "
            f"{_fmt_triple(res['pytorch_loop_fwd'])} | "
            f"{_fmt_triple(res['loop_packed_fwd'])} | "
            f"{_fmt_triple(res['resize_avg_fwd'], show_tflops=False)} | "
            f"{_fmt_triple(res['resize_max_fwd'], show_tflops=False)} |"
        )

    print("\n### Table 1B: Channel Sweep — Fwd+Bwd (k=3, stride=1, Mixed Varlen Batch)")
    print("| D | Varlen Fwd+Bwd (ms / TFLOPs / MB) | Loop NCHW Fwd+Bwd (ms / TFLOPs / MB) | Loop Packed E2E Fwd+Bwd (ms / TFLOPs / MB) | Resize-256 Fwd+Bwd (ms / MB) | Resize-Max Fwd+Bwd (ms / MB) | Speedup vs Loop E2E | VRAM vs Resize-Max |")
    print("|---|---|---|---|---|---|---|---|")
    for d, res in sorted(d_sweep.items()):
        vfb = res["varlen_fwd_bwd"]
        epfb = res["loop_packed_fwd_bwd"]
        mfb = res["resize_max_fwd_bwd"]
        sp_e2e = _fmt_ratio(epfb["latency_ms"], vfb["latency_ms"])
        vram_ratio = _fmt_ratio(vfb["peak_vram_mb"], mfb["peak_vram_mb"])
        print(
            f"| {d} | {_fmt_triple(vfb)} | "
            f"{_fmt_triple(res['pytorch_loop_fwd_bwd'])} | "
            f"{_fmt_triple(epfb)} | "
            f"{_fmt_triple(res['resize_avg_fwd_bwd'], show_tflops=False)} | "
            f"{_fmt_triple(mfb, show_tflops=False)} | "
            f"{sp_e2e} | {vram_ratio} |"
        )

    print("\n### Table 2: Kernel Size Sweep (D=128, stride=1)")
    print("| k | Varlen Fwd (ms / TFLOPs) | Loop NCHW Fwd (ms / TFLOPs) | Loop E2E Fwd (ms / TFLOPs) | Varlen Fwd+Bwd (ms / TFLOPs / MB) | Loop NCHW Fwd+Bwd (ms / TFLOPs / MB) | Loop E2E Fwd+Bwd (ms / TFLOPs / MB) |")
    print("|---|---|---|---|---|---|---|")
    for k, res in sorted(k_sweep.items()):
        print(
            f"| {k} | {_fmt_pair(res['varlen_fwd'])} | "
            f"{_fmt_pair(res['pytorch_loop_fwd'])} | "
            f"{_fmt_pair(res['loop_packed_fwd'])} | "
            f"{_fmt_triple(res['varlen_fwd_bwd'])} | "
            f"{_fmt_triple(res['pytorch_loop_fwd_bwd'])} | "
            f"{_fmt_triple(res['loop_packed_fwd_bwd'])} |"
        )

    print("\n### Table 3: Batch-Size Scaling Sweep (B=8..128, D=128, k=3, stride=1)")
    print("| B | Varlen Fwd (ms / TFLOPs) | Loop NCHW Fwd (ms) | Loop E2E Fwd (ms) | Fwd Speedup (vs NCHW / E2E) | Varlen Fwd+Bwd (ms / MB) | Loop NCHW Fwd+Bwd (ms / MB) | Loop E2E Fwd+Bwd (ms / MB) | Fwd+Bwd Speedup (vs NCHW / E2E) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b, res in sorted(batch_sweep.items()):
        vf = res["varlen_fwd"]
        lf = res["pytorch_loop_fwd"]
        ef = res["loop_packed_fwd"]
        vfb = res["varlen_fwd_bwd"]
        lfb = res["pytorch_loop_fwd_bwd"]
        efb = res["loop_packed_fwd_bwd"]
        sp_f = f"{_fmt_ratio(lf['latency_ms'], vf['latency_ms'])} / {_fmt_ratio(ef['latency_ms'], vf['latency_ms'])}"
        sp_fb = f"{_fmt_ratio(lfb['latency_ms'], vfb['latency_ms'])} / {_fmt_ratio(efb['latency_ms'], vfb['latency_ms'])}"
        print(
            f"| {b} | {_fmt_pair(vf)} | {lf['latency_ms']:.3f} | {ef['latency_ms']:.3f} | {sp_f} | "
            f"{_fmt_triple(vfb, show_tflops=False)} | {_fmt_triple(lfb, show_tflops=False)} | "
            f"{_fmt_triple(efb, show_tflops=False)} | {sp_fb} |"
        )

    print("\n### Table 4: Real-World Vision & Extreme Aspect-Ratio Scenarios")
    print("| Scenario | Varlen Fwd (ms / TFLOPs) | Loop E2E Fwd (ms) | Varlen Fwd+Bwd (ms / TFLOPs / MB) | Loop NCHW Fwd+Bwd (ms / MB) | Loop E2E Fwd+Bwd (ms / MB) | Resize-Max Fwd+Bwd (ms / MB) | Fwd+Bwd Speedup (vs NCHW / E2E) | VRAM vs Resize-Max |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, res in scenario_sweep.items():
        vf = res["varlen_fwd"]
        ef = res["loop_packed_fwd"]
        vfb = res["varlen_fwd_bwd"]
        lfb = res["pytorch_loop_fwd_bwd"]
        efb = res["loop_packed_fwd_bwd"]
        mfb = res["resize_max_fwd_bwd"]
        sp_fb = f"{_fmt_ratio(lfb['latency_ms'], vfb['latency_ms'])} / {_fmt_ratio(efb['latency_ms'], vfb['latency_ms'])}"
        vram_ratio = _fmt_ratio(vfb["peak_vram_mb"], mfb["peak_vram_mb"])
        print(
            f"| {name} | {_fmt_pair(vf)} | {ef['latency_ms']:.3f} | "
            f"{_fmt_triple(vfb)} | {_fmt_triple(lfb, show_tflops=False)} | "
            f"{_fmt_triple(efb, show_tflops=False)} | {_fmt_triple(mfb, show_tflops=False)} | "
            f"{sp_fb} | {vram_ratio} |"
        )

    print("\n### Table 5: Stem, Downscale & Tile-Mode Ablations")
    print("| Config | Varlen Fwd (ms / TFLOPs / MB) | Loop NCHW Fwd (ms / TFLOPs) | Loop E2E Fwd (ms / TFLOPs) | Varlen Fwd+Bwd (ms / TFLOPs / MB) | Loop NCHW Fwd+Bwd (ms / TFLOPs / MB) | Loop E2E Fwd+Bwd (ms / TFLOPs / MB) |")
    print("|---|---|---|---|---|---|---|")
    for name, res in special_sweep.items():
        print(
            f"| {name} | {_fmt_triple(res['varlen_fwd'])} | "
            f"{_fmt_pair(res['pytorch_loop_fwd'])} | "
            f"{_fmt_pair(res['loop_packed_fwd'])} | "
            f"{_fmt_triple(res['varlen_fwd_bwd'])} | "
            f"{_fmt_triple(res['pytorch_loop_fwd_bwd'])} | "
            f"{_fmt_triple(res['loop_packed_fwd_bwd'])} |"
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

    # 3. Batch-Size Scaling Sweep (B in {8, 16, 32, 64, 128}, D=128, k=3, s=1)
    batch_pool = [(16, 24), (24, 32), (32, 32), (32, 48), (48, 48), (48, 64), (64, 48), (64, 64)]
    batch_sweep: Dict[int, Dict[str, Dict[str, float]]] = {}
    for b in (8, 16, 32, 64, 128):
        print(f"Benchmarking Batch Scaling B={b}, D=128, k=3, s=1...")
        b_hw = make_mixed_hw(b, batch_pool)
        batch_sweep[b] = bench_single_config(
            b_hw, d_in=128, d_out=128, k_size=3, stride=1,
            warmup=args.warmup, iters=args.iters, include_compile=False,
            avg_hw=(48, 48),
        )

    # 4. Real-World Vision Backbone & Extreme Aspect-Ratio Scenarios
    scenario_sweep: Dict[str, Dict[str, Dict[str, float]]] = {}
    stage_pool_hi = [(64, 96), (96, 128), (128, 128), (160, 128), (192, 160), (224, 224), (128, 192), (256, 192)]
    stage_pool_mid = [(32, 48), (48, 64), (64, 64), (64, 96), (96, 96), (96, 128), (128, 96), (128, 128)]
    stage_pool_k7 = [(32, 32), (32, 48), (48, 48), (48, 64), (64, 64), (64, 96), (96, 64), (96, 96)]
    stage_pool_deep = [(16, 16), (16, 24), (24, 24), (24, 32), (32, 32), (32, 48), (48, 32), (48, 48)]
    extreme_hw = [
        (16, 16), (16, 256), (256, 16), (32, 192),
        (192, 32), (24, 24), (48, 48), (384, 384),
        (16, 128), (128, 16), (32, 32), (64, 64),
        (20, 200), (200, 20), (40, 40), (320, 320),
    ]
    scenario_configs = [
        ("extreme_aspect_b16", extreme_hw, 128, 128, 3, 1, (128, 128)),
        ("stage0_stem_b16", make_mixed_hw(16, stage_pool_hi), 48, 64, 3, 1, (160, 160)),
        ("stage1_k5_b16", make_mixed_hw(16, stage_pool_hi), 64, 64, 5, 1, (160, 160)),
        ("stage1to2_down_b32", make_mixed_hw(32, stage_pool_mid), 64, 128, 3, 2, (96, 96)),
        ("stage2_k7_b32", make_mixed_hw(32, stage_pool_k7), 128, 128, 7, 1, (64, 64)),
        ("stage3_deep_b64", make_mixed_hw(64, stage_pool_deep), 256, 256, 3, 1, (32, 32)),
    ]
    for name, sc_hw, d_in, d_out, k, s, sc_avg_hw in scenario_configs:
        print(f"Benchmarking scenario {name}...")
        scenario_sweep[name] = bench_single_config(
            sc_hw, d_in=d_in, d_out=d_out, k_size=k, stride=s,
            warmup=args.warmup, iters=args.iters, include_compile=False,
            avg_hw=sc_avg_hw,
        )

    # 5. Special configs: Stem (BK=16 vs BK=64), Downscale (s=2), TileMode (8x8 vs Linear64)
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

    print_markdown_summary(d_sweep, k_sweep, batch_sweep, scenario_sweep, special_sweep)
    plot_benchmarks(d_sweep, k_sweep, batch_sweep, scenario_sweep, special_sweep, args.save_dir)

    os.makedirs(args.save_dir, exist_ok=True)
    json_path = os.path.join(args.save_dir, "bench_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "hw_list": hw_list,
                "d_sweep": {str(k): v for k, v in d_sweep.items()},
                "k_sweep": {str(k): v for k, v in k_sweep.items()},
                "batch_sweep": {str(k): v for k, v in batch_sweep.items()},
                "scenario_sweep": scenario_sweep,
                "special_sweep": special_sweep,
            },
            f,
            indent=2,
        )
    print(f"\nSaved 5 plots and JSON summary to {args.save_dir}/")


if __name__ == "__main__":
    main()
