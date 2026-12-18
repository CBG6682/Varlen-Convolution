"""Benchmark suite, memcpy ceiling, ablations, and 4 PNG plots for K4 VarlenPixelShuffle."""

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
import torch.nn as nn
import torch.nn.functional as F

import varlen_convolution  # noqa: F401 - registers torch.ops.varlen_convolution
from varlen_convolution import (
    VarlenConv2d,
    VarlenPixelShuffle,
    build_pixel_shuffle_meta,
    varlen_pixel_shuffle,
)

MIXED_HW_POOL: List[Tuple[int, int]] = [
    (17, 23),
    (32, 48),
    (64, 64),
    (128, 128),
    (256, 256),
    (5, 7),
    (96, 128),
    (192, 160),
]

NAN_METRICS: Dict[str, float] = {
    "latency_ms": float("nan"),
    "bandwidth_gbps": float("nan"),
    "peak_vram_mb": float("nan"),
}


def make_mixed_hw(batch_size: int, pool: Sequence[Tuple[int, int]] = MIXED_HW_POOL) -> List[Tuple[int, int]]:
    """Build a deterministic list of (H, W) shapes by cycling through pool."""
    return [pool[i % len(pool)] for i in range(batch_size)]


def make_varlen_ps_inputs(
    hw_list: Sequence[Tuple[int, int]],
    r: int,
    c_out: int,
    device: torch.device,
    use_target_hw: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[Tuple[int, int]]]:
    """Create packed FP16 input tensor and metadata for pixel shuffle."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cu = [0]
    for h, w in hw_list:
        cu.append(cu[-1] + h * w)
    n_in = cu[-1]
    d_in = r * r * c_out

    x_packed = (torch.randn((n_in, d_in), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.float16
    )
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)
    grid_hw = torch.tensor(hw_list, dtype=torch.int32, device=device)

    target_hw: Optional[torch.Tensor] = None
    out_hw_list: List[Tuple[int, int]] = []
    if use_target_hw:
        tgt_rows = []
        for idx, (h, w) in enumerate(hw_list):
            h_t = max(1, h * r - (idx % r))
            w_t = max(1, w * r - ((idx + 1) % r))
            tgt_rows.append([h_t, w_t])
            out_hw_list.append((h_t, w_t))
        target_hw = torch.tensor(tgt_rows, dtype=torch.int32, device=device)
    else:
        out_hw_list = [(h * r, w * r) for h, w in hw_list]

    return x_packed, cu_seqlens, grid_hw, target_hw, out_hw_list


def compute_rw_bytes(n_in: int, n_out: int, r: int, c_out: int, include_bwd: bool = False) -> int:
    """Compute total global memory bytes read + written (FP16 = 2 bytes)."""
    fwd_bytes = (n_in * r * r * c_out + n_out * c_out) * 2
    return fwd_bytes * 2 if include_bwd else fwd_bytes


def measure_cuda_op(
    fn: Callable[[], torch.Tensor | Tuple[torch.Tensor, ...]],
    rw_bytes: int,
    warmup: int = 5,
    runs: int = 20,
    backward: bool = False,
    fwd_only_fn: Optional[Callable[[], torch.Tensor]] = None,
    grad_target_fn: Optional[Callable[[], torch.Tensor]] = None,
) -> Dict[str, float]:
    """Measure median latency (ms), effective bandwidth (GB/s), and peak VRAM (MB)."""
    try:
        for _ in range(warmup):
            out = fn()
            if backward:
                loss_t = out[0] if isinstance(out, tuple) else out
                loss_t.sum().backward()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        timings: List[float] = []

        if backward and fwd_only_fn is None and grad_target_fn is None:
            for _ in range(runs):
                start_ev.record()
                out = fn()
                loss_t = out[0] if isinstance(out, tuple) else out
                loss_t.sum().backward()
                end_ev.record()
                torch.cuda.synchronize()
                timings.append(start_ev.elapsed_time(end_ev))
        elif backward and fwd_only_fn is not None:
            # Measure bwd-only by running forward outside the timed region
            for _ in range(runs):
                out = fwd_only_fn()
                loss_t = out[0] if isinstance(out, tuple) else out
                dy = torch.ones_like(loss_t)
                start_ev.record()
                loss_t.backward(dy)
                end_ev.record()
                torch.cuda.synchronize()
                timings.append(start_ev.elapsed_time(end_ev))
        else:
            for _ in range(runs):
                start_ev.record()
                _ = fn()
                end_ev.record()
                torch.cuda.synchronize()
                timings.append(start_ev.elapsed_time(end_ev))

        lat_ms = float(statistics.median(timings))
        bw_gbps = (rw_bytes / (lat_ms * 1e-3)) / 1e9 if lat_ms > 0 else float("nan")
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        return {
            "latency_ms": lat_ms,
            "bandwidth_gbps": bw_gbps,
            "peak_vram_mb": peak_vram_mb,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return dict(NAN_METRICS)


def measure_memcpy_ceiling(n_in: int, d_in: int, device: torch.device, warmup: int = 5, runs: int = 20) -> Dict[str, float]:
    """Measure device-to-device memcpy ceiling via torch.clone on (n_in, d_in) FP16."""
    x = torch.randn((n_in, d_in), device=device, dtype=torch.float16)
    num_bytes = x.numel() * x.element_size()
    # Read + write = 2 * num_bytes
    res = measure_cuda_op(lambda: x.clone(), rw_bytes=2 * num_bytes, warmup=warmup, runs=runs)
    del x
    torch.cuda.empty_cache()
    return res


def pytorch_loop_pixel_shuffle(
    x_packed: torch.Tensor,
    cu_list: Sequence[int],
    hw_list: Sequence[Tuple[int, int]],
    r: int,
    c_out: int,
    out_hw_list: Sequence[Tuple[int, int]],
) -> torch.Tensor:
    """Baseline 1: PyTorch per-image loop with view + permute + reshape (+ optional crop)."""
    outs: List[torch.Tensor] = []
    for idx, (h, w) in enumerate(hw_list):
        sl = x_packed[cu_list[idx] : cu_list[idx + 1]]
        y_img = sl.view(1, h, w, r, r, c_out).permute(0, 1, 3, 2, 4, 5).reshape(h * r, w * r, c_out)
        ht, wt = out_hw_list[idx]
        if ht != h * r or wt != w * r:
            y_img = y_img[:ht, :wt, :]
        outs.append(y_img.reshape(-1, c_out))
    return torch.cat(outs, dim=0)


def pytorch_batch_dense_pixel_shuffle(
    x_dense: torch.Tensor,
    r: int,
    c_out: int,
) -> torch.Tensor:
    """Baseline 2/3: Dense batched (B, H, W, r^2*C) pixel shuffle via view + permute + reshape."""
    b, h, w, _ = x_dense.shape
    return x_dense.view(b, h, w, r, r, c_out).permute(0, 1, 3, 2, 4, 5).reshape(b, h * r, w * r, c_out)


def _select_sweep_hw(r: int, c_out: int, max_elements: int = 32 * 1024 * 1024) -> List[Tuple[int, int]]:
    """Auto-adjust batch/spatial size for large r=4 and large C so it fits T4 16GB VRAM."""
    base_hw = [(128, 128), (192, 256), (256, 256), (160, 192)]
    d_in = r * r * c_out
    n_in = sum(h * w for h, w in base_hw)
    if n_in * d_in <= max_elements:
        return base_hw
    scale = (max_elements / (n_in * d_in)) ** 0.5
    return [(max(16, int(h * scale) // 8 * 8), max(16, int(w * scale) // 8 * 8)) for h, w in base_hw]


def run_channel_sweep(
    device: torch.device,
    include_compile: bool,
    warmup: int,
    runs: int,
) -> List[Dict[str, object]]:
    """Sweep r in {2, 4} and C in {16, 32, 48, 64, 96, 128, 192, 256}."""
    channels = [16, 32, 48, 64, 96, 128, 192, 256]
    records: List[Dict[str, object]] = []

    for r in (2, 4):
        for c_out in channels:
            hw_list = _select_sweep_hw(r, c_out)
            x_packed, cu_seqlens, grid_hw, _, out_hw_list = make_varlen_ps_inputs(hw_list, r, c_out, device)
            cu_list = cu_seqlens.cpu().tolist()
            meta = build_pixel_shuffle_meta(cu_seqlens, grid_hw, upscale_factor=r)
            rw_fwd = compute_rw_bytes(meta.in_len, meta.out_len, r, c_out, include_bwd=False)
            rw_bwd = compute_rw_bytes(meta.in_len, meta.out_len, r, c_out, include_bwd=True)

            # 1. Memcpy ceiling
            ceiling = measure_memcpy_ceiling(meta.in_len, r * r * c_out, device, warmup=warmup, runs=runs)

            # 2. K4 Fwd & Fwd+Bwd
            k4_fwd = measure_cuda_op(
                lambda: varlen_pixel_shuffle(x_packed, cu_seqlens, grid_hw, upscale_factor=r, meta=meta, mode=0)[0],
                rw_bytes=rw_fwd,
                warmup=warmup,
                runs=runs,
            )
            x_grad = x_packed.detach().clone().requires_grad_(True)
            k4_fwdbwd = measure_cuda_op(
                lambda: (
                    x_grad.grad.zero_() if x_grad.grad is not None else None,
                    varlen_pixel_shuffle(x_grad, cu_seqlens, grid_hw, upscale_factor=r, meta=meta, mode=0)[0],
                )[1],
                rw_bytes=rw_bwd,
                warmup=warmup,
                runs=runs,
                backward=True,
            )

            # 3. PyTorch loop baseline
            pt_loop_fwd = measure_cuda_op(
                lambda: pytorch_loop_pixel_shuffle(x_packed, cu_list, hw_list, r, c_out, out_hw_list),
                rw_bytes=rw_fwd,
                warmup=warmup,
                runs=runs,
            )
            pt_loop_fwdbwd = measure_cuda_op(
                lambda: (
                    x_grad.grad.zero_() if x_grad.grad is not None else None,
                    pytorch_loop_pixel_shuffle(x_grad, cu_list, hw_list, r, c_out, out_hw_list),
                )[1],
                rw_bytes=rw_bwd,
                warmup=warmup,
                runs=runs,
                backward=True,
            )

            # 4. Batch resize avg (64x64) & max (H_max, W_max)
            b_sz = len(hw_list)
            h_max = max(h for h, _ in hw_list)
            w_max = max(w for _, w in hw_list)
            x_avg = torch.randn((b_sz, 64, 64, r * r * c_out), device=device, dtype=torch.float16)
            x_max = torch.randn((b_sz, h_max, w_max, r * r * c_out), device=device, dtype=torch.float16)
            rw_avg = b_sz * 64 * 64 * r * r * c_out * 2 * 2
            rw_max = b_sz * h_max * w_max * r * r * c_out * 2 * 2

            pt_avg_fwd = measure_cuda_op(
                lambda: pytorch_batch_dense_pixel_shuffle(x_avg, r, c_out),
                rw_bytes=rw_avg,
                warmup=warmup,
                runs=runs,
            )
            pt_max_fwd = measure_cuda_op(
                lambda: pytorch_batch_dense_pixel_shuffle(x_max, r, c_out),
                rw_bytes=rw_max,
                warmup=warmup,
                runs=runs,
            )

            rec: Dict[str, object] = {
                "r": r,
                "c_out": c_out,
                "n_in": meta.in_len,
                "n_out": meta.out_len,
                "memcpy_ceiling_gbps": ceiling["bandwidth_gbps"],
                "k4_fwd": k4_fwd,
                "k4_fwdbwd": k4_fwdbwd,
                "pt_loop_fwd": pt_loop_fwd,
                "pt_loop_fwdbwd": pt_loop_fwdbwd,
                "pt_avg_fwd": pt_avg_fwd,
                "pt_max_fwd": pt_max_fwd,
            }

            if include_compile:
                compiled_fn = torch.compile(
                    lambda inp: pytorch_loop_pixel_shuffle(inp, cu_list, hw_list, r, c_out, out_hw_list),
                    fullgraph=False,
                )
                rec["pt_compile_fwd"] = measure_cuda_op(
                    lambda: compiled_fn(x_packed),
                    rw_bytes=rw_fwd,
                    warmup=max(2, warmup),
                    runs=runs,
                )

            records.append(rec)
            del x_packed, x_grad, x_avg, x_max
            torch.cuda.empty_cache()

    return records


def run_batch_scaling_sweep(device: torch.device, warmup: int, runs: int) -> List[Dict[str, object]]:
    """Sweep B in {1, 4, 8, 16, 32} with mixed small/large shapes (r=2, C=64)."""
    r, c_out = 2, 64
    records: List[Dict[str, object]] = []

    for b_sz in (1, 4, 8, 16, 32):
        hw_list = make_mixed_hw(b_sz)
        # Measure k4_fwd & pt_loop with x_packed isolated
        x_packed, cu_seqlens, grid_hw, _, out_hw_list = make_varlen_ps_inputs(hw_list, r, c_out, device)
        cu_list = cu_seqlens.cpu().tolist()
        meta = build_pixel_shuffle_meta(cu_seqlens, grid_hw, upscale_factor=r)
        rw_fwd = compute_rw_bytes(meta.in_len, meta.out_len, r, c_out, include_bwd=False)

        k4_fwd = measure_cuda_op(
            lambda: varlen_pixel_shuffle(x_packed, cu_seqlens, grid_hw, upscale_factor=r, meta=meta, mode=0)[0],
            rw_bytes=rw_fwd,
            warmup=warmup,
            runs=runs,
        )
        pt_loop = measure_cuda_op(
            lambda: pytorch_loop_pixel_shuffle(x_packed, cu_list, hw_list, r, c_out, out_hw_list),
            rw_bytes=rw_fwd,
            warmup=warmup,
            runs=runs,
        )
        del x_packed, cu_seqlens, grid_hw, meta
        torch.cuda.empty_cache()

        # Measure pt_max with x_max isolated
        h_max = max(h for h, _ in hw_list)
        w_max = max(w for _, w in hw_list)
        x_max = torch.randn((b_sz, h_max, w_max, r * r * c_out), device=device, dtype=torch.float16)
        pt_max = measure_cuda_op(
            lambda: pytorch_batch_dense_pixel_shuffle(x_max, r, c_out),
            rw_bytes=b_sz * h_max * w_max * r * r * c_out * 4,
            warmup=warmup,
            runs=runs,
        )
        del x_max
        torch.cuda.empty_cache()

        # Measure pt_avg with x_avg isolated
        x_avg = torch.randn((b_sz, 64, 64, r * r * c_out), device=device, dtype=torch.float16)
        pt_avg = measure_cuda_op(
            lambda: pytorch_batch_dense_pixel_shuffle(x_avg, r, c_out),
            rw_bytes=b_sz * 64 * 64 * r * r * c_out * 4,
            warmup=warmup,
            runs=runs,
        )
        del x_avg
        torch.cuda.empty_cache()

        records.append(
            {
                "batch_size": b_sz,
                "k4_fwd": k4_fwd,
                "pt_loop_fwd": pt_loop,
                "pt_max_fwd": pt_max,
                "pt_avg_fwd": pt_avg,
            }
        )

    return records


def run_ablations(device: torch.device, warmup: int, runs: int) -> Dict[str, Dict[str, float]]:
    """Run mode 0 vs 1, target_hw OFF vs ON, mixed batch, and Conv+PixelShuffle upscale block."""
    r, c_out = 2, 64
    hw_list = MIXED_HW_POOL
    results: Dict[str, Dict[str, float]] = {}

    for use_tgt in (False, True):
        x_packed, cu_seqlens, grid_hw, target_hw, out_hw_list = make_varlen_ps_inputs(
            hw_list, r, c_out, device, use_target_hw=use_tgt
        )
        cu_list = cu_seqlens.cpu().tolist()
        meta = build_pixel_shuffle_meta(cu_seqlens, grid_hw, upscale_factor=r, target_hw=target_hw)
        rw_fwd = compute_rw_bytes(meta.in_len, meta.out_len, r, c_out, include_bwd=False)
        suffix = "tgt_on" if use_tgt else "tgt_off"

        for mode in (0, 1):
            res = measure_cuda_op(
                lambda m=mode: varlen_pixel_shuffle(
                    x_packed, cu_seqlens, grid_hw, upscale_factor=r, target_hw=target_hw, meta=meta, mode=m
                )[0],
                rw_bytes=rw_fwd,
                warmup=warmup,
                runs=runs,
            )
            results[f"k4_mode{mode}_{suffix}"] = res

        results[f"pt_loop_{suffix}"] = measure_cuda_op(
            lambda: pytorch_loop_pixel_shuffle(x_packed, cu_list, hw_list, r, c_out, out_hw_list),
            rw_bytes=rw_fwd,
            warmup=warmup,
            runs=runs,
        )
        del x_packed
        torch.cuda.empty_cache()

    # End-to-end upscale block: VarlenConv2d(C, 4*C, 3, 1) + VarlenPixelShuffle(2) vs PyTorch loop Conv2d+PixelShuffle
    c_block = 64
    x_blk, cu_blk, hw_blk, _, _ = make_varlen_ps_inputs(hw_list, r=1, c_out=c_block, device=device)
    cu_blk_list = cu_blk.cpu().tolist()

    k_conv = VarlenConv2d(c_block, 4 * c_block, kernel_size=3, stride=1).to(device=device, dtype=torch.float16)
    k_ps = VarlenPixelShuffle(upscale_factor=2, mode=0)
    pt_conv = nn.Conv2d(c_block, 4 * c_block, kernel_size=3, stride=1, padding=1, bias=False).to(
        device=device, dtype=torch.float16
    )
    pt_ps = nn.PixelShuffle(upscale_factor=2)
    imgs_nchw = [
        x_blk[cu_blk_list[i] : cu_blk_list[i + 1]].view(1, h, w, c_block).permute(0, 3, 1, 2).contiguous()
        for i, (h, w) in enumerate(hw_list)
    ]

    rw_blk = x_blk.numel() * 2 + x_blk.numel() * 4 * 2
    results["upscale_block_k2_k4"] = measure_cuda_op(
        lambda: k_ps(*k_conv(x_blk, cu_blk, hw_blk))[0],
        rw_bytes=rw_blk,
        warmup=warmup,
        runs=runs,
    )
    results["upscale_block_pt_loop"] = measure_cuda_op(
        lambda: torch.cat([pt_ps(pt_conv(img)).flatten(2) for img in imgs_nchw], dim=2),
        rw_bytes=rw_blk,
        warmup=warmup,
        runs=runs,
    )

    del x_blk, k_conv, pt_conv, imgs_nchw
    torch.cuda.empty_cache()
    return results


def plot_charts(
    channel_records: List[Dict[str, object]],
    batch_records: List[Dict[str, object]],
    ablation_results: Dict[str, Dict[str, float]],
    save_dir: str,
) -> None:
    """Generate 4 PNG benchmark charts in save_dir."""
    os.makedirs(save_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. bench_k4_latency.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, r in enumerate((2, 4)):
        sub = [rec for rec in channel_records if rec["r"] == r]
        cs = [rec["c_out"] for rec in sub]
        axes[idx].plot(cs, [rec["k4_fwd"]["latency_ms"] for rec in sub], "o-", label="K4 Fwd (mode=0)", linewidth=2)
        axes[idx].plot(cs, [rec["pt_loop_fwd"]["latency_ms"] for rec in sub], "s--", label="PyTorch Loop Fwd")
        axes[idx].plot(cs, [rec["pt_max_fwd"]["latency_ms"] for rec in sub], "^:", label="Batch Pad-Max Fwd")
        axes[idx].plot(cs, [rec["k4_fwdbwd"]["latency_ms"] for rec in sub], "d-", label="K4 Fwd+Bwd")
        axes[idx].plot(cs, [rec["pt_loop_fwdbwd"]["latency_ms"] for rec in sub], "x--", label="PyTorch Loop Fwd+Bwd")
        axes[idx].set_title(f"Latency vs Channels (r={r}, FP16)")
        axes[idx].set_xlabel("Output Channels (C)")
        axes[idx].set_ylabel("Latency (ms)")
        axes[idx].set_xscale("log", base=2)
        axes[idx].set_xticks(cs)
        axes[idx].set_xticklabels([str(c) for c in cs])
        axes[idx].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "bench_k4_latency.png"), dpi=150)
    plt.close(fig)

    # 2. bench_k4_bandwidth.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for idx, r in enumerate((2, 4)):
        sub = [rec for rec in channel_records if rec["r"] == r]
        cs = [rec["c_out"] for rec in sub]
        axes[idx].plot(cs, [rec["memcpy_ceiling_gbps"] for rec in sub], "k--", label="Memcpy Ceiling (clone)", linewidth=2)
        axes[idx].plot(cs, [rec["k4_fwd"]["bandwidth_gbps"] for rec in sub], "o-", label="K4 Fwd Eff. BW", linewidth=2)
        axes[idx].plot(cs, [rec["pt_loop_fwd"]["bandwidth_gbps"] for rec in sub], "s--", label="PyTorch Loop Eff. BW")
        axes[idx].set_title(f"Effective Bandwidth vs Memcpy Ceiling (r={r})")
        axes[idx].set_xlabel("Output Channels (C)")
        axes[idx].set_ylabel("Effective Bandwidth (GB/s)")
        axes[idx].set_xscale("log", base=2)
        axes[idx].set_xticks(cs)
        axes[idx].set_xticklabels([str(c) for c in cs])
        axes[idx].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "bench_k4_bandwidth.png"), dpi=150)
    plt.close(fig)

    # 3. bench_k4_vram.png
    fig, ax = plt.subplots(figsize=(8, 5))
    bs = [rec["batch_size"] for rec in batch_records]
    ax.plot(bs, [rec["k4_fwd"]["peak_vram_mb"] for rec in batch_records], "o-", label="K4 VarlenPixelShuffle", linewidth=2)
    ax.plot(bs, [rec["pt_loop_fwd"]["peak_vram_mb"] for rec in batch_records], "s--", label="PyTorch Loop")
    ax.plot(bs, [rec["pt_max_fwd"]["peak_vram_mb"] for rec in batch_records], "^:", label="Batch Pad-Max")
    ax.plot(bs, [rec["pt_avg_fwd"]["peak_vram_mb"] for rec in batch_records], "v-.", label="Batch Resize-Avg (64x64)")
    ax.set_title("Peak VRAM Scaling Across Mixed-Resolution Batch Size (r=2, C=64)")
    ax.set_xlabel("Batch Size (B)")
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_xticks(bs)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "bench_k4_vram.png"), dpi=150)
    plt.close(fig)

    # 4. bench_k4_ablation.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ab_labels = [
        "k4_mode0_tgt_off",
        "k4_mode1_tgt_off",
        "pt_loop_tgt_off",
        "k4_mode0_tgt_on",
        "k4_mode1_tgt_on",
        "pt_loop_tgt_on",
    ]
    ab_vals = [ablation_results[k]["latency_ms"] for k in ab_labels]
    axes[0].bar(range(len(ab_labels)), ab_vals, color=["#1f77b4", "#2ca02c", "#ff7f0e"] * 2)
    axes[0].set_xticks(range(len(ab_labels)))
    axes[0].set_xticklabels(["M0\nNoCrop", "M1\nNoCrop", "PT\nNoCrop", "M0\nCrop", "M1\nCrop", "PT\nCrop"], fontsize=8)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("K4 Mode (0 vs 1) & target_hw Ablation (Mixed Batch)")

    blk_labels = ["upscale_block_k2_k4", "upscale_block_pt_loop"]
    blk_vals = [ablation_results[k]["latency_ms"] for k in blk_labels]
    axes[1].bar(["VarlenConv2d +\nVarlenPixelShuffle", "PyTorch Loop\nConv2d + PixelShuffle"], blk_vals, color=["#1f77b4", "#ff7f0e"])
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("End-to-End Upscale Block (C=64 -> 4C -> C, r=2)")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "bench_k4_ablation.png"), dpi=150)
    plt.close(fig)


def print_summary(
    channel_records: List[Dict[str, object]],
    ablation_results: Dict[str, Dict[str, float]],
) -> None:
    """Print concise Markdown summary tables."""
    print("\n### K4 Channel & Upscale Sweep (FP16)")
    print("| r | C | Memcpy Ceiling (GB/s) | K4 Fwd (ms) | K4 Eff BW (GB/s) | PT Loop Fwd (ms) | Speedup |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for rec in channel_records:
        k4_ms = rec["k4_fwd"]["latency_ms"]
        pt_ms = rec["pt_loop_fwd"]["latency_ms"]
        sp = pt_ms / k4_ms if k4_ms > 0 else float("nan")
        print(
            f"| {rec['r']} | {rec['c_out']} | {rec['memcpy_ceiling_gbps']:.1f} | "
            f"{k4_ms:.3f} | {rec['k4_fwd']['bandwidth_gbps']:.1f} | {pt_ms:.3f} | {sp:.2f}x |"
        )

    print("\n### K4 Ablation Summary")
    print("| Case | Latency (ms) | Eff BW (GB/s) | Peak VRAM (MB) |")
    print("|---|---:|---:|---:|")
    for name, metrics in ablation_results.items():
        print(f"| {name} | {metrics['latency_ms']:.3f} | {metrics['bandwidth_gbps']:.1f} | {metrics['peak_vram_mb']:.2f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark K4 VarlenPixelShuffle vs PyTorch baselines.")
    parser.add_argument("--save-dir", type=str, default="Assets", help="Directory to save 4 PNG charts & JSON.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations per measurement.")
    parser.add_argument("--runs", type=int, default=20, help="Timed iterations for median latency.")
    parser.add_argument("--include-compile", action="store_true", help="Also benchmark torch.compile baseline.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run K4 benchmarks.")

    device = torch.device("cuda")
    torch.manual_seed(42)

    channel_records = run_channel_sweep(device, include_compile=args.include_compile, warmup=args.warmup, runs=args.runs)
    batch_records = run_batch_scaling_sweep(device, warmup=args.warmup, runs=args.runs)
    ablation_results = run_ablations(device, warmup=args.warmup, runs=args.runs)

    plot_charts(channel_records, batch_records, ablation_results, save_dir=args.save_dir)
    print_summary(channel_records, ablation_results)

    summary_path = os.path.join(args.save_dir, "bench_k4_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "channel_sweep": channel_records,
                "batch_scaling": batch_records,
                "ablations": ablation_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved 4 PNG charts and JSON summary to {args.save_dir}/")


if __name__ == "__main__":
    main()
