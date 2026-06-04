"""
Inference Profiling & Benchmarking Module for Hi-MambaSR.

Measures latency, throughput, and memory footprint across multiple resolutions
and batch sizes. Compares against reference models when available.

Usage:
    python scripts/benchmark.py -cn config_mamba model.load_model=path/to/checkpoint.ckpt

Outputs:
    - Console table with latency/memory per resolution
    - CSV export to evaluation_results/benchmark_profile.csv
    - W&B logging (if connected)
"""

import os
import sys
import time
import logging
import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

# Ensure project imports resolve
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
for _p in (_ROOT_DIR, os.path.join(_ROOT_DIR, "Hi-MambaSR")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

log = logging.getLogger(__name__)


def measure_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int],
    device: torch.device,
    warmup_runs: int = 5,
    benchmark_runs: int = 20,
) -> Dict[str, float]:
    """Measure inference latency with GPU synchronization.

    Args:
        model: Hi-MambaSR model in eval mode.
        input_shape: (B, C, H, W) input tensor shape.
        device: Target compute device.
        warmup_runs: Number of warmup iterations (excluded from timing).
        benchmark_runs: Number of timed iterations.

    Returns:
        Dict with 'mean_ms', 'std_ms', 'min_ms', 'max_ms', 'fps'.
    """
    dummy = torch.randn(input_shape, device=device)

    # Warmup — fills CUDA caches, triggers JIT compilation
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Timed runs
    timings = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000)  # ms

    timings = np.array(timings)
    return {
        "mean_ms": float(timings.mean()),
        "std_ms": float(timings.std()),
        "min_ms": float(timings.min()),
        "max_ms": float(timings.max()),
        "fps": float(1000.0 / timings.mean()) if timings.mean() > 0 else 0,
    }


def measure_memory(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int],
    device: torch.device,
) -> Dict[str, float]:
    """Measure peak GPU memory during inference.

    Args:
        model: Hi-MambaSR model in eval mode.
        input_shape: (B, C, H, W) input tensor shape.
        device: Target compute device.

    Returns:
        Dict with 'peak_mb', 'allocated_mb', 'reserved_mb'.
    """
    if device.type != "cuda":
        return {"peak_mb": 0, "allocated_mb": 0, "reserved_mb": 0}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    dummy = torch.randn(input_shape, device=device)
    with torch.no_grad():
        _ = model(dummy)
        torch.cuda.synchronize()

    return {
        "peak_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "allocated_mb": torch.cuda.memory_allocated(device) / (1024 ** 2),
        "reserved_mb": torch.cuda.memory_reserved(device) / (1024 ** 2),
    }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def run_benchmark(
    model: nn.Module,
    device: torch.device,
    resolutions: List[Tuple[int, int]] = None,
    batch_sizes: List[int] = None,
    scale: int = 4,
) -> List[Dict]:
    """Run complete benchmark across resolutions and batch sizes.

    Args:
        model: Hi-MambaSR model in eval mode.
        device: Target compute device.
        resolutions: List of (H, W) LR input resolutions.
        batch_sizes: List of batch sizes to test.
        scale: Super-resolution scale factor.

    Returns:
        List of result dicts for each (resolution, batch_size) combination.
    """
    if resolutions is None:
        # Standard SR benchmark resolutions (LR side)
        resolutions = [(128, 128), (256, 256), (512, 512)]
    if batch_sizes is None:
        batch_sizes = [1, 2, 4]

    model.eval()
    results = []
    param_info = count_parameters(model)

    for h, w in resolutions:
        for bs in batch_sizes:
            input_shape = (bs, 3, h, w)
            output_shape = (bs, 3, h * scale, w * scale)
            tag = f"{h}x{w}_bs{bs}"

            log.info(f"Benchmarking: LR={h}x{w}, BS={bs}, Output={h*scale}x{w*scale}")

            try:
                latency = measure_latency(model, input_shape, device)
                memory = measure_memory(model, input_shape, device)

                result = {
                    "lr_resolution": f"{h}x{w}",
                    "hr_resolution": f"{h*scale}x{w*scale}",
                    "batch_size": bs,
                    "latency_mean_ms": latency["mean_ms"],
                    "latency_std_ms": latency["std_ms"],
                    "latency_min_ms": latency["min_ms"],
                    "latency_max_ms": latency["max_ms"],
                    "fps": latency["fps"],
                    "peak_vram_mb": memory["peak_mb"],
                    "allocated_vram_mb": memory["allocated_mb"],
                    "total_params": param_info["total_params"],
                    "trainable_params": param_info["trainable_params"],
                }
                results.append(result)

                print(
                    f"  {tag}: {latency['mean_ms']:.1f}±{latency['std_ms']:.1f} ms | "
                    f"FPS: {latency['fps']:.1f} | "
                    f"Peak VRAM: {memory['peak_mb']:.0f} MB"
                )

            except torch.cuda.OutOfMemoryError:
                log.warning(f"  {tag}: OOM — skipping")
                results.append({
                    "lr_resolution": f"{h}x{w}",
                    "hr_resolution": f"{h*scale}x{w*scale}",
                    "batch_size": bs,
                    "latency_mean_ms": float("nan"),
                    "fps": 0,
                    "peak_vram_mb": float("nan"),
                    "error": "OOM",
                })
                torch.cuda.empty_cache()

    return results


def print_summary_table(results: List[Dict]) -> None:
    """Print a formatted summary table to console."""
    print("\n" + "=" * 90)
    print(f"{'Resolution':<15} {'BS':<5} {'Latency (ms)':<20} {'FPS':<10} {'Peak VRAM (MB)':<15}")
    print("=" * 90)
    for r in results:
        if "error" in r:
            print(f"{r['lr_resolution']:<15} {r['batch_size']:<5} {'OOM':<20} {'—':<10} {'—':<15}")
        else:
            lat = f"{r['latency_mean_ms']:.1f} ± {r['latency_std_ms']:.1f}"
            print(
                f"{r['lr_resolution']:<15} {r['batch_size']:<5} "
                f"{lat:<20} {r['fps']:<10.1f} {r['peak_vram_mb']:<15.0f}"
            )
    print("=" * 90)

    # Parameter count
    if results:
        r = results[0]
        total_m = r.get("total_params", 0) / 1e6
        train_m = r.get("trainable_params", 0) / 1e6
        print(f"\nModel Parameters: {total_m:.2f}M total, {train_m:.2f}M trainable")
    print()


def save_benchmark_csv(results: List[Dict], filepath: str) -> None:
    """Export benchmark results to CSV."""
    import pandas as pd
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(filepath, index=False)
    log.info(f"Benchmark results saved to: {filepath}")


if __name__ == "__main__":
    import hydra
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description="Hi-MambaSR Inference Benchmark")
    parser.add_argument("--config", type=str, default="conf/config_mamba.yaml",
                        help="Path to config file")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.ckpt or .pth)")
    parser.add_argument("--output", type=str, default="evaluation_results/benchmark_profile.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Load config
    cfg = OmegaConf.load(args.config)
    cfg.model.load_model = args.checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model
    from scripts.model_config import model_selection
    model = model_selection(cfg, str(device))
    model = model.to(device)
    model.eval()

    print(f"\n{'='*60}")
    print(f"  Hi-MambaSR Inference Benchmark")
    print(f"  Device: {device}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"{'='*60}\n")

    results = run_benchmark(model, device)
    print_summary_table(results)
    save_benchmark_csv(results, args.output)
