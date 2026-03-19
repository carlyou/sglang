"""Auto-tuning script for CUTLASS GEMM kernels.

Benchmarks pre-compiled CUTLASS config variants and selects the optimal
config_id for each batch size (M). Outputs JSON config files that can be
loaded by the runtime config loader.

Usage:
    python tuning_cutlass_gemm.py --kernel w4a8_moe --N 4096 --K 7168 \
        --num-experts 256 --topk 8

    # With Ray for multi-GPU parallelism:
    python tuning_cutlass_gemm.py --kernel w4a8_moe --N 4096 --K 7168 \
        --num-experts 256 --topk 8 --use-ray
"""

import argparse
import itertools
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from common_utils import (
    get_config_ids,
    get_cutlass_config_registry,
    get_default_batch_sizes,
    save_configs,
)

from sglang.srt.layers.moe.cutlass_gemm_config import get_cutlass_config_file_name
from sglang.srt.utils import get_device_name


def _create_w4a8_moe_test_data(
    M: int,
    N: int,
    K: int,
    num_experts: int,
    topk: int,
    device: torch.device,
) -> dict:
    """Create synthetic test data for W4A8 MoE GEMM benchmarking."""
    total_m = M * topk

    # Activations in FP8
    a = torch.randn(total_m, K, device=device).to(torch.float8_e4m3fn)
    # Weights in packed int4 (stored as int8, K//2 columns)
    b = torch.randint(-8, 7, (num_experts, N, K // 2), dtype=torch.int8, device=device)
    # Output
    d = torch.empty(total_m, N, device=device, dtype=torch.bfloat16)
    # Scales
    a_scales = torch.ones(1, device=device, dtype=torch.float32)
    b_scales = torch.randn(
        num_experts, K // 128, N * 8, device=device, dtype=torch.float32
    ).abs()

    # Distribute tokens uniformly across experts
    tokens_per_expert = total_m // num_experts
    offsets = torch.arange(
        0, total_m + 1, tokens_per_expert, device=device, dtype=torch.int32
    )
    # Clamp last offset
    if offsets.shape[0] > num_experts + 1:
        offsets = offsets[: num_experts + 1]
    offsets[-1] = total_m
    expert_offsets = offsets[:-1]

    # Problem sizes: each expert gets tokens_per_expert x N x K
    problem_sizes = torch.zeros(num_experts, 3, device=device, dtype=torch.int32)
    for i in range(num_experts):
        start = offsets[i].item()
        end = offsets[i + 1].item()
        problem_sizes[i, 0] = end - start
        problem_sizes[i, 1] = N
        problem_sizes[i, 2] = K

    # Strides
    a_strides = torch.full((num_experts, 1), K, device=device, dtype=torch.int64)
    b_strides = torch.full((num_experts, 1), K // 2, device=device, dtype=torch.int64)
    d_strides = torch.full((num_experts, 1), N, device=device, dtype=torch.int64)
    s_strides = torch.full((num_experts, 1), N * 8, device=device, dtype=torch.int64)

    return {
        "d": d,
        "a": a,
        "b": b,
        "a_scales": a_scales,
        "b_scales": b_scales,
        "expert_offsets": expert_offsets,
        "problem_sizes": problem_sizes,
        "a_strides": a_strides,
        "b_strides": b_strides,
        "d_strides": d_strides,
        "s_strides": s_strides,
        "topk": topk,
    }


def benchmark_config(
    config_id: int,
    M: int,
    N: int,
    K: int,
    num_experts: int,
    topk: int,
    num_iters: int = 100,
    num_warmup: int = 10,
) -> Optional[float]:
    """Benchmark a single config_id and return average time in microseconds.

    Returns None if the config fails (e.g., invalid for the given shape).
    """
    from sgl_kernel import cutlass_w4a8_moe_mm

    device = torch.device("cuda")
    data = _create_w4a8_moe_test_data(M, N, K, num_experts, topk, device)
    chunk_size = 128

    # Warmup
    try:
        for _ in range(num_warmup):
            cutlass_w4a8_moe_mm(
                data["d"],
                data["a"],
                data["b"],
                data["a_scales"],
                data["b_scales"],
                data["expert_offsets"],
                data["problem_sizes"],
                data["a_strides"],
                data["b_strides"],
                data["d_strides"],
                data["s_strides"],
                chunk_size,
                topk,
                config_id,
            )
        torch.cuda.synchronize()
    except Exception as e:
        print(f"  Config {config_id} failed for M={M}: {e}")
        return None

    # Flush L2 cache
    cache_flush = torch.empty(int(256e6 // 4), dtype=torch.int32, device=device)
    cache_flush.zero_()
    del cache_flush

    # Benchmark
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]

    for i in range(num_iters):
        start_events[i].record()
        cutlass_w4a8_moe_mm(
            data["d"],
            data["a"],
            data["b"],
            data["a_scales"],
            data["b_scales"],
            data["expert_offsets"],
            data["problem_sizes"],
            data["a_strides"],
            data["b_strides"],
            data["d_strides"],
            data["s_strides"],
            chunk_size,
            topk,
            config_id,
        )
        end_events[i].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) * 1000 for s, e in zip(start_events, end_events)]  # us
    return sum(times) / len(times)


def tune_batch_size(
    M: int,
    N: int,
    K: int,
    num_experts: int,
    topk: int,
    config_ids: List[int],
    num_iters: int = 100,
) -> Tuple[int, float]:
    """Find the best config_id for a given M. Returns (best_config_id, best_time_us)."""
    best_id = -1
    best_time = float("inf")

    for cid in config_ids:
        t = benchmark_config(cid, M, N, K, num_experts, topk, num_iters=num_iters)
        if t is not None and t < best_time:
            best_time = t
            best_id = cid
            desc = get_cutlass_config_registry("w4a8_moe", 90)[cid]
            print(
                f"  M={M:>5d} config_id={cid:>2d} "
                f"({desc['schedule']} {desc['tile_m']}x{desc['tile_n']}x{desc['tile_k']} "
                f"cluster={desc['cluster_m']}x{desc['cluster_n']}x{desc['cluster_k']}) "
                f"time={t:.2f} us *"
            )
        elif t is not None:
            desc = get_cutlass_config_registry("w4a8_moe", 90)[cid]
            print(
                f"  M={M:>5d} config_id={cid:>2d} "
                f"({desc['schedule']} {desc['tile_m']}x{desc['tile_n']}x{desc['tile_k']} "
                f"cluster={desc['cluster_m']}x{desc['cluster_n']}x{desc['cluster_k']}) "
                f"time={t:.2f} us"
            )

    return best_id, best_time


def main():
    parser = argparse.ArgumentParser(description="Auto-tune CUTLASS GEMM kernels")
    parser.add_argument("--kernel", type=str, default="w4a8_moe", choices=["w4a8_moe"])
    parser.add_argument("--N", type=int, required=True, help="N dimension")
    parser.add_argument("--K", type=int, required=True, help="K dimension")
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--num-iters", type=int, default=100, help="Benchmark iterations"
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Custom batch sizes to tune (default: standard set)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for config files",
    )
    parser.add_argument(
        "--config-ids",
        type=int,
        nargs="+",
        default=None,
        help="Subset of config_ids to benchmark (default: all)",
    )
    args = parser.parse_args()

    batch_sizes = args.batch_sizes or get_default_batch_sizes()
    config_ids = args.config_ids or get_config_ids(args.kernel, 90)

    print(f"Tuning {args.kernel} kernel: N={args.N}, K={args.K}")
    print(f"  num_experts={args.num_experts}, topk={args.topk}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Config IDs: {config_ids}")
    print(f"  Device: {get_device_name()}")
    print()

    best_configs: Dict[int, Any] = {}

    for M in batch_sizes:
        print(f"Tuning M={M}...")
        best_id, best_time = tune_batch_size(
            M,
            args.N,
            args.K,
            args.num_experts,
            args.topk,
            config_ids,
            num_iters=args.num_iters,
        )
        if best_id >= 0:
            registry = get_cutlass_config_registry(args.kernel, 90)
            best_configs[M] = {
                "config_id": best_id,
                **{k: v for k, v in registry[best_id].items() if k != "config_id"},
            }
            print(f"  -> Best for M={M}: config_id={best_id}, time={best_time:.2f} us")
        else:
            print(f"  -> No valid config found for M={M}, will use hardcoded dispatch")
        print()

    # Save configs
    if best_configs:
        filename = get_cutlass_config_file_name(args.kernel, args.N, args.K)
        output_dir = args.output_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "python",
            "sglang",
            "srt",
            "layers",
            "moe",
            "cutlass_gemm_configs",
        )
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, filename)
        save_configs(best_configs, output_path)
        print(f"Saved config to {output_path}")


if __name__ == "__main__":
    main()
