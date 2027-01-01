#!/usr/bin/env python3
"""TileLang BF16 GEMM for NVIDIA GB10 (SM121).

Computes C = A @ B with BF16 inputs/output and FP32 accumulation.
The matrix layouts match bf16/gemm_v14.cu: A[M,K], B[K,N], C[M,N],
all row-major. The benchmark uses preallocated outputs and CUDA Graphs so
Python launch overhead does not distort short kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tilelang
import tilelang.language as T
from tilelang.transform import PassConfigKey


@dataclass(frozen=True)
class Config:
    name: str
    block_m: int
    block_n: int
    block_k: int
    stages: int
    threads: int
    policy: str = "Square"
    panel_size: int = 8
    shared_epilogue: bool = False
    disable_warp_specialized: bool = True
    arch: str = "sm_121"
    unroll_factor: int | None = None
    loop_epilogue: bool = False
    swizzle_order: str = "row"
    enable_swizzle: bool = True
    eviction_policy: str | None = None
    reg_usage_level: int | None = None
    layout_cost_model: str | None = None


CONFIGS = {
    # Closest Level-2 counterpart of the large v14 configuration.
    "big": Config("big", 128, 256, 64, 2, 256),
    "big_shared": Config("big_shared", 128, 256, 64, 2, 256, shared_epilogue=True),
    "big_auto_ws_121a": Config(
        "big_auto_ws_121a",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_unroll2": Config(
        "big_auto_ws_121a_unroll2",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        unroll_factor=2,
    ),
    "big_auto_ws_121a_panel4": Config(
        "big_auto_ws_121a_panel4",
        128,
        256,
        64,
        2,
        256,
        panel_size=4,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_panel16": Config(
        "big_auto_ws_121a_panel16",
        128,
        256,
        64,
        2,
        256,
        panel_size=16,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_direct": Config(
        "big_auto_ws_121a_direct",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=False,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_loop_epilogue": Config(
        "big_auto_ws_121a_loop_epilogue",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        loop_epilogue=True,
    ),
    "big_auto_ws_121a_column8": Config(
        "big_auto_ws_121a_column8",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        swizzle_order="column",
    ),
    "big_auto_ws_121a_noswizzle": Config(
        "big_auto_ws_121a_noswizzle",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        enable_swizzle=False,
    ),
    "big_auto_ws_121a_evictfirst": Config(
        "big_auto_ws_121a_evictfirst",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        eviction_policy="evict_first",
    ),
    "big_auto_ws_121a_evictlast": Config(
        "big_auto_ws_121a_evictlast",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        eviction_policy="evict_last",
    ),
    "big_auto_ws_121a_reglevel5": Config(
        "big_auto_ws_121a_reglevel5",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        reg_usage_level=5,
    ),
    "big_auto_ws_121a_io_aware": Config(
        "big_auto_ws_121a_io_aware",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
        layout_cost_model="io-aware",
    ),
    "big_auto_ws_121a_direct_io_aware": Config(
        "big_auto_ws_121a_direct_io_aware",
        128,
        256,
        64,
        2,
        256,
        shared_epilogue=False,
        disable_warp_specialized=False,
        arch="sm_121a",
        layout_cost_model="io-aware",
    ),
    "b64n256_auto_ws_121a": Config(
        "b64n256_auto_ws_121a",
        64,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "b96n256_auto_ws_121a": Config(
        "b96n256_auto_ws_121a",
        96,
        256,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_bk32s2": Config(
        "big_auto_ws_121a_bk32s2",
        128,
        256,
        32,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_bk32s3": Config(
        "big_auto_ws_121a_bk32s3",
        128,
        256,
        32,
        3,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "big_auto_ws_121a_bk32s4": Config(
        "big_auto_ws_121a_bk32s4",
        128,
        256,
        32,
        4,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "b96n128_auto_ws_121a_s2": Config(
        "b96n128_auto_ws_121a_s2",
        96,
        128,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "b96n128_auto_ws_121a_s3": Config(
        "b96n128_auto_ws_121a_s3",
        96,
        128,
        64,
        3,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "b64n128_auto_ws_121a_s3": Config(
        "b64n128_auto_ws_121a_s3",
        64,
        128,
        64,
        3,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "mid_auto_ws_121a": Config(
        "mid_auto_ws_121a",
        128,
        128,
        64,
        2,
        256,
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    # More blocks per SM and a smaller epilogue than big.
    "mid": Config("mid", 128, 128, 64, 2, 256),
    "mid_shared": Config("mid_shared", 128, 128, 64, 2, 256, shared_epilogue=True),
    # FullRow gives 8x1 warps, matching v14's 128x64 SmallCfg warp shape.
    "small": Config("small", 128, 64, 64, 2, 256, policy="FullRow"),
    "small3": Config("small3", 128, 64, 64, 3, 256, policy="FullRow"),
    "small_shared2": Config(
        "small_shared2", 128, 64, 64, 2, 256, policy="FullRow", shared_epilogue=True
    ),
    "small_shared3": Config(
        "small_shared3", 128, 64, 64, 3, 256, policy="FullRow", shared_epilogue=True
    ),
    "small_shared4": Config(
        "small_shared4", 128, 64, 64, 4, 256, policy="FullRow", shared_epilogue=True
    ),
    "small_auto_ws_121a_s2": Config(
        "small_auto_ws_121a_s2",
        128,
        64,
        64,
        2,
        256,
        policy="FullRow",
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "small_auto_ws_121a_s3": Config(
        "small_auto_ws_121a_s3",
        128,
        64,
        64,
        3,
        256,
        policy="FullRow",
        shared_epilogue=True,
        disable_warp_specialized=False,
        arch="sm_121a",
    ),
    "small_bk128_shared2": Config(
        "small_bk128_shared2", 128, 64, 128, 2, 256, policy="FullRow", shared_epilogue=True
    ),
    # Rectangular CTAs vary ILP and grid filling without changing the output shape.
    "rect64x128_shared3": Config("rect64x128_shared3", 64, 128, 64, 3, 128, shared_epilogue=True),
    "rect64x128_shared4": Config("rect64x128_shared4", 64, 128, 64, 4, 128, shared_epilogue=True),
    "rect32x128_shared2": Config("rect32x128_shared2", 32, 128, 64, 2, 128, shared_epilogue=True),
    "rect32x128_shared3": Config("rect32x128_shared3", 32, 128, 64, 3, 128, shared_epilogue=True),
    # 64x64 gives 64 CTAs at 512^3. Two stages leave enough shared memory
    # for multiple resident CTAs; three stages trade residency for prefetch depth.
    "tile64_2": Config("tile64_2", 64, 64, 64, 2, 128),
    "tile64_shared2": Config("tile64_shared2", 64, 64, 64, 2, 128, shared_epilogue=True),
    "tile64": Config("tile64", 64, 64, 64, 3, 128),
    "tile64_shared": Config("tile64_shared", 64, 64, 64, 3, 128, shared_epilogue=True),
    "tile64_row": Config("tile64_row", 64, 64, 64, 3, 128, policy="FullRow"),
}


def build_kernel(m: int, n: int, k: int, cfg: Config):
    dtype = "bfloat16"
    accum_dtype = "float32"

    @T.prim_func
    def gemm(
        a: T.Tensor((m, k), dtype),
        b: T.Tensor((k, n), dtype),
        c: T.Tensor((m, n), dtype),
    ):
        with T.Kernel(
            T.ceildiv(n, cfg.block_n),
            T.ceildiv(m, cfg.block_m),
            threads=cfg.threads,
        ) as (bx, by):
            a_shared = T.alloc_shared((cfg.block_m, cfg.block_k), dtype)
            b_shared = T.alloc_shared((cfg.block_k, cfg.block_n), dtype)
            c_local = T.alloc_fragment((cfg.block_m, cfg.block_n), accum_dtype)
            if cfg.shared_epilogue:
                c_shared = T.alloc_shared((cfg.block_m, cfg.block_n), dtype)

            T.use_swizzle(
                panel_size=cfg.panel_size,
                order=cfg.swizzle_order,
                enable=cfg.enable_swizzle,
            )
            T.clear(c_local)

            pipeline_annotations = {}
            if cfg.unroll_factor is not None:
                pipeline_annotations["pragma_unroll_factor"] = cfg.unroll_factor
            for ko in T.Pipelined(
                T.ceildiv(k, cfg.block_k),
                num_stages=cfg.stages,
                annotations=pipeline_annotations,
            ):
                T.copy(
                    a[by * cfg.block_m, ko * cfg.block_k],
                    a_shared,
                    eviction_policy=cfg.eviction_policy,
                )
                T.copy(
                    b[ko * cfg.block_k, bx * cfg.block_n],
                    b_shared,
                    eviction_policy=cfg.eviction_policy,
                )
                T.gemm(
                    a_shared,
                    b_shared,
                    c_local,
                    policy=getattr(T.GemmWarpPolicy, cfg.policy),
                )

            if cfg.shared_epilogue:
                if cfg.loop_epilogue:
                    for i, j in T.Parallel(cfg.block_m, cfg.block_n):
                        c_shared[i, j] = c_local[i, j]
                else:
                    T.copy(c_local, c_shared)
                T.copy(c_shared, c[by * cfg.block_m, bx * cfg.block_n])
            else:
                T.copy(c_local, c[by * cfg.block_m, bx * cfg.block_n])

    pass_configs = {
        PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: cfg.disable_warp_specialized,
    }
    if cfg.reg_usage_level is not None:
        pass_configs[PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL] = cfg.reg_usage_level
    if cfg.layout_cost_model is not None:
        pass_configs[PassConfigKey.TL_LAYOUT_COST_MODEL] = cfg.layout_cost_model

    return tilelang.compile(
        gemm,
        out_idx=None,
        target={"kind": "cuda", "arch": cfg.arch},
        pass_configs=pass_configs,
    )


def capture_graph(fn, nodes: int):
    # Warm up before capture so library initialization and algorithm selection
    # happen outside the graph.
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            fn()
    return graph


@dataclass
class Measurement:
    latency_ms: float
    warmup_device_ms: float
    window_device_ms: float
    window_replays: int


def elapsed_replays(graph, repetitions: int):
    """Measure one uninterrupted batch, excluding host gaps between batches."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def measure_graph(graph, nodes: int, warmup_ms: float = 30.0, measure_ms: float = 20.0):
    """Return latency per captured GEMM call with device-time windows."""
    warmup_device_ms = 0.0
    warmup_replays = 0
    while warmup_device_ms < warmup_ms and warmup_replays < 100000:
        # Accumulate independent device-time batches rather than one long event
        # interval that would include Python/event-synchronization idle gaps.
        warmup_device_ms += elapsed_replays(graph, 4)
        warmup_replays += 4

    if warmup_device_ms <= 0.0:
        raise RuntimeError("CUDA Graph replay produced a zero-length warmup window")
    graph_ms = warmup_device_ms / warmup_replays
    repetitions = min(100000, max(3, math.ceil(measure_ms / max(graph_ms, 1e-9))))
    window_device_ms = elapsed_replays(graph, repetitions)
    if window_device_ms <= 0.0:
        raise RuntimeError("CUDA Graph replay produced a zero-length measurement window")
    # Guarantee the actual measured device window, not merely its estimate.
    for _ in range(3):
        if window_device_ms >= measure_ms:
            break
        repetitions = math.ceil(repetitions * measure_ms / window_device_ms) + 1
        window_device_ms = elapsed_replays(graph, repetitions)
    if window_device_ms < measure_ms:
        raise RuntimeError(
            f"Measurement window {window_device_ms:.3f} ms is shorter than {measure_ms:.3f} ms"
        )
    return Measurement(
        latency_ms=window_device_ms / (repetitions * nodes),
        warmup_device_ms=warmup_device_ms,
        window_device_ms=window_device_ms,
        window_replays=repetitions,
    )


def error_metrics(actual: torch.Tensor, expected: torch.Tensor):
    actual_f = actual.float()
    expected_f = expected.float()
    difference = actual_f - expected_f
    max_abs = difference.abs().max().item()
    max_rel = (difference.abs() / expected_f.abs().clamp_min(1.0)).max().item()
    l2_error = difference.square().sum().sqrt()
    l2_reference = expected_f.square().sum().sqrt()
    if l2_reference.item() == 0.0:
        rel_l2 = 0.0 if l2_error.item() == 0.0 else math.inf
    else:
        rel_l2 = (l2_error / l2_reference).item()
    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "rel_l2": rel_l2,
        "bit_exact": torch.equal(actual, expected),
        "pass": max_rel < 8e-3,
    }


def validate_graph(graph, output: torch.Tensor, expected: torch.Tensor, label: str):
    """Prove replay recomputes the output instead of leaving stale data."""
    output.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    errors = error_metrics(output, expected)
    print(f"{label}_GRAPH_CORRECTNESS " + json.dumps(errors, sort_keys=True), flush=True)
    if not errors["pass"]:
        raise RuntimeError(f"{label} CUDA Graph replay failed correctness validation")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument(
        "--configs",
        default="big,mid,small,tile64",
        help=f"Comma-separated configurations; available: {','.join(CONFIGS)}",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--graph-nodes", type=int, default=20)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Append JSON Lines results")
    args = parser.parse_args()

    if args.m <= 0 or args.n <= 0 or args.k <= 0:
        raise ValueError("M/N/K must be positive")
    if args.m % 8 or args.n % 8 or args.k % 8:
        raise ValueError("M/N/K must be multiples of 8, matching the CUDA baseline")
    if args.rounds < 1 or args.graph_nodes < 1:
        raise ValueError("rounds and graph-nodes must be positive")

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    device = torch.device("cuda")
    m, n, k = args.m, args.n, args.k
    a = (torch.rand((m, k), device=device, dtype=torch.float32) * 2.0 - 1.0).bfloat16()
    b = (torch.rand((k, n), device=device, dtype=torch.float32) * 2.0 - 1.0).bfloat16()
    c = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    reference = torch.empty_like(c)
    torch.mm(a, b, out=reference)
    torch.cuda.synchronize()
    expected = reference.clone()

    print(f"torch={torch.__version__} tilelang={tilelang.__version__}")
    print(
        f"device={torch.cuda.get_device_name(0)} "
        f"capability={torch.cuda.get_device_capability(0)} "
        f"shape={m}x{n}x{k} dtype=bf16 accum=fp32"
    )
    print(f"benchmark=CUDA_Graph nodes={args.graph_nodes} rounds={args.rounds}")

    flops = 2.0 * m * n * k
    cublas_graph = capture_graph(lambda: torch.mm(a, b, out=reference), args.graph_nodes)
    validate_graph(cublas_graph, reference, expected, "CUBLAS")
    selected = [name.strip() for name in args.configs.split(",") if name.strip()]
    unknown = set(selected) - set(CONFIGS)
    if unknown:
        raise ValueError(f"Unknown configurations: {sorted(unknown)}")

    for name in selected:
        cfg = CONFIGS[name]
        print(f"\nCONFIG {name}: {json.dumps(asdict(cfg), sort_keys=True)}", flush=True)
        try:
            kernel = build_kernel(m, n, k, cfg)
            c.zero_()
            kernel(a, b, c)
            torch.cuda.synchronize()
            errors = error_metrics(c, expected)
            print("CORRECTNESS " + json.dumps(errors, sort_keys=True), flush=True)
            if not errors["pass"]:
                print("SKIP_BENCHMARK reason=correctness", flush=True)
                continue
            if args.source_dir is not None:
                args.source_dir.mkdir(parents=True, exist_ok=True)
                (args.source_dir / f"{name}_{m}x{n}x{k}.cu").write_text(
                    kernel.get_kernel_source(), encoding="utf-8"
                )

            tile_graph = capture_graph(lambda: kernel(a, b, c), args.graph_nodes)
            graph_errors = validate_graph(tile_graph, c, expected, "TILELANG")
            tile_samples = []
            cublas_samples = []
            tile_measurements = []
            cublas_measurements = []
            for round_index in range(args.rounds):
                # Reverse A/B order every other round to reduce fixed-order bias.
                if round_index % 2 == 0:
                    tile_measurement = measure_graph(tile_graph, args.graph_nodes)
                    cublas_measurement = measure_graph(cublas_graph, args.graph_nodes)
                else:
                    cublas_measurement = measure_graph(cublas_graph, args.graph_nodes)
                    tile_measurement = measure_graph(tile_graph, args.graph_nodes)
                tile_ms = tile_measurement.latency_ms
                cublas_ms = cublas_measurement.latency_ms
                tile_samples.append(tile_ms)
                cublas_samples.append(cublas_ms)
                tile_measurements.append(tile_measurement)
                cublas_measurements.append(cublas_measurement)
                print(
                    f"ROUND {round_index + 1} tilelang={tile_ms:.6f} ms "
                    f"({flops / tile_ms * 1e-9:.4f} TFLOPS) "
                    f"cublas={cublas_ms:.6f} ms ({flops / cublas_ms * 1e-9:.4f} TFLOPS) "
                    f"windows={tile_measurement.window_device_ms:.3f}/"
                    f"{cublas_measurement.window_device_ms:.3f} ms",
                    flush=True,
                )

            tile_median = statistics.median(tile_samples)
            cublas_median = statistics.median(cublas_samples)
            result = {
                "shape": [m, n, k],
                "config": asdict(cfg),
                "tilelang_ms": tile_median,
                "tilelang_tflops": flops / tile_median * 1e-9,
                "cublas_ms": cublas_median,
                "cublas_tflops": flops / cublas_median * 1e-9,
                "tilelang_over_cublas": cublas_median / tile_median,
                "tilelang_samples_ms": tile_samples,
                "cublas_samples_ms": cublas_samples,
                "tilelang_ms_range": [min(tile_samples), max(tile_samples)],
                "cublas_ms_range": [min(cublas_samples), max(cublas_samples)],
                "measurements": {
                    "tilelang": [asdict(item) for item in tile_measurements],
                    "cublas": [asdict(item) for item in cublas_measurements],
                },
                "correctness": errors,
                "graph_correctness": graph_errors,
            }
            print("RESULT " + json.dumps(result, sort_keys=True), flush=True)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, sort_keys=True) + "\n")
        except Exception as exc:
            print(f"CONFIG_FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
