#!/usr/bin/env python3
"""Lesson 03：手工 stage + TMA + mbarrier + shared/TMA-store BF16 GEMM。

与 Lesson 02 不同，本课不用 T.Pipelined 自动改写 K 循环，而是显式管理
stage 和 parity，避免生成码在每次迭代插入 CTA 级 __syncthreads()。
默认 256 个计算线程（T.ws(0,1)）+ 128 个生产线程（T.ws(2)）。
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
import tilelang
import tilelang.language as T

from gemm_bf16 import capture_graph, error_metrics, measure_graph, validate_graph


def build_kernel(m: int, n: int, k: int, shared_epilogue: bool = True):
    """Build the explicit pipeline. Tile sizes match v14 BigCfg by default."""
    bm, bn, bk = 128, 256, 64
    stages = 2
    compute_threads = 256
    producer_threads = 128
    total_threads = compute_threads + producer_threads

    @T.prim_func
    def gemm_tma_pipeline(
        a: T.Tensor((m, k), "bfloat16"),
        b: T.Tensor((k, n), "bfloat16"),
        c: T.Tensor((m, n), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(n, bn), T.ceildiv(m, bm), threads=total_threads) as (bx, by):
            # 显式多版本 shared tile：stage 是最高维。
            a_shared = T.alloc_shared((stages, bm, bk), "bfloat16")
            b_shared = T.alloc_shared((stages, bk, bn), "bfloat16")
            c_local = T.alloc_fragment((bm, bn), "float32")
            if shared_epilogue:
                c_shared = T.alloc_shared((bm, bn), "bfloat16")

            # data_ready 的 arrive 来自 128 个生产线程；compute_done 来自 256 个计算线程。
            data_ready = T.alloc_barrier([producer_threads] * stages)
            compute_done = T.alloc_barrier([compute_threads] * stages)
            T.use_swizzle(panel_size=8, enable=True)

            with T.ws(0, 1):
                T.clear(c_local)

            # 这是设备端串行 K 循环；流水重叠由两侧 mbarrier 和异步 TMA 表达。
            for ko in range(T.ceildiv(k, bk)):
                stage = ko % stages
                phase = (ko // stages) & 1

                with T.ws(2):
                    # 首轮的 parity=1 会立即通过；此后等待消费者释放该 stage。
                    T.mbarrier_wait_parity(compute_done[stage], phase ^ 1)
                    T.tma_copy(
                        a[by * bm : (by + 1) * bm, ko * bk : (ko + 1) * bk],
                        a_shared[stage, :, :],
                        barrier=data_ready[stage],
                    )
                    T.tma_copy(
                        b[ko * bk : (ko + 1) * bk, bx * bn : (bx + 1) * bn],
                        b_shared[stage, :, :],
                        barrier=data_ready[stage],
                    )
                    T.mbarrier_arrive(data_ready[stage])

                with T.ws(0, 1):
                    T.mbarrier_wait_parity(data_ready[stage], phase)
                    T.gemm(a_shared[stage, :, :], b_shared[stage, :, :], c_local)
                    T.mbarrier_arrive(compute_done[stage])

            with T.ws(0, 1):
                if shared_epilogue:
                    T.copy(c_local, c_shared)
                    T.copy(c_shared, c[by * bm, bx * bn])
                else:
                    T.copy(c_local, c[by * bm, bx * bn])

    return tilelang.compile(
        gemm_tma_pipeline,
        out_idx=None,
        target={"kind": "cuda", "arch": "sm_121"},
        # 显式 T.ws 会让自动 ProducerConsumerWS 跳过；保留 WS 相关 pipeline 支持。
        # 本机实测 True/False 都保留每轮 CTA 级 __syncthreads，本文件作为负面对照。
        pass_configs={"tl.disable_warp_specialized": False},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--direct", action="store_true", help="Use direct fragment->global epilogue")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--graph-nodes", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.m, args.n, args.k, args.rounds, args.graph_nodes) <= 0:
        raise ValueError("shape, rounds and graph-nodes must be positive")
    if args.m % 8 or args.n % 8 or args.k % 8:
        raise ValueError("M/N/K must be multiples of 8")

    m, n, k = args.m, args.n, args.k
    shared_epilogue = not args.direct
    kernel = build_kernel(m, n, k, shared_epilogue=shared_epilogue)

    output_dir = Path(__file__).resolve().parent / "generated"
    output_dir.mkdir(exist_ok=True)
    suffix = "shared" if shared_epilogue else "direct"
    source_path = output_dir / f"lesson03_tma_{m}x{n}x{k}_{suffix}.cu"
    source_path.write_text(kernel.get_kernel_source(), encoding="utf-8")

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    reference = torch.empty_like(c)
    torch.mm(a, b, out=reference)
    torch.cuda.synchronize()
    expected = reference.clone()

    c.zero_()
    kernel(a, b, c)
    torch.cuda.synchronize()
    direct_errors = error_metrics(c, expected)
    print("DIRECT_CORRECTNESS", json.dumps(direct_errors, sort_keys=True), flush=True)
    if not direct_errors["pass"]:
        raise RuntimeError("Direct correctness failed; skip benchmarking")

    cublas_graph = capture_graph(lambda: torch.mm(a, b, out=reference), args.graph_nodes)
    validate_graph(cublas_graph, reference, expected, "CUBLAS")
    tile_graph = capture_graph(lambda: kernel(a, b, c), args.graph_nodes)
    graph_errors = validate_graph(tile_graph, c, expected, "TILELANG_LESSON03")

    flops = 2.0 * m * n * k
    tile_samples = []
    cublas_samples = []
    tile_measurements = []
    cublas_measurements = []
    for round_index in range(args.rounds):
        if round_index % 2 == 0:
            tile = measure_graph(tile_graph, args.graph_nodes)
            cublas = measure_graph(cublas_graph, args.graph_nodes)
        else:
            cublas = measure_graph(cublas_graph, args.graph_nodes)
            tile = measure_graph(tile_graph, args.graph_nodes)
        tile_samples.append(tile.latency_ms)
        cublas_samples.append(cublas.latency_ms)
        tile_measurements.append(tile)
        cublas_measurements.append(cublas)
        print(
            f"ROUND {round_index + 1}: lesson03={tile.latency_ms:.6f} ms "
            f"({flops / tile.latency_ms * 1e-9:.4f} TFLOPS), "
            f"cuBLAS={cublas.latency_ms:.6f} ms "
            f"({flops / cublas.latency_ms * 1e-9:.4f} TFLOPS), "
            f"windows={tile.window_device_ms:.3f}/{cublas.window_device_ms:.3f} ms",
            flush=True,
        )

    tile_ms = statistics.median(tile_samples)
    cublas_ms = statistics.median(cublas_samples)
    result = {
        "lesson": "lesson03_manual_tma_pipeline",
        "shape": [m, n, k],
        "bm": 128,
        "bn": 256,
        "bk": 64,
        "stages": 2,
        "compute_threads": 256,
        "producer_threads": 128,
        "epilogue": suffix,
        "tilelang_ms": tile_ms,
        "tilelang_tflops": flops / tile_ms * 1e-9,
        "cublas_ms": cublas_ms,
        "cublas_tflops": flops / cublas_ms * 1e-9,
        "tilelang_over_cublas": cublas_ms / tile_ms,
        "tilelang_samples_ms": tile_samples,
        "cublas_samples_ms": cublas_samples,
        "tilelang_ms_range": [min(tile_samples), max(tile_samples)],
        "cublas_ms_range": [min(cublas_samples), max(cublas_samples)],
        "measurements": {
            "tilelang": [asdict(item) for item in tile_measurements],
            "cublas": [asdict(item) for item in cublas_measurements],
        },
        "correctness": direct_errors,
        "graph_correctness": graph_errors,
        "generated_cuda": str(source_path),
    }
    print("RESULT " + json.dumps(result, sort_keys=True), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
