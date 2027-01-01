#!/usr/bin/env python3
"""Persistent + 自动 WS 的 BF16 GEMM 探针（GB10/SM121A）。

用于验证 tile 间调度是否能隐藏写回；不是默认生产路径。
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import tilelang
import tilelang.language as T
from tilelang.carver.arch import driver

from gemm_bf16 import capture_graph, error_metrics, measure_graph, validate_graph


def build_kernel(m: int, n: int, k: int, direct: bool = False):
    bm, bn, bk = 128, 256, 64
    sm_num = driver.get_num_sms()

    @T.prim_func
    def gemm(
        a: T.Tensor((m, k), "bfloat16"),
        b: T.Tensor((k, n), "bfloat16"),
        c: T.Tensor((m, n), "bfloat16"),
    ):
        with T.Kernel(sm_num, threads=256) as block_id:
            a_shared = T.alloc_shared((bm, bk), "bfloat16")
            b_shared = T.alloc_shared((bk, bn), "bfloat16")
            c_local = T.alloc_fragment((bm, bn), "float32")
            if not direct:
                c_shared = T.alloc_shared((bm, bn), "bfloat16")

            for bx, by in T.Persistent(
                [T.ceildiv(n, bn), T.ceildiv(m, bm)],
                sm_num,
                block_id,
                group_size=8,
            ):
                T.clear(c_local)
                for ko in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                    T.copy(a[by * bm, ko * bk], a_shared)
                    T.copy(b[ko * bk, bx * bn], b_shared)
                    T.gemm(a_shared, b_shared, c_local)
                if direct:
                    T.copy(c_local, c[by * bm, bx * bn])
                else:
                    T.copy(c_local, c_shared)
                    T.copy(c_shared, c[by * bm, bx * bn])

    return tilelang.compile(
        gemm,
        out_idx=None,
        target={"kind": "cuda", "arch": "sm_121a"},
        pass_configs={"tl.disable_warp_specialized": False},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=8192)
    parser.add_argument("--n", type=int, default=8192)
    parser.add_argument("--k", type=int, default=8192)
    parser.add_argument("--direct", action="store_true", help="Use direct fragment->global output")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--graph-nodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/persistent_8192.jsonl"))
    args = parser.parse_args()

    m, n, k = args.m, args.n, args.k
    kernel = build_kernel(m, n, k, direct=args.direct)
    suffix = "direct" if args.direct else "shared"
    source_path = Path(f"generated/persistent_auto_gemm_{suffix}.cu")
    source_path.parent.mkdir(exist_ok=True)
    source_path.write_text(kernel.get_kernel_source(), encoding="utf-8")

    torch.manual_seed(42)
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
    correctness = error_metrics(c, expected)
    print("DIRECT_CORRECTNESS", json.dumps(correctness, sort_keys=True), flush=True)
    if not correctness["pass"]:
        raise RuntimeError("Persistent kernel failed correctness")

    cublas_graph = capture_graph(lambda: torch.mm(a, b, out=reference), args.graph_nodes)
    validate_graph(cublas_graph, reference, expected, "CUBLAS")
    graph = capture_graph(lambda: kernel(a, b, c), args.graph_nodes)
    graph_correctness = validate_graph(graph, c, expected, "PERSISTENT")

    samples = []
    cublas_samples = []
    for round_index in range(args.rounds):
        if round_index % 2 == 0:
            measurement = measure_graph(graph, args.graph_nodes)
            cublas = measure_graph(cublas_graph, args.graph_nodes)
        else:
            cublas = measure_graph(cublas_graph, args.graph_nodes)
            measurement = measure_graph(graph, args.graph_nodes)
        samples.append(measurement.latency_ms)
        cublas_samples.append(cublas.latency_ms)
        print(
            f"ROUND {round_index + 1}: persistent={measurement.latency_ms:.6f} ms, "
            f"cuBLAS={cublas.latency_ms:.6f} ms",
            flush=True,
        )

    latency = statistics.median(samples)
    cublas_latency = statistics.median(cublas_samples)
    flops = 2.0 * m * n * k
    result = {
        "shape": [m, n, k],
        "mode": f"persistent_auto_ws_121a_{suffix}",
        "latency_ms": latency,
        "tilelang_tflops": flops / latency * 1e-9,
        "cublas_tflops": flops / cublas_latency * 1e-9,
        "samples_ms": samples,
        "cublas_samples_ms": cublas_samples,
        "correctness": correctness,
        "graph_correctness": graph_correctness,
        "source": str(source_path),
    }
    print("RESULT " + json.dumps(result, sort_keys=True), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
