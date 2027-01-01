#!/usr/bin/env python3
"""GB10 TileLang GEMM 性能消融（非生产 kernel）。

通过 CUDA postproc 在生成码上做受控删除。除 baseline 外，输出不再保证
数学正确；这些结果只用于分析时间损失，不能作为有效 GEMM TFLOPS 宣称。
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import tilelang
import tilelang.testing
from tilelang.engine.callback import register_cuda_postproc_callback

from gemm_bf16 import CONFIGS, build_kernel, capture_graph, error_metrics, measure_graph


MODES = ["baseline", "no_tma_store", "no_epilogue", "main_only", "no_loads", "no_compute", "no_ldsm"]


def transform_source(code: str, mode: str):
    original = code
    if mode == "baseline":
        return code

    if mode == "no_loads":
        # 只为前两个 K 块装载 stage 0/1，此后 barrier 以 0 transaction 完成。
        # 这样保留 WS/mbarrier 骨架，同时去掉稳态全局搬运。
        code = code.replace("expect_transaction(16384)", "expect_transaction((ko < 2) ? 16384 : 0)")
        code = code.replace("arrive_and_expect_tx(32768)", "arrive_and_expect_tx((ko < 2) ? 32768 : 0)")
        code = code.replace("tl::tma_load(", "if (ko < 2) tl::tma_load(")
    else:
        lines = []
        for line in code.splitlines():
            if mode in {"no_tma_store", "no_epilogue", "main_only"} and "tl::tma_store(" in line:
                continue
            if mode in {"no_epilogue", "main_only"} and "ptx_stmatrix" in line:
                continue
            if mode == "main_only" and "__sync_thread_partial" in line:
                continue
            if mode == "no_compute" and "tl::mma_sync" in line:
                continue
            if mode == "no_ldsm" and "ptx_ldmatrix" in line:
                continue
            lines.append(line)
        code = "\n".join(lines) + "\n"

    if code == original:
        raise RuntimeError(f"Ablation {mode} did not change generated CUDA")
    return code


def compile_with_ablation(mode: str):
    @register_cuda_postproc_callback(override=True)
    def postproc(code, target):
        return transform_source(code, mode)

    # 缓存 key 不包含我们的文本消融，因此这里必须绕过磁盘缓存。
    with tilelang.testing.without_kernel_cache():
        return build_kernel(8192, 8192, 8192, CONFIGS["big_auto_ws_121a"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--graph-nodes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/ablation_8192.jsonl"))
    args = parser.parse_args()

    torch.manual_seed(42)
    m = n = k = 8192
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
    c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    source_dir = Path("generated/ablations")
    source_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    baseline_ms = None
    for mode in args.modes.split(","):
        mode = mode.strip()
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        print(f"\n=== {mode} ===", flush=True)
        kernel = compile_with_ablation(mode)
        source_path = source_dir / f"{mode}.cu"
        source_path.write_text(kernel.get_kernel_source(), encoding="utf-8")

        correctness = None
        if mode == "baseline":
            c.zero_()
            kernel(a, b, c)
            torch.cuda.synchronize()
            reference = torch.mm(a, b)
            correctness = error_metrics(c, reference)
            print("BASELINE_CORRECTNESS", json.dumps(correctness, sort_keys=True), flush=True)
            if not correctness["pass"]:
                raise RuntimeError("Baseline correctness failed")
            del reference

        graph = capture_graph(lambda: kernel(a, b, c), args.graph_nodes)
        samples = [measure_graph(graph, args.graph_nodes).latency_ms for _ in range(args.rounds)]
        median_ms = statistics.median(samples)
        if mode == "baseline":
            baseline_ms = median_ms
        result = {
            "shape": [m, n, k],
            "mode": mode,
            "latency_ms": median_ms,
            "samples_ms": samples,
            "ms_range": [min(samples), max(samples)],
            "time_ratio_vs_baseline": median_ms / baseline_ms,
            "baseline_ms": baseline_ms,
            "mathematically_valid": mode == "baseline",
            "correctness": correctness,
            "source": str(source_path),
        }
        print(
            f"ABLATION {mode}: {median_ms:.6f} ms, "
            f"baseline_time_ratio={result['time_ratio_vs_baseline']:.4f}",
            flush=True,
        )
        print("RESULT " + json.dumps(result, sort_keys=True), flush=True)
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
