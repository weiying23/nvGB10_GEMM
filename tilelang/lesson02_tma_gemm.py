#!/usr/bin/env python3
"""Lesson 02：显式 TMA + mbarrier + 线程角色分工的 BF16 GEMM。

Lesson 01 的非 warp-specialized 路径生成 cp.async。本课使用 T.ws 和
T.tma_copy 明确表达生产者/消费者关系，并检查 SM121 上的正确性与性能。
"""

from pathlib import Path

import torch
import tilelang
import tilelang.language as T

from gemm_bf16 import capture_graph, error_metrics, measure_graph, validate_graph

M = N = K = 1024
BM, BN, BK = 128, 128, 64
THREADS = 256  # T.ws(0): 128 个计算线程；T.ws(1): 128 个生产线程。
STAGES = 2


@T.prim_func
def gemm_tma(
    A: T.Tensor((M, K), "bfloat16"),
    B: T.Tensor((K, N), "bfloat16"),
    C: T.Tensor((M, N), "bfloat16"),
):
    with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
        A_shared = T.alloc_shared((BM, BK), "bfloat16")
        B_shared = T.alloc_shared((BK, BN), "bfloat16")
        C_local = T.alloc_fragment((BM, BN), "float32")

        # full/empty 两类屏障：数据就绪和计算完成。
        data_is_ready = T.alloc_barrier(arrive_count=128)
        compute_is_done = T.alloc_barrier(arrive_count=128)
        T.use_swizzle(panel_size=8, enable=True)

        with T.ws(0):
            T.clear(C_local)

        for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=STAGES):
            # 生产者：等待对应 stage 可写，发出两条 TMA，然后标记数据就绪。
            with T.ws(1):
                T.barrier_wait(compute_is_done, (ko + 1) % 2)
                T.tma_copy(A[by * BM, ko * BK], A_shared, barrier=data_is_ready)
                T.tma_copy(B[ko * BK, bx * BN], B_shared, barrier=data_is_ready)
                T.barrier_arrive(data_is_ready)

            # 消费者：等待数据，执行 MMA，再释放该 stage 供后续装载复用。
            with T.ws(0):
                T.barrier_wait(data_is_ready, ko % 2)
                T.gemm(A_shared, B_shared, C_local)
                T.barrier_arrive(compute_is_done)

        with T.ws(0):
            T.copy(C_local, C[by * BM, bx * BN])


def main():
    kernel = tilelang.compile(
        gemm_tma,
        out_idx=None,
        target={"kind": "cuda", "arch": "sm_121"},
        # 这里已经显式使用 T.ws；关闭的是另一套自动 WS 重写，不是本课的 T.ws。
        pass_configs={"tl.disable_warp_specialized": True},
    )
    output_dir = Path(__file__).resolve().parent / "generated"
    output_dir.mkdir(exist_ok=True)
    source_path = output_dir / "lesson02_tma_gemm.cu"
    source_path.write_text(kernel.get_kernel_source(), encoding="utf-8")

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((K, N), device="cuda", dtype=torch.bfloat16)
    C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    reference = torch.empty_like(C)
    torch.mm(A, B, out=reference)
    torch.cuda.synchronize()
    expected = reference.clone()

    C.zero_()
    kernel(A, B, C)
    torch.cuda.synchronize()
    errors = error_metrics(C, expected)
    print("DIRECT_CORRECTNESS", errors, flush=True)
    if not errors["pass"]:
        raise RuntimeError("直接调用精度失败，不进行计时")

    cublas_graph = capture_graph(lambda: torch.mm(A, B, out=reference), 20)
    validate_graph(cublas_graph, reference, expected, "CUBLAS")
    tile_graph = capture_graph(lambda: kernel(A, B, C), 20)
    validate_graph(tile_graph, C, expected, "TILELANG_TMA")

    flops = 2.0 * M * N * K
    for round_index in range(5):
        if round_index % 2 == 0:
            tile = measure_graph(tile_graph, 20)
            cublas = measure_graph(cublas_graph, 20)
        else:
            cublas = measure_graph(cublas_graph, 20)
            tile = measure_graph(tile_graph, 20)
        print(
            f"ROUND {round_index + 1}: tilelang_tma={tile.latency_ms:.6f} ms "
            f"({flops / tile.latency_ms * 1e-9:.4f} TFLOPS), "
            f"cublas={cublas.latency_ms:.6f} ms "
            f"({flops / cublas.latency_ms * 1e-9:.4f} TFLOPS)",
            flush=True,
        )
    print(f"generated CUDA: {source_path}")


if __name__ == "__main__":
    main()
