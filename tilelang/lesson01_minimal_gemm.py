#!/usr/bin/env python3
"""Lesson 01：用约 30 行 TileLang 写 BF16 GEMM，并查看生成的 CUDA。"""

from pathlib import Path

import torch
import tilelang
import tilelang.language as T

# 先只改这四个调度参数，观察正确性、生成码和后续 benchmark 的变化。
M = N = K = 1024
BM, BN, BK = 128, 128, 64
THREADS = 256
STAGES = 2


@T.prim_func
def gemm(
    A: T.Tensor((M, K), "bfloat16"),
    B: T.Tensor((K, N), "bfloat16"),
    C: T.Tensor((M, N), "bfloat16"),
):
    # 对应 CUDA 的 grid/blockIdx：bx 负责 N 维 tile，by 负责 M 维 tile。
    with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
        # 对应 shared A/B tile；这里先写逻辑形状，物理 swizzle 布局由编译器推导。
        A_shared = T.alloc_shared((BM, BK), "bfloat16")
        B_shared = T.alloc_shared((BK, BN), "bfloat16")

        # 看起来像 BM×BN 数组，实际是按 MMA fragment 分布到各线程寄存器。
        C_local = T.alloc_fragment((BM, BN), "float32")

        # 对应 CUDA 的 block swizzle，用来改善 L2 中 A/B tile 的复用距离。
        T.use_swizzle(panel_size=8, enable=True)
        T.clear(C_local)

        # 对应手写的 K 循环 + TMA/mbarrier 多阶段流水。
        for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=STAGES):
            # 这是 tile copy，不是每个 Python 线程各做一次拷贝。
            T.copy(A[by * BM, ko * BK], A_shared)
            T.copy(B[ko * BK, bx * BN], B_shared)

            # 在 SM121 上 lowering 为 ldmatrix + mma.sync，不调用 cuBLAS。
            # FP32 累加发生在 C_local；K 循环结束时 C_local 才转为 BF16 输出。
            T.gemm(A_shared, B_shared, C_local)

        # 最简单的直接写回。后续课程再比较 shared-memory epilogue。
        T.copy(C_local, C[by * BM, bx * BN])


def main():
    # 显式指定 GB10 的架构，避免自动检测或默认架构造成误编译。
    kernel = tilelang.compile(
        gemm,
        out_idx=[2],  # C 是输出：调用 kernel(A, B) 时由 TileLang 分配并返回。
        target={"kind": "cuda", "arch": "sm_121"},
        # 普通 sm_121 目标没有启用这里的 warpgroup register reconfiguration 宏。
        # 本课先关闭自动 WS；后续实验证明 sm_121a 目标可在 GB10 上使用自动 WS。
        pass_configs={"tl.disable_warp_specialized": True},
    )

    # 保存生成码是学习的关键步骤，不要只把 TileLang 当成黑盒。
    output_dir = Path(__file__).resolve().parent / "generated"
    output_dir.mkdir(exist_ok=True)
    source_path = output_dir / "lesson01_gemm.cu"
    source_path.write_text(kernel.get_kernel_source(), encoding="utf-8")

    torch.manual_seed(42)
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((K, N), device="cuda", dtype=torch.bfloat16)
    C = kernel(A, B)
    reference = A @ B  # PyTorch 在这里调用 cuBLAS，只作为正确性参照。
    torch.cuda.synchronize()

    difference = C.float() - reference.float()
    max_abs = difference.abs().max().item()
    max_rel = (difference.abs() / reference.float().abs().clamp_min(1.0)).max().item()
    print(f"TileLang={tilelang.__version__}, PyTorch={torch.__version__}")
    print(f"shape={M}x{N}x{K}, BM/BN/BK={BM}/{BN}/{BK}, stages={STAGES}")
    print(f"max_abs_err={max_abs:.3e}, max_rel_err={max_rel:.3e}")
    print(f"bit_exact_vs_cublas={torch.equal(C, reference)}")
    print(f"generated CUDA: {source_path}")
    if max_rel >= 8e-3:
        raise RuntimeError("正确性检查失败：请先检查 kernel，不要比较性能")


if __name__ == "__main__":
    main()
