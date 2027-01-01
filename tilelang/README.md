# GB10 上的 TileLang BF16 GEMM

**建议先读 [TUTORIAL.md](TUTORIAL.md)，从最小示例开始学习；性能汇总见 [RESULTS.md](RESULTS.md)；90% 峰值攻关见 [OPTIMIZATION_90.md](OPTIMIZATION_90.md)。**

本目录用 TileLang 0.1.16 实现与 `bf16/gemm_v14.cu` 相同语义的 GEMM：

- `A[M,K]`、`B[K,N]`、`C[M,N]` 均为行主序；
- A/B/C 使用 BF16，累加器使用 FP32；
- 普通路径使用 `sm_121`，自动 WS 路径使用 `sm_121a`；
- 基准使用预分配输出、CUDA Graph、至少 30 ms 热身及至少 20 ms 计时窗；
- 每轮测量 TileLang 和同一进程内的 cuBLAS（经 PyTorch `torch.mm` 调用），轮流交换 A/B 测量顺序；
- 直接调用和 CUDA Graph 重放都会清空输出并重新对拍，避免把未捕获内核造成的旧结果误认为高性能；
- JSON 保存每轮原始样本、极差和实际设备计时窗，默认 5 轮。

## 文件

- `TUTORIAL.md`：从 CUDA v14 到 TileLang 的逐步教程和练习。
- `lesson01_minimal_gemm.py`：几十行的最小 GEMM，验证精度并导出 CUDA。
- `lesson02_tma_gemm.py`：显式 TMA、mbarrier 和生产者/消费者线程组。
- `lesson03_tma_pipeline.py`：手工 stage/parity 与 256+128 线程角色，作为自动 WS 的对照。
- `gemm_bf16.py`：配置族、`sm_121/sm_121a`、Graph 校验和严格基准脚本。
- `RESULTS.md`：实测结果、结论和限制。
- `OPTIMIZATION_90.md`：90% 峰值利用率攻关、消融证据及尚未达标的结论。
- `ablate_tilelang.py`：生成码级装载/HMMA/LDSM/epilogue 消融（非生产正确性）。
- `persistent_auto_gemm.py`：persistent + 自动 WS 的直接/shared 写回探针。
- `generated/`：生成的 CUDA 源码。
- `results/`：JSON Lines 原始样本及后台任务日志。

## 环境

```bash
cd /home/shanhaizhibian/yw/gemm/tilelang
python3 -m venv .venv

# 本机 Clash 已监听 7897；SSH 非交互 shell 需要显式设置。
# 如果不需要代理，可省略下面四行。
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export HTTP_PROXY="$http_proxy"
export HTTPS_PROXY="$https_proxy"

.venv/bin/python -m pip install --timeout 120 --retries 10 \
  'torch==2.11.0+cu130' --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install --timeout 120 --retries 10 'tilelang==0.1.16'
```

也可以使用已保存的 `requirements.txt`：

```bash
.venv/bin/python -m pip install -r requirements.txt
```

运行时确保 TileLang 能找到系统 CUDA 编译器：

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
```

## 运行

先运行教学示例，确认编译、精度并生成 CUDA：

```bash
.venv/bin/python lesson01_minimal_gemm.py
.venv/bin/python lesson02_tma_gemm.py
.venv/bin/python lesson03_tma_pipeline.py --m 1024 --n 1024 --k 1024
```

再跑一个基准配置：

```bash
.venv/bin/python gemm_bf16.py \
  --m 1024 --n 1024 --k 1024 \
  --configs big_shared --rounds 1 --source-dir generated
```

扫描首组配置并保存结果：

```bash
.venv/bin/python gemm_bf16.py \
  --m 1024 --n 1024 --k 1024 \
  --configs big,mid,mid_shared,small,small_shared3,tile64,tile64_shared,tile64_row \
  --rounds 3 --source-dir generated --output results/1024.jsonl
```

其他形状只需替换 `--m/--n/--k`。`--configs` 可单独选择任意配置。

## 核心 TileLang 代码

```python
with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
    A_shared = T.alloc_shared((BM, BK), "bfloat16")
    B_shared = T.alloc_shared((BK, BN), "bfloat16")
    C_local = T.alloc_fragment((BM, BN), "float32")
    T.use_swizzle(panel_size=8, enable=True)
    T.clear(C_local)

    for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
        T.copy(A[by * BM, ko * BK], A_shared)
        T.copy(B[ko * BK, bx * BN], B_shared)
        T.gemm(A_shared, B_shared, C_local)

    T.copy(C_local, C[by * BM, bx * BN])
```

这里：

- `T.copy` 表达全局内存与共享内存之间的 tile 搬运；编译器在合适时生成 TMA/cp.async；
- `T.Pipelined` 控制 K 维软件流水；
- `T.gemm` 在 SM121 上走低级 `ldmatrix + mma.sync` 路径，不依赖 GB10 不具备的 TMEM/tcgen05；
- `T.use_swizzle` 改变 CTA 遍历顺序以提高 L2 复用；
- `shared_epilogue=True` 额外经过共享内存写回，用来与直接 fragment→global 写回做消融对比。

## 配置说明

| 名称 | BM×BN×BK | stages | threads | warp policy | 写回 |
|---|---:|---:|---:|---|---|
| `big` / `big_shared` | 128×256×64 | 2 | 256 | Square | 直接 / shared+TMA |
| `big_auto_ws_121a` | 128×256×64 | 2 | 256+自动生产者 | Square | SM121A 自动 WS + TMA |
| `b96n256_auto_ws_121a` | 96×256×64 | 2 | 256+自动生产者 | Square | 1024³ 的专用优化配置 |
| `b96n128_auto_ws_121a_s2/s3` | 96×128×64 | 2 / 3 | 256+自动生产者 | Square | 用于验证非 2 幂 tile |
| `small_auto_ws_121a_s2/s3` | 128×64×64 | 2 / 3 | 256+自动生产者 | FullRow | SM121A 自动 WS + TMA |
| `mid` / `mid_shared` | 128×128×64 | 2 | 256 | Square | 直接 / shared+TMA |
| `small` / `small3` | 128×64×64 | 2 / 3 | 256 | FullRow | 直接写回 |
| `small_shared2/3/4` | 128×64×64 | 2 / 3 / 4 | 256 | FullRow | shared+TMA |
| `small_bk128_shared2` | 128×64×128 | 2 | 256 | FullRow | shared+TMA |
| `tile64*` | 64×64×64 | 2 / 3 | 128 | Square/FullRow | 多种消融 |
| `rect64x128*` / `rect32x128*` | 矩形 CTA | 2 / 3 / 4 | 128 | Square | shared+TMA |

完整定义见 `gemm_bf16.py` 的 `CONFIGS`。`small` 的 FullRow 对应 v14 SmallCfg 的 8×1 warp 划分；`tile64` 在 512³ 时生成 64 个 CTA，用于验证 48 SM 的填充收益。

本次实测采用的配置：

- 512³：`small_shared3`；
- 1024³：`b96n256_auto_ws_121a`；
- 2048³、4096³、8192³、8064³：`big_auto_ws_121a`；
- 1000×992×1008、512×2048×1024：`b96n256_auto_ws_121a`。

这些是当前样本上的研究结果，不是对任意新形状的固定规则。详见 `RESULTS.md`。

## 输出判读

- `CORRECTNESS`：`max_rel_err < 8e-3` 沿用 CUDA 工程判据，同时报告是否逐位一致；
- `RESULT.tilelang_over_cublas`：大于 1 表示 TileLang 超过同会话 cuBLAS；
- 每个配置独立报告中位数，不用不同会话的数字拼接加速比；
- CUDA Graph 仅消除主机端重复启动差异，不计入编译、初始化和输入生成时间，与现有 CUDA 基准的稳态内核计时口径一致。
