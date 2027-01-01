# 从手写 CUDA GEMM 到 TileLang：GB10 实践教程

## 1. 学习目标

这份教程不以“调用一个现成 GEMM 库”为目标，而是让你能够：

1. 独立写出一个 BF16 GEMM TileLang kernel；
2. 说清楚每个 `T.*` 操作对应 CUDA 的什么结构；
3. 阅读 TileLang 生成的 CUDA，判断它有没有生成预期的 TMA、ldmatrix、MMA 和流水；
4. 用单变量实验理解 tile、pipeline、warp policy 和 epilogue；
5. 在正确性和计时口径一致时，再与 v14、cuBLAS 比较性能。

你已经掌握 CUDA，所以这里不重复 GPU 基础，重点是 **TileLang 如何表达你已经知道的优化**。

---

## 2. 先建立正确的心智模型

TileLang 不是 cuBLAS 的 Python 封装。其简化流程是：

```text
Python 中的 TileLang 程序
        ↓ 构建 TIR（中间表示）
布局推导、copy lowering、pipeline、线程映射等编译 passes
        ↓
生成的 CUDA C++ / PTX
        ↓ nvcc / ptxas
GB10 上执行的 kernel
```

Python 中的普通参数和 `if` 多数发生在**编译期**；`T.*` 用来描述设备端计算。`T.gemm` 是 tile 级运算描述，在 SM121 上会 lowering 为 `ldmatrix + mma.sync`，不是调用 cuBLAS。

TileLang 帮你处理的是“实现的机械细节”，并不会自动替你做所有性能决策。BM/BN/BK、stage 数、warp 排布、CTA 遍历和写回结构仍然会影响性能。

---

## 3. Lesson 01：最小可运行 GEMM

文件：`lesson01_minimal_gemm.py`

运行：

```bash
cd /home/shanhaizhibian/yw/gemm/tilelang
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
.venv/bin/python lesson01_minimal_gemm.py
```

它会：

1. 编译一个 1024³、BF16 输入/输出、FP32 累加的 GEMM；
2. 与 PyTorch/cuBLAS 对拍；
3. 把生成码保存到 `generated/lesson01_gemm.cu`。

### 3.1 函数签名：定义全局张量

```python
@T.prim_func
def gemm(
    A: T.Tensor((M, K), "bfloat16"),
    B: T.Tensor((K, N), "bfloat16"),
    C: T.Tensor((M, N), "bfloat16"),
):
```

这对应 CUDA kernel 的指针参数，但额外携带逻辑形状和数据类型。这里采用与 v14 相同的 NN、行主序语义：`C = A @ B`。

### 3.2 `T.Kernel`：定义 grid 和 CTA

```python
with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
```

- `bx` 对应 N 维 tile 编号；
- `by` 对应 M 维 tile 编号；
- `threads=THREADS` 是每个 CTA 的线程数；
- 当前 CTA 计算 `C[by*BM : (by+1)*BM, bx*BN : (bx+1)*BN]`。

对应 v14 中根据 `blockIdx.x` 求 `m_block_idx/n_block_idx` 的部分。先不要把 `T.Kernel` 理解成 Python 多线程；它描述的是 GPU kernel 启动结构。

### 3.3 `T.alloc_shared`：逻辑 shared tile

```python
A_shared = T.alloc_shared((BM, BK), "bfloat16")
B_shared = T.alloc_shared((BK, BN), "bfloat16")
```

它对应 v14 的 shared A/B stage 缓冲区，但有一个重要区别：你首先描述的是**逻辑形状**，不需要立刻手写 XOR 地址。`T.gemm` 的布局推导会为 shared tile 选择适合 LDSM 的物理布局，后续可以通过 layout annotation 干预。

### 3.4 `T.alloc_fragment`：分布到线程的寄存器累加器

```python
C_local = T.alloc_fragment((BM, BN), "float32")
```

这不表示每个线程都分配完整的 BM×BN 数组。编译器把 fragment 分布到 warp/线程，每个线程只持有自己的累加元素。

可以用下面的估算建立直觉：

```text
每线程 FP32 累加器数量 ≈ BM × BN / THREADS
```

例如 v14 BigCfg 的 128×256、256 线程约为 128 个 FP32 累加器/线程。这正对应你 CUDA 版本的大 warp tile、高 ILP、高寄存器占用路线。

### 3.5 `T.copy`：tile 搬运，而不是一个标量赋值

```python
T.copy(A[by * BM, ko * BK], A_shared)
T.copy(B[ko * BK, bx * BN], B_shared)
```

第一个参数给出全局源 tile 的起点，第二个参数给出目标 shared tile。编译器根据目标架构、布局和 pipeline 决定生成普通向量拷贝、`cp.async` 或 TMA。

因此，`T.copy` 不是简单地替你少写一行索引；它是后续 copy lowering 的输入。

### 3.6 `T.Pipelined`：表达 K 维软件流水

```python
for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=STAGES):
    ...
```

对应 v14 的 K 循环、stage 轮换、预取和 full/empty 同步。TileLang 尝试自动构造 prologue、主循环和流水同步。

需要实测确认生成码，而不能看到 `T.Pipelined` 就假定它一定生成了与 v14 相同的 TMA + mbarrier 协议。

### 3.7 `T.gemm`：tile 级 MMA 描述

```python
T.gemm(A_shared, B_shared, C_local)
```

它描述：

```text
C_local += A_shared × B_shared
```

在 GB10/SM121 上，目标是复用 `mma.sync` 张量核路径。它不会在 GB10 上凭空提供 tcgen05/TMEM；硬件上限仍然相同。

### 3.8 最后一次 `T.copy`：epilogue

```python
T.copy(C_local, C[by * BM, bx * BN])
```

这里同时完成 FP32 fragment 到 BF16 输出的转换与全局写回。直接写回是最简单版本，不代表最优。v14 已证明写回在 GB10 上非常重要，后续课程会单独比较 shared-memory epilogue。

---

## 4. 必须做：阅读生成 CUDA

打开 `generated/lesson01_gemm.cu`，重点查找：

```bash
grep -nE 'cp.async|mbarrier|ldmatrix|mma.sync|__syncthreads|__launch_bounds__' \
  generated/lesson01_gemm.cu
```

逐项回答：

1. 实际线程数、grid 和 shared memory 是否符合预期？
2. A/B copy 生成了 TMA、`cp.async`，还是普通 load/store？
3. 是否出现 `ldmatrix` 和 BF16 `mma.sync`？
4. K 循环展开了多少？stage 数是多少？
5. 同步使用 `__syncthreads` 还是 mbarrier？
6. C 写回是标量、向量、stmatrix，还是 TMA store？

**这一步比先跑 autotune 更重要。** 如果生成码没有走预期路径，应先理解 lowering，再讨论性能。

### SM121 实测踩坑：自动 warp specialization

本机首次编译时，TileLang 自动把 256 个计算线程扩展成 384 线程，并生成 `warpgroup_reg_alloc/dealloc`。CUDA 报错：

```text
tl::warpgroup_reg_alloc requires a target with CTA register reconfiguration
```

普通 `sm_121` 目标下，TileLang 模板没有启用 CTA register reconfiguration 宏，因此教学版先设置：

```python
pass_configs={"tl.disable_warp_specialized": True}
```

但后续实验修正了“GB10 硬件不支持”的过早推断：改用 **`sm_121a`** 后，自动 WS 能编译、运行且结果逐位一致：

```python
target={"kind": "cuda", "arch": "sm_121a"}
pass_configs={"tl.disable_warp_specialized": False}
```

这条路径生成 384 线程、TMA load/store、mbarrier 和 `setmaxnreg`，K 循环中没有每轮 CTA 级 `__syncthreads()`。1024³ 初步实测达到约 64.9 TFLOPS。这个案例说明：需要区分“某个 target 的编译宏没有打开”与“硬件能力不存在”，最终必须由编译和实测裁决。

### Lesson 02：显式 TMA 和生产者/消费者

文件：`lesson02_tma_gemm.py`。Lesson 01 在关闭自动 WS 后生成 `cp.async`；Lesson 02 改用显式原语：

```python
data_is_ready = T.alloc_barrier(arrive_count=128)
compute_is_done = T.alloc_barrier(arrive_count=128)

for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
    with T.ws(1):  # 生产者线程组
        T.barrier_wait(compute_is_done, (ko + 1) % 2)
        T.tma_copy(A[by * BM, ko * BK], A_shared, barrier=data_is_ready)
        T.tma_copy(B[ko * BK, bx * BN], B_shared, barrier=data_is_ready)
        T.barrier_arrive(data_is_ready)

    with T.ws(0):  # 消费者线程组
        T.barrier_wait(data_is_ready, ko % 2)
        T.gemm(A_shared, B_shared, C_local)
        T.barrier_arrive(compute_is_done)
```

这里的数据流是：

```text
生产者等待 stage 为空 → TMA 装载 → full/data_is_ready
消费者等待 stage 为满 → LDSM/MMA → empty/compute_is_done → 生产者复用
```

`T.ws(0)` 和 `T.ws(1)` 各代表一个 128 线程的 thread group。它不是 CUDA Stream；两个角色仍在同一个 kernel/CTA 内。`barrier_wait` 的 parity 用来区分同一个 mbarrier 的连续相位，对应你手写 CUDA 中的 phase 翻转。

代码同时保留 `tl.disable_warp_specialized=True`：它关闭的是自动 ProducerConsumerWS 重写，不会删除你显式写出的 `T.ws`。运行后仍需检查生成码并做正确性验证。

本机实测中，这个显式 TMA 版本在 1024³ 约为 43 TFLOPS，低于更简单的 shared/TMA-store 配置。原因需要结合线程资源、warp 划分和 epilogue 分析；不要把 TMA 本身当成性能保证。

### Lesson 03：手工 stage 不是自动优化的替代品

文件：`lesson03_tma_pipeline.py`。它显式分配 `A_shared[stage]`、`B_shared[stage]`，使用 `ko // stages` 计算 parity，并用 `T.ws(0, 1)` 表示 256 个计算线程、`T.ws(2)` 表示 128 个生产线程。

这个版本虽然写得更接近手写 CUDA，但生成码仍在每轮包含 CTA 级 `__syncthreads()`，1024³ 只有约 43.5 TFLOPS。相反，`sm_121a` 的自动 ProducerConsumerWS 能消除这些每轮全局同步。因此本机的推荐学习顺序是：

1. 先用 Level 2 的 `T.copy + T.Pipelined + T.gemm`；
2. 在 GB10 上尝试 `sm_121a + 自动 WS` 并检查生成码；
3. 只有当自动结果不满足要求时，再深入显式 mbarrier/T.ws 或 Level 3。

手工控制更多并不天然等于性能更高；编译器是否理解整套同步协议同样重要。

---

## 5. 与 v14 的代码对照

| v14 手写结构 | TileLang 抽象 | 你仍然需要关注的问题 |
|---|---|---|
| block swizzle / `GROUP_M` | `T.use_swizzle` | 实际遍历顺序和 L2 复用是否一致 |
| 动态 shared stage 数组 | `T.alloc_shared` | 总 shared 用量和物理布局 |
| `float c[...]` 累加器 | `T.alloc_fragment` | 每线程寄存器数、ILP、warp 划分 |
| TMA + full/empty mbarrier | `T.copy` + `T.Pipelined` | 是否真正异步、流水是否隐藏装载延迟 |
| 手写 `ldmatrix` | 由 `T.gemm` lowering | bank conflict、fragment 布局 |
| 手写 `mma.sync` | 由 `T.gemm` lowering | 指令形状、累加顺序、寄存器调度 |
| smem 暂存 + TMA store | shared epilogue 或直接 `T.copy` | 写回是否串行暴露、是否增加同步 |

核心认识：**TileLang 改变的是表达方式，不改变 roofline、寄存器预算、shared memory 容量和张量核上限。**

---

## 6. 按顺序做这些实验

### 实验 1：只验证最小版本

- 保持 BM=128、BN=128、BK=64、STAGES=2；
- 确认正确性通过；
- 保存生成码；
- 记录是否逐位一致，但不要求所有 TileLang 版本都必须逐位一致。

问题：为什么 `C_local` 用 FP32，而最终 C 用 BF16？

### 实验 2：只改变 stage 数

保持其他参数不变，依次尝试 STAGES=1、2、3。

先计算每级输入 shared tile：

```text
(BM×BK + BK×BN) × 2 bytes
```

128×128×64 时，每级为 32 KiB；理想化估算 1/2/3 级分别为 32/64/96 KiB。实际还可能有 barrier、对齐和额外缓冲，以生成码和编译结果为准。

观察：stage 增加是否一定提速？shared memory、occupancy 和装载延迟之间有什么关系？

### 实验 3：只改变 BM/BN，观察 CTA 填充

| 配置 | 512³ 的 CTA 数 | 1024³ 的 CTA 数 |
|---|---:|---:|
| 128×256 | 8 | 32 |
| 128×128 | 16 | 64 |
| 128×64 | 32 | 128 |
| 64×64 | 64 | 256 |

GB10 有 48 个 SM。CTA 少于 48 时可能有 SM 没有工作，但更大的 warp tile 又能增加 ILP。因此不能只凭 CTA 数预测性能；1024³ 的 v14 就是很好的反例。

自动 WS 后的进一步实测给出了更完整的例子：96×256 在 1024³ 产生 44 个 CTA，达到约 79.8 TFLOPS，明显超过 128×256；但它在 2048³/4096³ 又输给 128×256。说明填充收益只有在特定边界带内占主导，最终仍需要按形状分派。

### 实验 4：只改变 warp policy

`Square` 与 `FullRow` 会改变 warp 在 BM/BN 维度的划分。重点观察：

- 每个 warp 的 M/N tile；
- 累加器数量；
- 寄存器占用；
- `ldmatrix` 和 MMA 的发射顺序。

这一步直接连接到你 v7 报告中的“低 occupancy 换高 ILP”。

### 实验 5：只改变 epilogue

比较直接 `C_local→global` 与 `C_local→C_shared→global`。逻辑上新增 C_shared 不等于物理上一定额外占用同样大小的 shared memory：如果输入 tile 与 C_shared 的生命周期不重叠，TileLang 的 shared-memory 规划器可以复用同一块 arena。

本机 `small_shared3` 的生成码已经证实：`c_shared` 与 `a_shared` 都从 `buf_dyn_shmem + 0` 开始，并最终生成 `tl::tma_store`。这与 v14 手工复用 A/B stage 空间的意图一致，但同步和复用正确性由编译器分析完成，仍应检查生成码和做边界形状对拍。

因此，shared 用量先按“新增分配”做保守估算，再以编译器实际规划为准；不要仅凭估算排除 `big_shared` 等候选。

### 实验 6：最后再做性能扫描

使用 `gemm_bf16.py`，一次只改一个结构变量：

```bash
.venv/bin/python gemm_bf16.py \
  --m 1024 --n 1024 --k 1024 \
  --configs mid,mid_shared --rounds 5 \
  --source-dir generated --output results/experiment.jsonl
```

不要把“编译时间”算入稳态 GEMM 性能，但要把编译时间单独记录下来，因为 JIT 使用场景也关心它。

---

## 7. 正确性与性能纪律

1. 参照必须是同为 BF16 输入、FP32 累加、BF16 输出的 cuBLAS 路径；
2. 正确性不通过时，不报告性能；
3. CUDA Graph 捕获后必须清空输出、重放并再次对拍，排除 stale output；
4. 普通形状至少 3 轮，正式采纳和 4096³/8192³ 关键点使用 5 轮；
5. 保存原始样本、极差和实际计时窗，不只保留一个漂亮数字；
6. 相同会话交替比较，避免把时钟和 2 的幂形状病理波动当成优化收益。

本次 v14 复测的 3 轮中位数如下，作为后续实验锚点：

| 形状 | CUDA v14 TFLOPS | cuBLAS TFLOPS | v14/cuBLAS |
|---|---:|---:|---:|
| 512³ | 29.01 | 38.05 | 76.2% |
| 1024³ | 60.54 | 65.33 | 92.7% |
| 2048³ | 87.78 | 93.13 | 94.3% |
| 4096³ | 95.12 | 87.73 | 108.4% |
| 8192³ | 99.54 | 97.88 | 101.7% |

实测结果和逐配置分析见 [RESULTS.md](RESULTS.md)。在没有原始样本和正确性证据时，不应把“可能”写成“已经超过”。

---

## 8. 学完 Level 2 后再进入 Level 3

当你能读懂生成码并解释配置变化后，再学习：

- 显式 layout annotation；
- 更细的 pipeline 顺序控制；
- warp specialization；
- 线程级 primitive 和 inline PTX；
- 将 v14 中仍然有效的手写优化逐步移植到 TileLang。

这样 TileLang 才是一个你可以掌控的 kernel 编写工具，而不是一个偶尔跑出高分的黑盒。

---

## 9. 进阶：定位峰值之外的损失

当你已经能跑出较高 TFLOPS 后，下一步不是继续盲目扫参数，而是问：“剩余时间究竟花在什么地方？”

本机以 118.37 TFLOPS 为固定峰值，90% 对应 106.53 TFLOPS。当前内核虽然已接近这一目标，但消融显示主要剩余损失来自 epilogue 转换/STSM/同步，其次才是装载和 LDSM；高负载时钟下降也有贡献。

复现实验：

```bash
.venv/bin/python ablate_tilelang.py \
  --modes baseline,no_tma_store,no_epilogue,no_loads,no_ldsm \
  --rounds 5 --graph-nodes 5 --output results/my_ablation.jsonl
```

注意：`baseline` 之外的消融输出不再保证数学正确，不能作为有效 GEMM 成绩。它们只回答“删除某个组件后，时间如何变化”。

persistent 的直接写回探针可这样运行：

```bash
.venv/bin/python persistent_auto_gemm.py --direct --rounds 5 --graph-nodes 5
```

完整的资源报告、SASS 指令统计、正负候选和未达标结论见 [OPTIMIZATION_90.md](OPTIMIZATION_90.md)。
