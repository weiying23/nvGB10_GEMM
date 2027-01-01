# GB10 TileLang：90% 峰值利用率攻关与剩余损失分析

## 1. 目标与判定

- 固定分母：GB10 实测 BF16 `mma.sync` 峰值 **118.37 TFLOPS**；
- 90% 目标：**106.53 TFLOPS**；
- 不通过修改峰值、减少计算量或排除写回来伪装达标；
- 只有直接调用和 CUDA Graph 重放都与 cuBLAS 对拍通过，才接受正式性能结果。

近期同一 `big_auto_ws_121a` 代码在不同会话约为 **104–105 TFLOPS（约 88%）**，8192³ 距离目标只剩约 1–3 TFLOPS，但不同会话的波动不能被当作优化收益。

---

## 2. 当前内核的资源与指令结构

8192³ 自动 WS 生成码经 `nvcc -Xptxas=-v` 和 `cuobjdump` 检查：

| 项目 | 实测 |
|---|---|
| 总线程数 | 384（256 计算线程 + 生产者组） |
| 寄存器 | 168 registers/thread（编译器报告） |
| spill stores/loads | **0 / 0** |
| local memory | **0** |
| 主循环 HMMA | 128 条静态 SASS 指令/循环体 |
| 主循环 LDSM | 32 条静态 SASS 指令/循环体 |
| TMA store | 4 条 |
| 每轮 CTA 级 BAR.SYNC | **没有**；BAR.SYNC 主要在初始化/epilogue |
| WS | 使用 `USETMAXREG`、TMA 和 mbarrier |

因此，剩余损失不是由明显的寄存器 spill 或每轮 CTA 全局同步造成的。

---

## 3. 8192³ 消融：剩余时间在哪里

使用 `ablate_tilelang.py` 的 CUDA postproc 对生成码做受控删除。除 `baseline` 外，其余模式都不再保证数学正确，**只用于分析时间，不能作为有效 GEMM 成绩**。

| 模式 | 删除内容 | 时间 | 相对 baseline 的时间变化 |
|---|---|---:|---:|
| baseline | 无 | 10.511 ms | — |
| `no_tma_store` | 只删除最终 TMA store | 10.371 ms | **-1.34%** |
| `no_epilogue` | 删除 STSM、转换和 TMA store | 8.320 ms | **-20.84%** |
| `main_only` | 进一步删除 epilogue 的 partial sync | 8.277 ms | **-21.26%** |
| `no_loads` | 前两块之后不再装载，保留 barrier 协议 | 9.855 ms | **-6.24%** |
| `no_compute` | 删除 HMMA，保留装载、LDSM 和写回 | 9.214 ms | **-12.34%** |
| `no_ldsm` | 删除 LDSM，保留其余结构 | 10.043 ms | **-4.55%** |

这些变化**不能相加**，因为删除一个组件会改变其他组件的调度、寄存器分配和功耗状态。

### 直接结论

1. 最大的单项结构损失来自 **epilogue 的转换、STSM 和同步**，不是最终 DRAM 写入本身；
2. 只删除 TMA store 仅减少约 1.3% 时间，说明主要问题在输出重排和准备，而不只是写带宽；
3. 装载路径仍有约 6% 的边际影响；
4. LDSM 仍有约 4.5% 的边际影响；
5. 删除 HMMA 后仍保留约 88% 的耗时，说明很多非张量核工作没有被完全隐藏。

### 时钟与功耗

`nvidia-smi` 采样中，完整高负载版本曾运行在约 **2262 MHz**，主循环消融阶段恢复到约 **2405 MHz**。因此功耗/时钟参与了损失，但无法解释全部 epilogue 开销，也不能通过换用更高频率下的峰值来改变本报告的固定分母。

---

## 4. 已测试的优化候选

每个候选都保持与原始 `big_auto_ws_121a` 相同主体，只改一个变量。下列比较使用各自文件中的同会话 baseline，避免跨会话误判。

| 候选 | 结果 | 同轮 baseline | 结论 |
|---|---:|---:|---|
| 主循环 `unroll 2` | 103.32 | 105.15 | 负收益 |
| `panel_size=4` | 94.87 | 105.15 | 明显负收益 |
| `panel_size=16` | 98.97 | 105.15 | 负收益 |
| 直接 fragment→global | 101.50 | 105.15 | 负收益 |
| 普通循环 shared epilogue | 101.36 | 105.15 | 未超过 STSM 路径 |
| column swizzle | 101.67 | 104.42 | 负收益 |
| 关闭 CTA swizzle | 42.47 | 104.42 | 严重负收益，现有 swizzle 必需 |
| `evict_first` | 92.53 | 104.42 | 明显负收益 |
| `evict_last` | 102.43 | 104.42 | 略负 |
| ptxas register usage level 5 | 101.95 | 104.42 | 负收益 |
| I/O-aware layout | 103.49 | 104.80 | 略负 |
| I/O-aware + direct epilogue | 102.06 | 104.80 | 负收益 |
| BK=32、2 stages | 95.53 | 104.59 | 负收益 |
| BK=32、3 stages | 96.86 | 104.59 | 负收益 |
| BK=32、4 stages | 99.98 | 104.59 | 仍未超过 BK64 |

这些负结果说明：当前自动 WS 配置已经不能靠一个简单开关轻松提升到 90%。

---

## 5. 对 90% 目标的当前判断

8192³ 已非常接近 90%，但剩余差距集中在难以完全消除的 epilogue 准备、流水等待和功耗状态。真正值得继续的方向是：

- 在保持 L2 顺序的前提下，让不同 tile 的计算与 epilogue 重叠；
- 减少 shared 输出重排，而不退化为低效 global scatter；
- 在不增加 TMA 发射瓶颈的情况下，提高主循环数据供应。

单纯扩大/缩小 panel、切换 unroll、改变 eviction 或缩小 BK，已被本机实测排除。

### Persistent 写回重叠探针

| 版本 | 结果 | 结论 |
|---|---|---|
| persistent + shared epilogue | 需要 **160 KiB** 动态 shared，无法设置/启动 | 96 KiB 输入流水 + 64 KiB C_shared 超过本机单 CTA 限制，且 persistent 生命周期阻止了此前的简单复用 |
| persistent + 直接写回 | 97.90 TFLOPS；直接/Graph 均逐位一致 | 能运行，但显著低于非 persistent 自动 WS，未改善写回重叠 |

---

## 6. 最终状态：90% 尚未达成

- 90% 目标为 **106.53 TFLOPS**；
- 最近多次有效测量大多在 104–105 TFLOPS；
- 当前观察到的较好五轮中位数为 **105.15 TFLOPS / 88.83%**，即使按这个会话也仍差约 1.39 TFLOPS；
- 该读数与此前 103–104 TFLOPS 的差异部分来自会话和时钟波动，不能冒充代码优化。

因此，本轮正确结论是：**已经定位剩余损失并排除了大量简单方案，但尚未稳定达到 90%。** 下一步需要新的 epilogue/调度结构，而不是继续重复这些已证伪的开关。原始代码见 `ablate_tilelang.py` 和 `persistent_auto_gemm.py`，基准变体保留在 `gemm_bf16.py`。
