# GB10 TileLang BF16 GEMM：实测结果与学习结论

> 90% 峰值利用率的专项攻关、生成码/SASS 资源检查和消融证据见 [OPTIMIZATION_90.md](OPTIMIZATION_90.md)；该目标目前尚未稳定达到。

## 1. 先给结论

**在本次完整测试矩阵中，每种形状都找到了同时超过 CUDA v14 和同会话 cuBLAS 的 TileLang 配置。**

这包括五种方形尺寸、非 2 幂的 8064³，以及带尾部/非方形的两个实例。关键结果：

- **512³**：`small_shared3` 比 v14 快约 47%，并略超两种 cuBLAS 调用路径；
- **1024³**：96×256 + 自动 WS 达到约 79.8 TFLOPS，为 cuBLAS 的 **118.1%**；
- **2048³**：128×256 + 自动 WS 为 cuBLAS 的 **101.3%**；
- **4096³**：自动 WS 达到 100.94 TFLOPS，为 cuBLAS 的 **110.9%**；
- **8192³**：自动 WS 达到 103.04 TFLOPS，为 cuBLAS 的 **106.4%**；
- **8064³**：自动 WS 为 cuBLAS 的 **106.0%**，说明收益不限于 2 的幂形状；
- **1000×992×1008 / 512×2048×1024**：96×256 自动 WS 分别达到 cuBLAS 的 **117.1% / 106.3%**。

这不意味着 TileLang 对任意未知形状都会自动获胜。当前结果依赖按形状选择配置，小形状的优势较小，生产采纳前仍应做跨时段复测。

---

## 2. 实验环境与口径

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GB10，48 SM，SM121 |
| CUDA | 系统 CUDA 13.0；普通路径 `sm_121`，自动 WS 路径 `sm_121a` |
| PyTorch | 2.11.0+cu130 |
| TileLang | 0.1.16，Linux aarch64 wheel |
| 输入/输出 | BF16，行主序 NN：A[M,K] × B[K,N] = C[M,N] |
| 累加 | FP32 |
| 精度 | 与 cuBLAS BF16 输出对拍；本报告采用的配置均逐位一致 |
| 热身 | 累计设备时间至少 30 ms |
| 正式窗口 | 实际设备时间至少 20 ms |
| 启动方式 | 预分配输出，CUDA Graph 每个图含 20 次 GEMM 调用，降低 Python 启动开销 |
| 统计 | 5 轮中位数为正式采用口径；A/B 测量顺序逐轮交换 |
| Graph 防误判 | 捕获后将输出写为 NaN，重放、同步并再次与独立参照对拍 |

TileLang 与 cuBLAS 的比值使用同一 Python 进程内、交替测得的 `torch.mm` cuBLAS 路径。v14 数字来自 C++ 可执行文件的独立复测，因此用于判断量级，不把跨进程的小于 1–2% 差异当作确定优劣。

原始 JSONL 中保留了每轮样本、最小/最大延迟、实际热身时间和正式计时窗口，见 `results/`。

---

## 3. 各形状最佳结果

| 形状 | v14 TFLOPS | 最佳 TileLang TFLOPS | 最佳配置 | TileLang 峰值利用率 | TileLang/v14 | TileLang/同会话 cuBLAS |
|---|---:|---:|---|---:|---:|---:|
| **512³** | 28.72 | **42.27** | `small_shared3` | 35.71% | **147.2%** | **102.1%** |
| **1024³** | 60.58 | **79.78** | `b96n256_auto_ws_121a` | 67.40% | **131.7%** | **118.1%** |
| **2048³** | 87.71 | **90.45** | `big_auto_ws_121a` | 76.41% | **103.1%** | **101.3%** |
| **4096³** | 95.41 | **100.94** | `big_auto_ws_121a` | 85.27% | **105.8%** | **110.9%** |
| **8192³** | 99.54 | **103.04** | `big_auto_ws_121a` | 87.05% | **103.5%** | **106.4%** |

峰值利用率 = 最佳 TileLang TFLOPS ÷ 118.37 × 100%，分母为本机实测 BF16 `mma.sync` 峰值。

说明：

1. 512³ 的 C++ `cublasGemmEx` 五轮中位数为 **38.07 TFLOPS**，PyTorch/cuBLAS 同会话为 **41.41 TFLOPS**；TileLang 的 42.27 超过两者。对 v14 的提升约 **47.2%**，这是最明确的收益。
2. 512³ 多次五轮实验的最佳配置中位数约为 41.6–42.3 TFLOPS；对 PyTorch/cuBLAS 的领先较小，但对 v14 的提升很大。
3. 2048³ 最新五轮结果为 90.45 vs 89.32，优势约 1.3%，仍需跨时段复测；1024³ 的 96×256 结果则有约 18% 的明确优势。
4. 1024³ 来自 `results/b96_1024.jsonl`；4096³/8192³ 采用 `results/b96_4096.jsonl`、`results/b96_8192.jsonl` 中同轮表现更好的 128×256 自动 WS，而不是误用同文件的 96×256 数据。

### 非 2 幂、尾部与非方形验证

| M×N×K | v14 TFLOPS | 最佳配置 | TileLang TFLOPS | TileLang 峰值利用率 | TileLang/v14 | TileLang/同会话 cuBLAS | 直接/Graph 精度 |
|---|---:|---|---:|---:|---:|---:|---|
| 8064³ | 99.47 | `big_auto_ws_121a` | **99.84** | 84.34% | 100.4% | **106.0%** | 逐位一致 |
| 1000×992×1008 | 56.38 | `b96n256_auto_ws_121a` | **73.66** | 62.23% | **130.7%** | **117.1%** | 逐位一致 |
| 512×2048×1024 | 60.43 | `b96n256_auto_ws_121a` | **79.32** | 67.01% | **131.2%** | **106.3%** | 逐位一致 |

1000×992×1008 同时覆盖 M、N、K 的非 tile 整数倍尾部。96×256 在这里不仅改善填充，也显著超过 v14；8064³ 对 v14 则只有约 0.4% 的中位优势，应按基本持平理解。原始记录见 `results/tail_tests.jsonl`、`results/auto_ws_{8064,tail,rect}.jsonl` 与 `results/b96_{8064,tail,rect}.jsonl`；后台任务退出码均为 0。

### 第二阶段：为什么 `sm_121a + 自动 WS` 能继续提速

自动 WS 与第一阶段的 `big_shared` 使用相同的 BM=128、BN=256、BK=64、2-stage 和 shared/TMA-store 主体，关键差别是 target 与 ProducerConsumerWS 路径：

| 形状 | 第一阶段最佳 | 自动 WS | 结构收益 |
|---|---:|---:|---:|
| 1024³ | 60.59（`big_shared`） | 64.93（128×256 自动 WS） | 约 +7% |
| 2048³ | 82.95（`big_shared`） | 90.45（128×256 自动 WS） | 约 +9% |
| 4096³ | 93.63（同轮 `big_shared`） | 100.94（128×256 自动 WS） | 约 +8% |
| 8192³ | 95.10（同轮 `big_shared`） | 103.04（128×256 自动 WS） | 约 +8% |

生成码显示自动 WS 把原始 256 线程扩展为 384 线程：256 个计算线程加一个生产者组，并使用 full/empty mbarrier、TMA load、`setmaxnreg` 和 TMA store。K 循环中没有每轮 CTA 级 `__syncthreads()`，这与手写 v14 消除全局同步的方向一致。

但小形状并非一律受益：512³ 的 `small_auto_ws_121a_s3` 为 40.33，低于保留的 `small_shared3` 42.27。自动 WS 的生产者开销和寄存器重配置仍是成本，需要按形状选择。

另一个关键变量是 BM=96。它在 1024³ 产生 44 个 CTA，比 128×256 的 32 个更接近 48 SM，同时保持较大的 N tile；生成码中每个计算线程有 96 个 FP32 累加器。1024³ 因此进一步达到 79.78 TFLOPS。它还在两个尾部/非方形实例上获胜，但在 2048³、4096³、8192³ 和 8064³ 上又输给 128×256，所以应作为配置族的一员，而不是全局替换。

---

## 4. 关键消融：为什么 512³ 能超过 v14

### 4.1 128×64 配置的 stage × epilogue 分解

以下均为 512³、BF16 输出、FullRow、256 线程：

| 配置 | stages | 写回 | TFLOPS |
|---|---:|---|---:|
| `small` | 2 | fragment 直接写回 | 33.47 |
| `small3` | 3 | fragment 直接写回 | 35.61 |
| `small_shared2` | 2 | shared staging + TMA store | 39.10 |
| **`small_shared3`** | **3** | **shared staging + TMA store** | **42.27** |
| `small_shared4` | 4 | shared staging + TMA store | 41.23 |

可以看到：

- 仅把 2-stage 改为 3-stage：约 +6.4%；
- 仅给 2-stage 加 shared/TMA 写回：约 +16.8%；
- 两者组合：42.27，形成最佳结果；
- 再增加到 4-stage：开始负收益。

这符合 v14 报告中强调的“写回与流水耦合”，也说明 TileLang 的 stage 数和 epilogue 仍需实测，不是越大越好。

### 4.2 其他 512³ 假设的结果

| 配置 | TFLOPS | 结论 |
|---|---:|---|
| `small_bk128_shared2` | 39.60 | BK=128 减少循环/同步，但没有超过 BK=64、3-stage |
| `rect64x128_shared3` | 40.29 | 矩形 CTA 有效，但仍低于最佳值 |
| `rect64x128_shared4` | 40.85 | 加深一级有所改善，仍未采纳 |
| `rect32x128_shared2/3` | 31.31 / 27.34 | 更小 M tile 损失明显，证伪 |
| `tile64_shared` | 37.90 | 64 个 CTA 填满 SM 仍不足以补偿较小 warp tile 的 ILP 损失 |

“更多 CTA”不是充分条件；warp tile、ILP 和写回开销仍然重要。

### 4.3 `big_shared` 对大形状的影响

| 形状 | `big` 直接写回 | `big_shared` | 变化 |
|---|---:|---:|---:|
| 1024³ | 52.82 | 60.59 | **+14.7%** |
| 2048³ | 74.31 | 82.94 | **+11.6%** |
| 4096³ | 90.50 | 93.03 | **+2.8%** |
| 8192³ | 93.96 | 93.57 | 约持平/略负 |

shared staging + TMA store 是真实有效的优化，但收益随形状变化；8192³ 不再受益。

---

## 5. 生成 CUDA 里实际发生了什么

### Lesson 01：简洁 Level 2 写法

`lesson01_minimal_gemm.py` 使用 128×128×64、2 stages、256 线程。关闭自动 warp specialization 后，生成码确认包含：

- `__launch_bounds__(256, 1)`；
- `tl::cp_async_gs<16>`、`cp_async_commit/wait`；
- `__syncthreads`；
- A 的 `ptx_ldmatrix_x4`、B 的 `ptx_ldmatrix_x4_trans`；
- BF16 `m16n8k16` 的 `tl::mma_sync`；
- FP32 fragment 转 BF16 后直接写回。

它生成了张量核和双缓冲 `cp.async`，但**不是 TMA 输入路径**。这就是“Python 代码很短”与“底层实现仍需要检查”的区别。

### `small_shared3`：shared 生命周期复用 + TMA store

生成码显示：

```cpp
void* a_shared = ((void*)((char*)buf_dyn_shmem + 0));
void* c_shared = ((void*)((char*)buf_dyn_shmem + 0));
...
tl::tma_store(...);
tl::tma_store_arrive();
tl::tma_store_wait<0, true>();
```

`c_shared` 与 `a_shared` 复用同一 shared arena 起点。也就是说，虽然 Python 中新增了一个逻辑 shared buffer，编译器会在生命周期允许时复用物理空间。这正是不能只按所有逻辑 buffer 大小机械相加来判断 shared 用量的原因。

### Lesson 02：显式 TMA 不一定更快

`lesson02_tma_gemm.py` 明确生成 A/B 的 `CUtensorMap`、TMA load 和 mbarrier，且直接调用、Graph 重放均逐位一致。但 1024³ 只有约 **43 TFLOPS**。

当前示例把 256 线程分为 128 个生产者 + 128 个计算线程，计算资源和调度都与 v14 不同。它证明的是“TileLang 能表达显式 TMA/生产者消费者”，不是“只要写 TMA 就会更快”。

### `sm_121` 与 `sm_121a`：修正过早结论

普通 `sm_121` 目标下，自动 WS 曾生成 384 线程以及 `warpgroup_reg_alloc/dealloc`，nvcc 因模板未启用 CTA register reconfiguration 而报错，所以 Lesson 01 先关闭自动 WS。

后续改用 `sm_121a` 后，自动 WS 在 GB10 上编译、运行和 Graph 对拍全部通过。生成码包含 TMA load/store、`setmaxnreg` 和 mbarrier，K 循环没有每轮 CTA 级 `__syncthreads()`；1024³ 初步达到 **64.93 TFLOPS**，已超过 v14 的 60.58，并达到同会话 cuBLAS 的约 97.3%。

因此，正确结论不是“GB10 不支持 WS”，而是“普通 `sm_121` 与 arch-specific `sm_121a` 的模板路径不同，必须分别验证”。

---

## 6. 与 v14 对照后学到的 TileLang 知识

1. `T.gemm` 不是 cuBLAS 调用；它会在 SM121 上生成 LDSM/MMA。
2. `T.Pipelined` 是一种调度描述，不保证固定生成某一种 TMA/mbarrier 结构。
3. `T.alloc_fragment` 表示分布到线程的寄存器 fragment，不是每线程完整 tile。
4. `T.use_swizzle` 只改变 CTA 遍历；它无法弥补不合理的 warp tile。
5. shared 逻辑分配与物理占用之间隔着生命周期规划，必须看生成码。
6. epilogue 是 GEMM 的一部分，不能只优化主循环。
7. 自动 warp specialization 既有架构限制，也有资源代价；手动 TMA 同样需要实测。
8. TileLang 的优势是更快地做这些结构实验，而不是消除性能分析。

---

## 7. 限制与后续方向

- 当前是固定 A/B/C 地址、重复调用的热缓存稳态测试；不包含首次 JIT、输入生成和主机初始化时间。
- CUDA Graph 测的是每次 GEMM 调用的平均时间；cuBLAS 一次调用是否含多个设备 kernel 由库自己决定。
- PyTorch/cuBLAS 与 C++ `cublasGemmEx` 可能选择不同算法，所以报告同时保留了已有 C++ 基线，不用弱基线制造加速。
- 本次没有用 Nsight Compute counter 做归因；结论来自生成码和消融实测。
- 当前成果是按形状独立 JIT 编译的研究配置，尚未封装成带自动分派、AOT 编译和长期缓存策略的通用生产 GEMM 库。
- 512³ 对 cuBLAS、2048³ 对 cuBLAS、8064³ 对 v14 的优势较小；其他形状的余量更大，但生产采纳前都应做跨时段和真实工作负载复测。
- 本次覆盖的形状都已找到领先配置，但不能据此推断任意未知 M/N/K；新形状仍应复用教程中的正确性与单变量实验流程。

完整练习和代码解释见 [TUTORIAL.md](TUTORIAL.md)。建议从 [lesson01_minimal_gemm.py](lesson01_minimal_gemm.py) 开始，再运行 [lesson02_tma_gemm.py](lesson02_tma_gemm.py) 与 [lesson03_tma_pipeline.py](lesson03_tma_pipeline.py) 理解手工同步的代价，最后使用 `gemm_bf16.py` 对比 `sm_121/sm_121a` 和自动 WS。
