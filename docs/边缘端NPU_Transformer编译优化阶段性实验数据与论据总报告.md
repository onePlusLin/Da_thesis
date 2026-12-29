# 面向边缘端 NPU 的 Transformer 模型异构编译优化：阶段性实验数据与核心论据总报告

> **适用用途**：毕业论文开题/中期/正文第 1～5 章直接引用的**实测数据总账、痛点论据库、优化成果表与文件索引**。  
> **归档日期**：2026-12-25  
> **配套详细文档**：
> - 实验归档总索引：[experiments_deeploy_ethosu/README.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/README.md)
> - 跨平台指标与公式手册：[跨平台评估指标与计算口径手册.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/跨平台评估指标与计算口径手册.md)
> - WRASC 算法与源码设计方案：[权重重用感知的边缘NPU级联调度优化方案.md](file:///home/zj/Apps/Da_thesis/docs/权重重用感知的边缘NPU级联调度优化方案.md)

---

## 一、核心研究主线与跨平台实验体系总览

### 1.1 论文核心命题（Motivation 一句话概括）

边缘端异构 NPU 平台普遍受限于**极小片上 SRAM（128～384 KiB / 2 MiB）与窄带宽高能耗片外存储（HyperRAM / DRAM）**。现有边缘编译器（无论学术界还是工业界）均沿用面向 CNN 的假设，在部署 **Transformer** 这种**“大权重 GEMM + 相对小激活 + Attention 全局同步墙 + 密集非矩阵辅助算子”**负载时，普遍陷入**双向失灵**：
1. **一刀切外存降级 / 放弃级联**：一旦模型总权重超过片上容量，激活被迫跟着权重溢写外存，或因布局约束彻底放弃级联，片外访存占总能耗 **88%～96%**；
2. **盲目深层行融合 / 贪心级联**：沿序列维切碎大权重 Linear（如 Stream TC 2025、Arm Regor 默认级联），导致**权重复用率从 $S$ 暴跌至条带高度 $b$**，片外权重被反复重读 **17×～62×**，延迟与 EDP 双双负优化。

### 1.2 两大代表性实验平台与横向文献参照

| 维度 | 学术界代表：**PULP Siracusa + Deeploy (TCAD 2024)** | 工业界代表：**Arm Ethos-U65 / U85 + ExecuTorch & Vela/Regor 5.3.0** | 学术界层融合参照：**Stream (TC 2025)** |
|---|---|---|---|
| **硬件架构** | 8 核 RISC-V Cluster + N-Eureka NPU (1×1 峰值 1,152 MAC/c) + 8 MiB NMS | Cortex-M55/M85 + Ethos-U65/U85-256 (256 MAC/c, 1 GHz) | 多核/单核空间加速器（分析建模） |
| **存储层级** | L1 (256 KiB) / L2 (2 MiB) / L3 HyperRAM (片外) | 片上专用 SRAM (384 KiB) / 片外 DRAM (`Dedicated_Sram_384KB`) | 片上 SRAM / 片外 DRAM |
| **编译与调度方式** | 显式软件 DMA 切块（OR-Tools CP + Mako 代码生成） | ExecuTorch 前端量化分区 → **C++ Regor 后端**自动级联、权重压缩缓冲与指令流生成 | 细粒度行级深度优先层融合 |
| **验证手段** | **GVSoC 周期精确仿真**（纯净无 `printf` 计时，全量输出 `Errors = 0`） | **Regor 周期精确性能/带宽模型** + 标准分析能耗/EDP 模型 | 文献报告结论（MobileBERT EDP 恶化 +33%） |

### 1.3 统一评估指标口径

- **片外权重放大系数**：$\alpha_W = \frac{B_{\text{DRAM,weight}}}{S_{\text{weight}}}$（理想值 $1.0\times$，$>1$ 表示权重重复搬运）。
- **有效算力与硬件利用率**：$\text{MAC/cycle} = \frac{N_{\text{MAC}}}{T_{\text{cycles}}}$，$\eta = \frac{\text{MAC/cycle}}{\text{Peak MAC/cycle}}$。
- **分析能耗与 EDP**（Horowitz ISSCC 2014 / 22–28nm INT8 标准口径：$e_{\text{MAC}}=0.2\text{ pJ/MAC}$，$e_{\text{SRAM}}=5.0\text{ pJ/B}$，$e_{\text{DRAM}}=160\text{ pJ/B}$）：
  $$E_{\text{total}} = N_{\text{MAC}} e_{\text{MAC}} + B_{\text{SRAM}} e_{\text{SRAM}} + B_{\text{DRAM}} e_{\text{DRAM}}, \qquad \text{EDP} = E_{\text{total}} \times T_{\text{delay}}\;(\mu\text{J}\cdot\text{ms})$$

---

## 二、论据模块 1：Deeploy + Siracusa 原论文复现、痛点剖析与原型优化

> 原始 CSV：[deeploy_paper_repro_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/deeploy_siracusa/csv/deeploy_paper_repro_summary.csv)、[cross_model_l3_optimization_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/deeploy_siracusa/csv/cross_model_l3_optimization_summary.csv)  
> 详细报告：[Deeploy论文实验复现结果报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/Deeploy论文实验复现结果报告.md)、[Siracusa_microLlama_Profiling分析报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/Siracusa_microLlama_Profiling分析报告.md)  
> 论文配图：[fig_deeploy_paper_repro.png](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/figures/fig_deeploy_paper_repro.png)、[fig1~fig4](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/figures/)

### 2.1 Deeploy (TCAD 2024) 原论文 32 组实验全量复现（纯净 GVSoC，全 `Errors = 0`）

1. **实验 A（Fig. 6，单算子 GEMM 异构卸载对比）**：
   - `Regular_RQPerColumn`（大矩阵）：`1-core` (`247,813`) → `8-core` (`61,330`, `4.04×`) → `+N-Eureka` (`9,197`, `26.94×`) → `+N-Eureka+NMS` (`7,897`, **`31.38×`** vs 1-core / **`7.77×`** vs 8-core)。
   - `Batch_RQ`（极小 16 输出矩阵）：`8-core` (`4,379`) **快于** `8-core+NPU` (`4,642`) 与 `8-core+NPU+NMS` (`4,588`) → **直接证实“无代价模型盲目卸载 NPU 会产生负收益”**。
2. **实验 B（Fig. 7，并行 Prompting 模式）**：
   - `microLlama8_parallel` (`S=8`)：`8-core` (`2,650,160`) → `+NPU+NMS` (`1,710,369`，提速 **`1.55× / +54.9%`**)。
   - `microLlama32_parallel` (`S=32`)：`8-core` (`11,760,913`) → `+NPU+NMS` (`8,024,161`，提速 **`1.47× / +46.6%`**)。
3. **实验 C（Table I & Fig. 8，自回归 KV-Cache 随上下文 $S=1 \to 64$ 扩展）**：

| 自回归步长 $S$ | `8-core` 周期 | `+NPU` 周期 | `+NPU+NMS` 周期 | NPU+NMS 相对 8-core 提速 | NMS 额外收益 |
|:---:|---:|---:|---:|---:|---:|
| `S = 1` | `505,226` | `461,908` | `398,169` | **`+26.9%`** | `+16.0%` |
| `S = 4` | `526,139` | `483,097` | `417,563` | `+26.0%` | `+15.7%` |
| `S = 8` | `555,605` | `512,364` | `450,168` | `+23.4%` | `+13.8%` |
| `S = 16` | `604,543` | `564,597` | `496,918` | `+21.7%` | `+13.6%` |
| `S = 32` | `680,438` | `639,732` | `575,386` | **`+18.3%`** *(原论文 ~19%)* | `+11.2%` |
| `S = 64` | `812,641` | `770,114` | `705,952` | **`+15.1%`** *(单调衰减)* | **`+9.1%`** |

> **核心论据**：随着自回归上下文增长，CPU 端 Attention / KV-Cache 搬运占比不断膨胀，叠加 `S=1` 时 N-Eureka 空间阵列利用率跌至 1/8，导致纯线性层加速的端到端收益从 `+26.9%` 单调衰减至 `+15.1%`。

### 2.2 超片上 L2（>2 MiB）多模态 Transformer 挖出的 4 大系统级痛点

使用参数化 INT8 ONNX 生成器（[gen_edge_transformers.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/gen_edge_transformers.py)）构造 4 个超过 2 MiB L2 容量的跨模态 Transformer 后，实测暴露 Deeploy 的 4 大通用缺陷：
1. **痛点 1 — 粗粒度“一刀切”外存降级 + 同步阻塞 L3 DMA (`l3DmaHack`)**：开启 `--defaultMemLevel L3` 后，原本仅 `67~222 KiB` 的中间激活被强行全部刷回慢速 L3 HyperRAM；同时 `L3Dma.py:64` 套用了 `BlockingDmaFromAsyncDmaAdapter`，将 L3 异步双缓冲一刀切废成同步阻塞，导致 16.8 MB Transformer 中仅 L3 搬运就占 **76.9%** 总周期。
2. **痛点 2 — 长序列下 L3 权重 `3.4×～4.5×` 重复搬运放大**：L3→L2 切块与 L2→L1 空间维 $S$ 切块强耦合、缺乏 L2 权重驻留复用，导致 `KWT2_Audio`（2.25 MiB 权重）产生高达 `13.51M` L3 周期（权重放大 ~4.5×），`MiniViT_Vision`（3.00 MiB）产生 `8.88M` L3 周期（~3.4×）。
3. **痛点 3 — 长序列 $O(S^2)$ CPU Attention 算子墙**：`KWT2_Audio` (`S=98`) 的 CPU Attention 耗时 `10.92M` 周期（占 **36.2%**，比全部 NPU Linear 慢 **5.1×**），期间 NPU 与 L3 总线 100% 闲置。
4. **痛点 4 — L2→L1 单缓冲退化与 ~1.5 MiB L2 容量闲置**：`DBOnlyL3Tiler` 将内层 L2→L1 降级为单缓冲 `[SB]`，使 L2→L1 DMA 慢于 NPU 计算；同时激活锁回 L2 后，片上 2 MiB L2 仍空置 `~1.5 MiB` 未用于热点权重常驻。

### 2.3 原型优化实测成果（权重-激活解耦锁 L2 + 修复 3 个底层 Bug + 真异步 L3）

非侵入式修复了 Deeploy 混合层级内存规划的 3 个结构性 Bug（`Tiler.computeMemoryMap` L2 偏移冲突、`TileConstraint.wrapTilingSolution` 内层切分遗漏、`SingleBufferingTilingCodeGeneration` `TILING_I` 偏移归零）并解除 `l3DmaHack`（脚本：[run_mvp_act_l2.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/run_mvp_act_l2.py)、[run_mvp_async_all.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/run_mvp_async_all.py)）。**4 个跨模态大模型在关闭 `--profileTiling` 的纯净 GVSoC 仿真下全部 `Errors = 0`**：

| 模型 | 模态与规模 | 权重大小 | 官方 L3 基线周期 | **ActL2 + 真异步 L3 周期** | 实测加速比 | 延迟降低 | L2 动态池占用 | 精度校验 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`KWT2_Audio`** | 语音 12L, `S=98` | `2.25 MiB` | `54,490,387` | **`25,699,068`** | **`2.12×`** | `-52.8%` | `213 KiB` | `0 / 12,544` |
| **`Transformer_8L`** | 通用 8L, `S=16` | `4.11 MiB` | `14,985,829` | **`7,729,666`** | **`1.94×`** | `-48.4%` | `67 KiB` | `0 / 4,096` |
| **`MiniViT_Vision`** | 视觉 4L, `S=64` | `3.00 MiB` | `24,193,167` | **`12,850,054`** | **`1.88×`** | `-46.9%` | `194 KiB` | `0 / 16,384` |
| **`TinyStories_4L_AR32`** | NLP 4L 自回归 | `3.00 MiB` | `6,733,290` | **`4,150,571`** | **`1.62×`** | `-38.4%` | `222 KiB` | `0 / 256` |

*(注：同步验证了 `Transformer_8L` 仅开启 `ActL2` 同步版为 `9,894,538` 周期 / `1.51×`，叠加真异步 L3 进一步提速至 `7,729,666` / `1.94×`；并排除了 `--profileTiling` 中 `printf` 屏蔽异步 DMA 时间的测量陷阱与 `--l1 180000` / `--l2 1500000` 消融校验。)*

---

## 三、论据模块 2：ExecuTorch + Arm Ethos-U65/U85 工业界 SOTA 剖析

> 原始 CSV：[ethosu_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/ethosu_summary.csv)、[mobilebert_and_cascade_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/mobilebert_and_cascade_summary.csv)  
> 专项报告：[EthosU_MobileBERT与Regor级联实测报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/EthosU_MobileBERT与Regor级联实测报告.md)

### 3.1 编译器架构边界真相

源码实证表明：ExecuTorch（`backends/arm/`）负责前端图捕获、PT2E INT8 量化、分区委托（`EthosUPartitioner`）与 ATen→TOSA 降维；**100% 的 Ethos-U NPU 算子级联、切块调度、权重压缩缓冲、SRAM/DRAM 内存分配及指令流生成全部由 Arm Vela 的 C++ 后端 `Regor`（`ethosu/regor/compiler/`）完成**。

### 3.2 跨代 NPU 基准对比（统一公平条件 `Dedicated_Sram_384KB`）

| 模型 | 目标 NPU | 委托率 | Peak SRAM | Total DRAM | Weight DRAM ($\alpha_W$) | Act Spill DRAM | 总周期 (`Cycles`) | 延迟 (`1 GHz`) | 核心结论 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`MiniViT_4L`** (`209.7M` MAC) | `Ethos-U65-256` | `100%` | `146.5 KiB` | `19.97 MB` | `3.03 MB` | **`16.88 MB`** | `11,301,958` | `11.30 ms` | U65 利用率仅 `7.25%`，算术强度 `21.0 Ops/B` |
| **`MiniViT_4L`** (`209.7M` MAC) | `Ethos-U85-256` | `100%` | `116.0 KiB` | **`3.98 MB`** | `3.76 MB` | **`0.11 MB`** | **`3,120,876`** | **`3.12 ms`** | U85 快 **`3.62×`**，算术强度 `105.4 Ops/B` |
| **`MobileBERT_1L`** (`S=128`, `111.6M` MAC) | `Ethos-U65-256` | `100%` (69 ops) | `354.0 KiB` | `11.74 MB` | `0.80 MB` (`~1.0×`) | `10.94 MB` | `5,957,374` | `5.96 ms` | **`MatMul` 吃掉 65.4% 总周期**（利用率 `0.38%`） |
| **`MobileBERT_1L`** (`S=128`, `111.6M` MAC) | `Ethos-U85-256` | `100%` (53 ops) | `360.0 KiB` | **`3.00 MB`** | `0.86 MB` (`1.02×`) | `2.14 MB` | **`1,886,556`** | **`1.89 ms`** | U85 快 **`3.16×`**，但整体利用率仅 **`23.1%`** |

### 3.3 工业界 SOTA（Ethos-U85 + Regor）依然存在的 4 大硬核痛点

1. **痛点 A — 非矩阵算子税高达 `45.0%`**（`MobileBERT_1L` U85）：虽然 U85 原生解决了 `MatMul`（仅占 `2.1%` 周期），4×FFN 核心 `Conv2D` 利用率高达 `94%～98%`，但 **`Rescale` 占 `30.4%`（57.4 万周期，利用率 `0.19%`）+ `ReduceMax` 占 `14.6%`（27.5 万周期，利用率 `0.09%`）= `45.0%`**！根因在于前端未折叠 `NoNorm` 仿射重缩放，且 `ReduceMax` 沿通道维 `C` 归约造成 32 路硬件阵列 31 路空转。
2. **痛点 B — 布局强绑定导致默认 `Cascades = 0`**：Regor 的 `CascadeBuilder` 仅实现 Y 轴（`Height`）切分（`scheduler.cpp:2118` 断言 `"Only y-striping implemented"`），而 ExecuTorch 默认将 Transformer 序列维映射在 `W` 轴（`[1, H=1, W=S, C]`），导致全图被动放弃级联。
3. **痛点 C — 一旦解锁 Y 轴级联，原版 Regor 活生生重演 Stream 的权重重读灾难**：在**同一份** `ffn_H1024.tosa` 上严格对比默认开启级联 vs `--disable-cascading`：
   - 开启级联把 7 层 FFN 贪心串成 1 条长级联（86 个 `b=12` 条带），后 6 层权重缓冲清零 → **权重 DRAM 从 `0.52 MB` 暴涨至 `32.39 MB`（`62.3×` 权重重读！）**，核心 7 层反而**慢了 `16.5%`**（`11.40M` vs `9.78M` 周期），总 DRAM 反增 `+3.44 MB`！
4. **痛点 D — 源码级定位到 3 处 Regor 5.3.0 底层缺陷（含 1 处官方隐藏 Bug）**：
   - `cascade_builder.cpp:287-305`：`uncascadedStagingUsage` 与级联代价完全忽略编码权重体积，导致 `S=512` 漏建级联、`S=1024` 贪心拉长级联；
   - `scheduler.cpp:1475 & 1703`：CNN 时代的 `STARTUP_DELAY_CYCLES=1000` 与 `originalPerf < newPerf` 误杀多条带级联内的权重常驻缓冲；
   - **`faststorage_allocator.cpp:141`（官方隐藏 Bug）**：原代码写死 `if (cost->cascade == 0)`，遗漏了每段级联最后一个算子（`cost->cascade == schedOp->Index()`）的完整输出张量，导致级联出口激活永远被强行踢回 DRAM。

---

## 四、论据模块 3：WRASC 源码改造与 15 组严格同 TOSA 消融成果

> 编译器源码补丁：[regor_wrasc.patch](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/regor_wrasc.patch)（3 文件 `+230/-16` 行）  
> 消融汇总 CSV（含周期/DRAM/能耗/EDP）：[wrasc_ablation_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/wrasc_ablation_summary.csv)  
> 15 份原始日志：[logs/wrasc_ablation/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/wrasc_ablation/)

### 4.1 提出的优化方法（WRASC + 2D 序列折叠）

1. **权重重用感知的净片外访存准入判据**：
   $$\Delta D_{\text{net}}(C, P, b) = \underbrace{\sum_{i=s+1}^{e} \mathbb{I}_{\text{spill}}(o_{i-1}\!\to\!o_i)\cdot 2A_i^{\text{in}}}_{\text{省下的激活 DRAM}} - \underbrace{\sum_{o_i \in C \setminus P} \left(\left\lceil\frac{S}{b}\right\rceil - 1\right) W_i}_{\text{新增的权重重读 DRAM}} > 0$$
2. **三阶段协同机制**：① 权重优先预算 + 瓶颈收缩点（$A_i^{\text{in}} < A_{i-1}^{\text{in}}$）短段切分；② 级联内权重常驻激活 + 边界激活 SRAM 预留 + 修复 `FastStorageAllocator` 级联出口驻留 Bug；③ 单调代价回退闸门（负收益级联自动回退，100% 保证单调不退化）。
3. **硬件微块感知的 2D 序列折叠**：将 1D 序列 `[1, 1, S, C]` / `[1, S, 1, C]` 等价折叠为 `[1, S/8, 8, C]`，同时满载 Ethos-U85 `[1, 4, 8]` 微块宽度并解锁 Y 轴条带级联。

### 4.2 15 组严格同 `.tosa` 三方消融总表（`Ethos-U85-256`, `Dedicated_Sram_384KB`）

| 负载与布局 | 编译器模式 | 级联数 | 全模型周期 | 核心 7 层 FFN 周期 | Weight DRAM | Total DRAM | 总能耗 (`μJ`) | **全模型 EDP (`μJ·ms`)** | **EDP 变化 (vs 原版默认)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`FFN_S512_H512W1`** | Upstream (ON / OFF) | `0` | `25,439,787` | `4,893,288` | `0.52M` | `81.09M` | `13,436.1` | `341,811.5` | `基准` |
| **`FFN_S512_H512W1`** | **Ours (WRASC)** | **`3`** | **`22,558,677`** | **`2,012,178` (`2.43×`)** | `3.33M` | **`68.96M`** | **`11,544.9`** | **`260,436.5`** | **`-23.8%`** |
| **`FFN_S512_H64W8`** *(2D)* | Upstream (ON / OFF) | `0` | `3,517,436` | `1,488,656` | `0.52M` | `9.06M` | `1,586.4` | `5,580.1` | `基准` |
| **`FFN_S512_H64W8`** *(2D)* | **Ours (WRASC)** | **`3`** | **`3,128,561`** | **`1,099,781` (`1.35×`)** | `1.83M` | **`6.64M` (`-26.7%`)** | **`1,209.9`** | **`3,785.1`** | **`-32.2%` (`1.47×` 优！)** |
| **`FFN_S1024_H1024W1`** | Upstream (Casc ON) | `1` (`1→7`) | `52,489,555` | `11,397,520` | `32.39M` (`62.3×`) | `165.09M` | `27,289.0` | `1,432,387.5` | `基准` |
| **`FFN_S1024_H1024W1`** | **Ours (WRASC)** | **`0` *(回退)*** | **`50,873,899`** | **`9,781,864` (`1.17×`)** | **`0.52M` (`1.0×`)** | **`161.65M`** | **`26,784.8`** | **`1,362,647.2`** | **`-4.9%`** *(全额止损)* |
| **`FFN_S1024_H128W8`** *(2D)* | Upstream (Casc ON) | `2` | `7,513,714` | `3,485,690` | `9.07M` (`17.4×`) | `20.66M` | `3,560.0` | `26,748.4` | `基准` |
| **`FFN_S1024_H128W8`** *(2D)* | **Ours (WRASC)** | **`0` *(回退)*** | **`7,001,255`** | **`2,972,944` (`1.17×`)** | **`0.52M` (`1.0×`)** | **`17.65M`** | **`3,095.0`** | **`21,668.5`** | **`-19.0%`** *(全额止损)* |
| **`MobileBERT_1L_S128`** | Upstream (ON / OFF) | `0` | `1,886,556` | — | `0.86M` | `3.00M` | `549.2` | `1,036.1` | `基准` |
| **`MobileBERT_1L_S128`** | **Ours (WRASC)** | `0` | **`1,886,556`** | — | **`0.86M`** | **`3.00M`** | **`549.2`** | **`1,036.1`** | **`0.0%`（比特级零回归）** |

- **EDP 敏感性稳健性验证**：当片外访存能耗系数在 $e_{\text{DRAM}} \in \{100,\ 160,\ 200\}\text{ pJ/B}$ 全区间变化时，EDP 降幅高度稳定：`FFN_S512_H64W8` 稳定在 **`-30.8% ～ -32.7%`**，`FFN_S512_H512W1` 稳定在 **`-23.4% ～ -24.0%`**，`FFN_S1024_H128W8` 稳定在 **`-18.2% ～ -19.3%`**。
- **叠加 2D 序列折叠的综合收益**：`2D 折叠 + WRASC` 对比原始 1D 基线，在 `S=512` 上核心 7 层加速 **`4.45×`**、总 DRAM 降 **`12.2×`**、全模型 EDP 优 **`90.3×`**；在 `S=1024` 上核心 7 层加速 **`3.83×`**、总 DRAM 降 **`9.35×`**。

---

## 五、毕业论文结构映射与后续拓展路线

| 论文对应章节 | 已有扎实支撑材料 | 后续可选拓展（锦上添花） |
|---|---|---|
| **第 1 章 绪论与动机** | Stream (TC 2025) MobileBERT EDP +33% + Deeploy 32 组复现 + Regor 同模型 62.3× 权重重读实证 + 跨代 U65/U85 瓶颈转移表 | 补充论文引言配图（EDP 对比柱状图） |
| **第 2 章 背景与编译器架构分析** | Deeploy 架构与 Siracusa 存储层级 + ExecuTorch/TOSA/Regor 编译边界 + 跨平台评估公式手册 | — |
| **第 3 章（创新点 1）硬件感知图与张量布局优化** | 2D 序列折叠（微块对齐与解锁 Y-striping，实测提速 `3.83×~4.45×`） | ① 将 2D 序列折叠自动化为 ExecuTorch TOSA Pass；② **MobileBERT `NoNorm` 折叠消除 `Rescale`（30.4%）** + **`ReduceMax` 归约轴向量化（14.6%）** |
| **第 4 章（创新点 2）权重重用感知的分级存储与分段级联** | ① **Deeploy (Siracusa)**：`ActL2` 解耦锁 L2 + 真异步 L3（4 跨模态模型提速 **`1.62×~2.12×`**，全 `Errors=0`）；② **Regor (Ethos-U85)**：WRASC 分段级联 + 单调回退闸门 + 官方 Bug 修复（核心提速 **`1.17×~2.43×`**，EDP 降 **`19%~32%`**，零回归） | 在 Deeploy 端补齐 L2 权重常驻（热点层 Weight Pinning）或在 Regor 端扩展到完整 MobileBERT / MiniViT / KWT-2 多层模型 |
| **第 5 章 全栈跨平台实验评估** | 涵盖两大架构（PULP Siracusa + Arm Ethos-U65/U85）、多模态模型集（音频/视觉/NLP/自回归）、周期/带宽/利用率/能耗/EDP 全维指标 | 汇总生成最终论文高清图（300 DPI） |

---

## 六、全部原始材料与脚本一键索引

| 类别 | 路径 | 说明 |
|---|---|---|
| **核心文档** | [边缘端NPU_Transformer编译优化阶段性实验数据与论据总报告.md](file:///home/zj/Apps/Da_thesis/docs/边缘端NPU_Transformer编译优化阶段性实验数据与论据总报告.md) | 本文档（全阶段总账） |
| **算法设计** | [权重重用感知的边缘NPU级联调度优化方案.md](file:///home/zj/Apps/Da_thesis/docs/权重重用感知的边缘NPU级联调度优化方案.md) | WRASC 数学公式、源码改法与实测验证 |
| **Deeploy 报告** | [Deeploy论文实验复现结果报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/Deeploy论文实验复现结果报告.md) | 原论文 Exp A/B/C 32 组复现详表 |
| **microLlama 分析** | [Siracusa_microLlama_Profiling分析报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/Siracusa_microLlama_Profiling分析报告.md) | 算子级 Profiling 剖析与瓶颈分解 |
| **Ethos-U 报告** | [EthosU_MobileBERT与Regor级联实测报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/EthosU_MobileBERT与Regor级联实测报告.md) | MobileBERT 算子瓶颈 + 级联 A/B + WRASC 消融 |
| **评估口径** | [跨平台评估指标与计算口径手册.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/跨平台评估指标与计算口径手册.md) | 跨平台 LaTeX 公式与对标规范 |
| **核心 CSV** | [deeploy_paper_repro_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/deeploy_siracusa/csv/deeploy_paper_repro_summary.csv) / [cross_model_l3_optimization_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/deeploy_siracusa/csv/cross_model_l3_optimization_summary.csv) / [ethosu_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/ethosu_summary.csv) / [mobilebert_and_cascade_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/mobilebert_and_cascade_summary.csv) / [wrasc_ablation_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/wrasc_ablation_summary.csv) | 全部结构化实测原始数据 |
| **源码补丁与脚本** | [regor_wrasc.patch](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/regor_wrasc.patch) / [run_mvp_async_all.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/run_mvp_async_all.py) / [gen_edge_transformers.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/gen_edge_transformers.py) / [mobilebert_et.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/models/mobilebert_et.py) / [mobilebert_layout_cascade_exp.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/models/mobilebert_layout_cascade_exp.py) | 全部可一键复现的补丁与模型脚本 |
| **高清图表** | [figures/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/figures/) | 5 张 300-DPI 论文配图 |
