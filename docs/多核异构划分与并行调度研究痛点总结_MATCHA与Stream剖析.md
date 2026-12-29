# 面向边缘端异构 NPU 的多核划分与并行调度研究痛点总结（MATCHA 与 Stream 深度剖析）

> **文档定位**：面向毕业论文《面向边缘端 NPU 的 Transformer 模型异构编译优化方法研究》第 1 章（研究背景与痛点动机）与第 2 章（相关工作与问题剖析），基于对 **MATCHA (DAC 2026)** 与 **Stream (IEEE TC 2025 及最新稳态 MILP 主干)** 的源码级拆解与实测验证，系统提炼当前边缘端多核异构划分与并行调度中的核心研究痛点。  
> **配套实验数据与论文配图索引**：
> - MATCHA / Carfield 汇总报告与数据：[EXPERIMENT_SUMMARY.md](file:///home/zj/Apps/Da_thesis/experiments/EXPERIMENT_SUMMARY.md)、[summary.csv](file:///home/zj/Apps/Da_thesis/experiments/summary.csv)、[summary.json](file:///home/zj/Apps/Da_thesis/experiments/summary.json)
> - MATCHA Motivation 矢量图：[fig1_speed_ratio_mismatch.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig1_speed_ratio_mismatch.pdf)、[fig2_e2e_breakdown.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig2_e2e_breakdown.pdf)、[fig3_load_imbalance_overlap.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig3_load_imbalance_overlap.pdf)
> - Questa RTL vs. GVSoC 单层硬件标定：[MATCHA_REPRO_REPORT.md](file:///home/zj/Apps/Da_thesis/experiments/previous_repro/MATCHA_REPRO_REPORT.md)
> - Stream MobileBERT 多核融合与 SRAM 容量扫描：[results.json](file:///home/zj/Apps/Da_thesis/experiments/stream_mobilebert/results.json)、[sram_sweep_results.json](file:///home/zj/Apps/Da_thesis/experiments/stream_mobilebert/sram_sweep/sram_sweep_results.json)

---

## 一、总体视角：边缘异构多核调度的两条典型路线与共同盲区

随着边缘 AI SoC 从单核加速走向**多核异构架构**（如 Carfield 集成 Host RV64 + 8 核 PULP Cluster + 2 核 Spatz RVV Cluster + 1 MiB 共享 L2；以及各类多核空间阵列 NPU），如何把 DNN/Transformer 有效切分并并行调度到多核异构硬件上，学术界形成了两条最具代表性的技术路线：

| 对比维度 | **MATCHA** *(PoliTo & ETH, DAC 2026)* | **Stream** *(KU Leuven, IEEE TC 2025 / 最新主干)* | **边缘端 Transformer 部署暴露的共同盲区** |
| :--- | :--- | :--- | :--- |
| **系统定位** | 端到端异构编译器（TVM Relay + ZigZag + OR-Tools CP-SAT → 真实多 ISA 镜像） | 解析型 DSE 与稳态约束规划框架（ONNX/Affine IR + ZigZag + WACO/MILP） | 端到端可落地编译器缺乏全局代价闭环；高级 DSE 调度器难以覆盖异构 Host/多 ISA 裸机开销 |
| **核心并发范式** | **横向层内切分并发**（单层按 `H / K / B` 拆分给 PULP 与 Spatz 异步并行） | **纵向跨层深度融合 + 稳态多核并行**（按 `OY / K / Head` 切分 CT 并流水线化） | 未针对 Transformer 的“**Attention 激活主导 + FFN 大权重主导**”做混合粒度决策 |
| **硬件代价建模** | Stage 1 用**全局硬编码标量 `device_speeds`** 粗估，Stage 3 才由 ZigZag 算真实延迟（**单向开环无反馈**） | 通过 `CoreCostLUT` 把单核成本带入稳态 MILP，并建 11 类硬件约束（内存/路由/DMA/重叠） | 面对异构核上跨算子 `3×` 以上加速比波动或极小片上 SRAM 时，均出现严重性能退化 |
| **切分与访存代价** | 在 Relay IR 显式插 `strided_slice / concatenate`，带来高额 Host 拷贝税与同步空隙 | 仿射下标视图表达（无显式 `concat`），但小 SRAM 下全块深度融合引发权重反复重读 | 缺乏**单调性能保障**：并行/融合在多个典型边缘场景下**反而慢于最强单核或逐层基线** |

> **一句话核心矛盾**：  
> **MATCHA** 解决了“跨异构核横向并行的端到端编译”，但受困于**开环失配、显式 `slice/concat` Host 税、微架构对齐盲区与串行 DMA**，导致实测双核并行甚至跑不过单核 Spatz；  
> **Stream** 解决了“跨层融合与稳态多核联合建模”，但在边缘端极小片上 SRAM（`≤ 1 MiB`）部署大权重 Transformer 时遭遇陡峭的**容量悬崖**，盲目全块融合反而导致延迟恶化 `+70%` 乃至 `INFEASIBLE`。

---

## 二、MATCHA 多核划分与并行调度的四大核心痛点（Carfield HSoC 实证）

我们在 **Carfield HSoC**（Host CVA6 + 8 核 PULP Cluster + 2 核 Spatz RVV Cluster + 1 MiB L2 SPM）上完整复现了 MATCHA 编译器，并通过 **Questa RTL 单层实测**对 GVSoC (`carfield_matcha`) 进行了硬件标定：**RTL / GVSoC 周期比在 PULP 上为 `1.98×`，在 Spatz 上为 `1.97×`**（且全网 DS-CNN `1.78×`、MobileNet `1.93×` 与论文 FPGA Table 2 高度自洽），证明 GVSoC 上的相对加速比与负载比例高度保真。基于此，单设备对照（`PULP-only` / `Spatz-only`）与并行对照（默认 `8:8` / 全局校准 `8:13`）暴露了 MATCHA 的 4 个本质痛点：

### 痛点 1：开环单向流水线 + 全局标量速度假设，导致严重负载失衡与“伪并行”退化

**源码级根因**：MATCHA 的两阶段 CP 求解是**完全开环、无反馈的**：
1. Stage 1（`match/matcha/transform.py` + `graph.py`）仅凭全局硬编码数组 `device_speeds` 按线性公式 `duration = chunks * ops / device_speeds[dev]` 决定切分比例，并立即由 `NodeSplitter` 改写 Relay IR 锁死分片大小；
2. Stage 3（`match/codegen/codegen.py`）才调用 ZigZag 算出每个分片的真实硬件周期 `schedule.latency`；
3. Stage 4（`match/matcha/runtime.py`）以 `tiling=False` 二次调用 `optimize()`，**只能重排起止时间与 L2 地址，无法回退修正切分比例**。

**定量实测证据（对应论文图 [fig1_speed_ratio_mismatch.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig1_speed_ratio_mismatch.pdf) 与 [fig3_load_imbalance_overlap.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig3_load_imbalance_overlap.pdf)）**：

| 模型（FP16） | `PULP-only` 纯算 | `Spatz-only` 纯算 | **真实 `PULP / Spatz` 比值** | 理论并行纯算上限 | 理论端到端上限（0 Gap） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AutoEncoder**（中小 Dense） | `242,820` | `149,670` | **`1.62×`** | `92,596` | `129,036` |
| **DS-CNN**（DW/PW Conv2D） | `2,723,900` | `1,110,150` | **`2.45×`** | `788,706` | `1,741,306` |
| **Transformer**（大 Dense/FFN） | `1,695,230` | `340,410` | **`4.98×`** | `283,485` | `2,493,405` |

- **全局标量彻底失效**：同一芯片上，Spatz 相对 PULP 的真实速度比随算子形态与维度在 **`1.62× → 2.45× → 4.98×`** 之间剧烈波动（跨度超 **3 倍**）。
- **木桶效应导致并行反不如单核**：
  - **AutoEncoder**：`Spatz-only` 仅 **`210,190`** 周期，而默认 `8:8` 对半分需要 `252,790` 周期（**反而慢了 `+20.3%`**），因为 PULP 仅算一半就花了 `160,250` 周期（比 Spatz 单核跑完整网 `149,670` 还慢！）。即便按 AutoEncoder 实测比例手动将全局参数校准为 `8:13` (`1:1.62`)，端到端仍需 **`229,530`** 周期，**依然比 `Spatz-only` 慢 `+9.2%`**，仅达到理论并行上限（`129,036` / 含基线空隙 `153,156`）的 **`56%～67%`**。
  - **DS-CNN**：把 AutoEncoder 校准出的 `8:13` 套用到 DS-CNN 上，端到端周期反而从 `3,495,960` **恶化至 `3,545,080`（`+1.4%`）**；且 `Spatz-only` 因缺乏 Depthwise Conv2D pattern 回退 Host 暴涨至 `10.12M`。
  - **Transformer**：无论 `8:8`（`3.10M`）还是 `8:13`（`2.92M`），Spatz 均提前算完并有超过 **72%** 的时间空等 PULP（`210k` vs `752k`），端到端分别比 `Spatz-only`（`2.52M`）慢 **`+22.9%`** 和 **`+15.6%`**。

---

### 痛点 2：图级显式 `slice / concat` 引发高额 Host 搬运税与同步碎片化

**源码级根因**：MATCHA 依托纯函数式 TVM Relay IR 进行算子切分（`match/matcha/splitter.py`），无法表达“让两个加速器按地址偏移原位写入同一块输出缓冲区（view-based zero-copy）”，只能显式插入 `relay.strided_slice` 和 `relay.concatenate`。虽然权重切片可被 `FoldConstant()` 在编译期消除，但**激活切片与输出拼接全部落回单核 Host CVA6 的 TVM fallback C 代码**，同时任务节点数近乎翻倍，大幅拉高邮箱派发与双核汇聚等待空隙（Gap）。

**定量实测证据（对应论文图 [fig2_e2e_breakdown.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig2_e2e_breakdown.pdf)）**：

| 模型 | 配置 | 总周期 | Host (`Dev 0`) | 调度/同步空隙 (Gap) | 节点数 | 额外纯开销增量（相对单核基线） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **AutoEncoder** | `Spatz-only` | **`210,190`** | `36,440` | `24,080` | 37 | 基准 |
| **AutoEncoder** | `Parallel 8:8` | `252,790` | **`48,400` (`+32.8%`)** | **`43,060` (`+78.8%`)** | 57 | **`+30,940` 周期**（占总时间 `12.2%`） |
| **AutoEncoder** | `Parallel 8:13` | `229,530` | **`47,570` (`+30.5%`)** | **`40,480` (`+68.1%`)** | 55 | **`+27,530` 周期**（完全吞噬加速收益） |
| **DS-CNN** | `PULP-only` | `3,686,300` | `952,600` | `9,800` | 23 | 基准 |
| **DS-CNN** | `Parallel 8:8` | `3,495,960` | **`1,416,730` (`+48.7%`)** | **`21,650` (`+120.9%`)** | 41 | **`+475,980` 周期**（纯增 `~13.6%` 开销） |
| **Transformer** | `PULP-only` | `3,738,170` | `2,209,920` | `14,480` | 31 | 基准 |
| **Transformer** | `Parallel 8:8` | `3,103,790` | **`2,324,190` (`+5.2%`)** | **`21,620` (`+49.3%`)** | 41 | **`+121,410` 周期** |

---

### 痛点 3：切分求解缺乏底层微架构对齐约束与片上内存容量前置感知

1. **硬件对齐约束缺失导致静默数值错误或死锁**：Stage 1 CP 仅按抽象整数分配 `chunks`，未将底层内核的微架构合法性约束（如 `spatz_fp16_gemm.c` 要求 `dim_k` 为偶数及 4/16 向量宽度对齐）编码进求解域：
   - `AutoEncoder 8:8` 瓶颈层切出偶数 `4/8` 给 Spatz，输出与基线 **`640/640` 逐比特一致（`max_diff = 0.0000`）**；
   - `AutoEncoder 8:13` 同一层切出**奇数 `5/8`** 给 Spatz，立刻触发非对齐访存偏移，**`max_diff` 骤增至 `6.9375`**（仅 `3/640` 比特一致）；
   - 同类未对齐分片还导致 `DS-CNN` 末层 `64×6` Spatz 分片偏移（Label 误判 `8` vs `11`）以及 `ResNet-8 8:13` 在 GVSoC 仿真中挂起。
2. **Stage 1 跳过内存容量约束导致切分后超 L2 不可部署**：为防止 Stage 1 CP-SAT 超时，必须关闭 Stage 1 的 2D 内存装箱（`optimize_space=False`），结果 `MobileNet` 并行切分后引入的中间分片张量使静态+堆占用暴涨至 **`1.5 MiB`**，直接超出 Carfield 物理 **`1 MiB` L2 SPM** 上限，无法落地执行（迫使退回 `0%` 加速）。

---

### 痛点 4：Host 串行墙（Amdahl 瓶颈）与串行 DMA / 无总线争用建模

1. **高占比非加速算子锁死端到端天花板**：在 Carfield Transformer Encoder 实验中，由于 `nn.batch_matmul` 在 ZigZag 中缺少合法 loop ordering 而与 `LayerNorm / Softmax` 一同回退 Host，Host 串行耗时高达 **`2.21M` 周期**（占 `Spatz-only` 总耗时的 **`87.5%`**），即便双核加速器无限快，理论端到端上限（`2.49M`）相比 `Spatz-only`（`2.52M`）也仅剩 `1.2%` 空间。
2. **DMA 串行化与无互连争用建模**：MATCHA Stage 2 CP 对所有 L2↔L3 搬运强制 `add_no_overlap` 串行且禁止与计算重叠，也未建模 PULP 与 Spatz 并发访问共享 L2/AXI 总线时的真实带宽争用，导致多核调度方案与真实硬件行为存在系统性偏差。

---

## 三、Stream 多核层融合与稳态调度的核心痛点（MobileBERT 容量悬崖实证）

相较于 MATCHA，**Stream (IEEE TC 2025 及最新重构主干)** 采用仿射迭代空间（`xDSL AffineMap`）、通信/内存感知分析（COALA）与稳态 MILP 联合优化（WACO / `AllocationModel`），避免了显式 `slice/concat` 和开环失配。但当其面对**边缘端小 SRAM 上的 Transformer** 时，暴露出另一组截然不同却同样致命的痛点：

### 痛点 5：面向 CNN 的全块层融合在边缘端小 SRAM 上遭遇“容量悬崖”与权重重用崩盘

**物理机理**：
- **CNN 场景（激活主导 + 局部依赖）**：卷积核权重仅几 KB，连续多层权重可常驻片上 SRAM；按输出行 `OY` 切碎融合既保住了行内 `OX` 次权重复用，又消灭了庞大的中间特征图片外写回，因此 EDP 最高优化 `2.2×`。
- **Transformer 场景（大权重 GEMM 主导 + Attention 全局依赖）**：Q/K/V/O 投影与 FFN（`D→4D→D`）权重庞大，按序列维 `S` 切碎为条带高度 $b$ 进行深度优先融合后，若片上 SRAM 装不下多层权重，每次切换层都必须驱逐并重读权重——**权重复用率从 $S$ 暴跌至 $b$，片外权重搬运量放大 $S/b$ 倍**，导致 IEEE TC 2025 论文中 MobileBERT 开启行融合后 **EDP 反而恶化 `+33%`**。

**本地 Stream 实测容量悬崖证据**（4 核 `tpu_like_quad_core` + SIMD + 片外 DRAM，`ORTOOLS_GSCIP` 稳态 MILP，数据见 [sram_sweep_results.json](file:///home/zj/Apps/Da_thesis/experiments/stream_mobilebert/sram_sweep/sram_sweep_results.json)）：

#### (1) `mobilebert_d128_ff512`（`seq=128, heads=4, d_model=128, d_ff=512`，总权重 `~384 KB`）

| 每核片上 SRAM（4 核总计） | Layer-Fused 周期 | Layer-by-Layer 周期 | **LBL / Fused 加速比** | 物理状态 |
| :--- | :---: | :---: | :---: | :--- |
| `2048 KB`（`8 MB`） | `77,649` | `250,648` | **`3.23×`** | 权重全常驻片上，融合大幅消除激活访存 |
| `256 KB`（`1 MB`） | `77,649` | `250,648` | **`3.23×`** | 1 MB 仍足够容纳 384 KB 权重与中间缓冲 |
| **`128 KB`（`512 KB`）** | **`242,806`** *(暴涨 `3.13×`)* | `250,648` | **`1.03×`** | **容量拐点**：权重+缓冲溢出，融合收益瞬间归零 |
| `64 KB`（`256 KB`） | `280,192` | `300,960` | **`1.07×`** | 严重受限于片外换入换出 |

#### (2) `mobilebert_d512_ff2048`（`seq=128, heads=8, d_model=512, d_ff=2048`，总权重 `~6.0 MB`）

| 每核片上 SRAM（4 核总计） | Layer-Fused 周期 | Layer-by-Layer 周期 | **LBL / Fused 加速比** | 物理状态 |
| :--- | :---: | :---: | :---: | :--- |
| `2048 KB`（`8 MB`） | `857,480` | `1,458,857` | **`1.70×`** | 云端大 SRAM 勉强兜住 ~6 MB 权重，融合仍占优 |
| `512 KB`（`2 MB`） | `1,366,106` | `1,460,905` | **`1.07×`** | 权重装不下，融合收益几乎消失 |
| **`256 KB`（`1 MB`，典型边缘 NPU 尺度）** | **`2,554,908`** | **`1,503,993`** | **`0.59×`（倒退 `+69.9%`！）** | **彻底反转**：全块融合比逐层执行**慢了 `1.70×`**！ |
| **`128 KB`（`512 KB`）** | **`INFEASIBLE`** | **`2,655,994`** | **直接无可行解** | 全块融合无法满足边缘内存约束，仅逐层可运行 |

> **关键洞察**：大 SRAM（`8 MB`）上的融合红利（`1.70×～3.23×`）具有极强的欺骗性；一旦进入真实边缘 NPU 的 **`512 KB～1 MiB` 物理区间**，不区分权重/激活主导特征的全块融合会撞上陡峭的**容量悬崖**——要么因权重抖动慢 `+70%`，要么直接无可行解。

---

### 痛点 6：Attention 全局同步墙与“DSE 稳态模型 → 真实异构编译器”的落地断层

1. **Attention 全局依赖阻断常规融合**：标准 Softmax 需要整行 $S$ 维全局 `max / sum` 归约，打断跨层深度优先流水线；尽管新版 Stream 已开始通过拆解 Softmax 与引入 `MatmulSoftmax`（Online Softmax 融合思想）尝试破局，但如何与前后大权重投影/FFN 在小 SRAM 下协同切分，尚缺乏自适应的**“融合组边界自动决策”**机制。
2. **稳态假设与端到端异构裸机落地的鸿沟**：Stream 定位为 DSE 建模框架（核心产出为周期/能耗估算或特定 AIE 阵列 MLIR），其 WACO 稳态提取强依赖规则同构的重复迭代子图，难以直接覆盖边缘异构 HSoC 中**多 ISA 协同（RV64 Host + PULP + RVV）、非对称算子支持集（如 Spatz 缺 DW-Conv）及真实邮箱/中断派发与内存对齐开销**。

---

## 四、凝练：可直接用于毕业论文的四大核心研究痛点与破局方向

综合 MATCHA（端到端横向并发）与 Stream（纵向跨层融合）的理论剖析与实测证据，本论文将边缘端异构多核 NPU 部署 Transformer 时的多核划分与并行调度痛点归纳为以下 **4 个递进的科学问题**，并给出对应的研究破局点：

| 痛点编号 | 凝练痛点（可直接写入论文 1.2 节） | 支撑实测铁证 | 对应论文研究破局思路 |
| :--- | :--- | :--- | :--- |
| **P1：异构算子级性能失配与开环切分失衡** | 现有异构编译器采用全局静态速度标量与开环切分，无视同一硬件上不同算子/形态高达数倍的异构性能差异，引发木桶效应，甚至使双核并行劣于最强单核 | Carfield 上 `PULP/Spatz` 跨模型变化 **`1.62×→2.45×→4.98×`**；AutoEncoder 并行（`253k / 230k`）均慢于 `Spatz-only`（`210k`）；Transformer 中 Spatz 空等 **`72%`** | **闭环/算子级代价感知切分**：用单核真实延迟表（ZigZag / 硬件标定模型）替代全局标量，将核内映射延迟反馈进跨核切分求解，实现逐层动态负载均衡 |
| **P2：图级显式切分的 Host 搬运税与硬件对齐盲区** | 基于函数式 IR 插入 `slice/concat` 造成巨额 Host 拷贝与同步碎片，且切分器未编码底层向量宽度/对齐约束，导致高开销与静默精度失效 | AutoEncoder Host 耗时 **`+32.8%`**、Gap **`+78.8%`**（合计 `+30.9k`）；DS-CNN Host **`+48.7%`**；`8:13` 奇数分片使误差从 `0.0` 暴增至 **`6.94`** | **View-based Zero-copy 切分 + 硬件合法域前置**：通过基址偏移原位写入消除运行时 `concat`，并将 SIMD/RVV 向量对齐与最小块约束前置编码进划分优化器 |
| **P3：极小 SRAM 下的全块融合“容量悬崖”** | 照搬面向 CNN 的全块层融合会毁掉 Transformer 大权重 GEMM 的权重复用，在边缘端 `≤1 MiB` SRAM 下出现严重性能倒退甚至无解 | Stream 实测 `mobilebert_d512_ff2048` 在 `1 MB` SRAM 下全块融合比逐层**慢 `+69.9%`（`0.59×`）**，在 `512 KB` 下直接 **`INFEASIBLE`** | **容量与权重重用感知的选择性混合融合**：Attention 采用分块 Online Softmax 融合锁住 $S\times S$ 激活，大权重 FFN/投影在容量不足时自动切回高权重复用的跨核并行 |
| **P4：Host 串行墙与缺乏单调性能保障的全局调度** | 非矩阵辅助算子回退 Host（Amdahl 瓶颈）、串行 DMA 假设与缺乏片上共享带宽争用建模，使调度方案脱离真实硬件上限，且无法保证多核优化严格不负优化 | Transformer Host 占 **`87.5%`**；MobileNet 并行超 `1 MiB` L2；AutoEncoder 并行仅达理论调和上限的 **`56%～67%`** | **通信/访存重叠感知的联合调度与单调保障**：融合带宽争用与异步 DMA 重叠建模，以单核最强配置与理论 Roofline 为下界约束，确保任何模型均获得单调正向收益 |

---

## 五、论文可直接引用的核心数据与图表速查

1. **异构加速比错配图（支撑 P1）**：[fig1_speed_ratio_mismatch.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig1_speed_ratio_mismatch.pdf)（[PNG](file:///home/zj/Apps/Da_thesis/experiments/figures/fig1_speed_ratio_mismatch.png)）
2. **端到端周期拆解与理论 Roofline 对比图（支撑 P1、P2、P4）**：[fig2_e2e_breakdown.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig2_e2e_breakdown.pdf)（[PNG](file:///home/zj/Apps/Da_thesis/experiments/figures/fig2_e2e_breakdown.png)）
3. **双核负载不均衡与 Spatz 空等比例图（支撑 P1）**：[fig3_load_imbalance_overlap.pdf](file:///home/zj/Apps/Da_thesis/experiments/figures/fig3_load_imbalance_overlap.pdf)（[PNG](file:///home/zj/Apps/Da_thesis/experiments/figures/fig3_load_imbalance_overlap.png)）
4. **结构化原始数据表**：
   - Carfield / MATCHA 全量数据：[summary.csv](file:///home/zj/Apps/Da_thesis/experiments/summary.csv) / [summary.json](file:///home/zj/Apps/Da_thesis/experiments/summary.json)
   - Stream MobileBERT 多核融合与 SRAM 容量扫描数据：[results.json](file:///home/zj/Apps/Da_thesis/experiments/stream_mobilebert/results.json) / [sram_sweep_results.json](file:///home/zj/Apps/Da_thesis/experiments/stream_mobilebert/sram_sweep/sram_sweep_results.json)
