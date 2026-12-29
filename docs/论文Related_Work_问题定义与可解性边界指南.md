# 边缘端 NPU Transformer 编译优化：问题可解性边界、Related Work 谱系与问题定义模板

> **编写目的**：回答两个最核心的科研立项问题——① **面对硬件差异与算子断开，怎么判断哪些是“编译器可解的抽象鸿沟”、哪些是“硬件物理死局”？** ② **学术界顶会（SOSP / OSDI / PLDI / TCAD / TC / MLSys）如何定义和解决这类问题，我们的论文该怎么写出通用、立得住的问题定义与 Related Work？**

---

## 一、科研核心判断：面对“MAC 与 AO 断开”，怎么界定“可解”还是“真不可解”？

做编译器系统研究，最怕两件事：一是把“硬件物理极限”当成编译问题去硬撞南墙；二是把“表面断开、其实可重写”的编译断层误判成“硬件不行”。

学术界通常把性能瓶颈按**可解性**划分为 **3 个清晰层级**：

### 第 1 层：伪不可解（False Irreducibility —— 编译器图优化的主战场，**100% 可解**）
表面上看模型里 MAC 算子和 AO/非矩阵算子是断开的，但其实只是**前端表示形式或维度排布不好**，编译器在不改变数学等价性的前提下完全能解决：
1. **代数折叠消除（Algebraic Elimination）**：
   - *案例*：MobileBERT 的 `Linear(x) → Mul(w) → Add(b)`（`NoNorm`），或 Attention 里的 `Q_proj(x) × (1/√d)`。表面看 `MAC` 后面断开了 `Mul → INT32 Rescale → Add`，但在浮点代数域它们完全等价于同一个 `Linear'`；只要在**量化截断发生之前**把 `w, b` 或 `1/√d` 吸收进前置矩阵权重，后面的断开算子直接“蒸发”。
2. **算子交换重排（Commutative Reordering）**：
   - *案例*：`Conv2D/MatMul → Reshape/Transpose → Activation/Rescale`。表面上看中间隔着布局变换导致无法融合，但对逐元素算子而言，它与 `Reshape/Transpose` 满足交换律——把 `Rescale/Activation` 往前搬过 `Transpose` 贴回 `MAC` 尾段，就能重新触发硬件融合（`TASO` / `DNNFusion` 的经典手法）。
3. **等价硬件轴重排（Hardware-Axis Alignment）**：
   - *案例*：MobileBERT 里 1 个 `ReduceMax` 占了 `14.6%` 总周期（利用率 `0.09%`）。它确实**不可能**融进 `MatMul`，但这不代表“不可优化”！因为硬件池化引擎在**空间维（`H×W`）**上的归约吞吐比**通道维（`C`）**高一个数量级；把归约维换到空间维、把独立行放到 `C` 维并行，数学结果不变，耗时直接降一个数量级。同理，2D 序列折叠 `[1,1,S,C] → [1,S/8,8,C]` 也属于这一类。

### 第 2 层：半可解（Memory/Pipeline-Hiding —— 算子本身融不进 MAC，但**代价可以被编译器隐藏**）
有些算子（如 `LayerNorm` 的方差、`Softmax` 的 `exp + sum`、跨层残差 `Add`）在数学上确实不可能融进单个 MAC 指令里。但编译器仍有 **3 招把它从瓶颈打成非瓶颈**：
1. **非 MAC 算子内部抱团融合（Subgraph Fusion / FlashAttention 思想）**：虽然融不进 `Conv/MatMul`，但可以把 `Sub → Exp(LUT) → ReduceSum → Recip → Mul` 串成片上微流水线，避免庞大的 $S \times S$ 中间矩阵反复落盘 DRAM。
2. **存储层级驻留（Eliminate Off-Chip Spill）**：很多“断开算子”慢，根本不是算得慢，而是**搬数据慢**！比如我们在 Deeploy + Siracusa 上实测的 16.8 MB Transformer，`Transpose` 纯计算才 `8.7 万` 周期，却花了 `36.3 万` 周期从 L3 搬激活——把短命激活死锁在片上 L2（`ActL2`）后，算子本身一行没改，整体就快了 **`1.62×～2.12×`**！
3. **异构分工与异步流水重叠（Heterogeneous Offloading & Overlap）**：对 NPU 硬件确实没法高效算的算子（如 Ethos-U65 上的动态 `MatMul` 占 `65.4%`，或 Siracusa 上的 `Softmax`），用代价模型决定由 CPU 核集群执行，并让 **CPU 算非线性算子 与 DMA 预取下一层权重 / NPU 算无关分支** 并行重叠。

### 第 3 层：真不可解（True Hardware Floor —— 硬件物理天花板）
当一个算子同时满足：**① 无代数等价可消；② 已对齐硬件最优并行轴与微块；③ 输入输出全在片上 SRAM 零溢写；④ 算子间无独立分支可重叠**——此时剩下的耗时就是**硬件物理下界（Hardware Lower Bound）**。突破这层下界属于**软硬件协同设计（HW/SW Co-Design）**范畴（例如 Arm 从 Ethos-U65 升级到 U85 新增原生 `MatMul` 硬件）。

> **顶会论文写作心法**：优秀系统论文**从不宣称“消灭所有开销”**，而是先测出“硬件物理下界”，再定量指出**当前主流编译器距离物理下界还有巨大的“编译器可挽回鸿沟（Compiler-Recoverable Gap）”**——这正是我们论文存在的全部合法性！  
> 例如在我们的实测中：Ethos-U85 跑 MobileBERT 时，主力 FFN `Conv2D` 利用率已达 **97.7%**，但整网利用率仅 **23.1%**；Regor 跑 `S=1024` FFN 时权重被重读 **62.3×**——这些都不是第 3 层硬件极限，而是赤裸裸的**第 1 层 + 第 2 层编译器可解鸿沟**！

---

## 二、学术界研究现状与经典论文谱系（Related Work 素材库）

### 2.1 三大核心脉络

#### 脉络 A：硬件感知图重写与算子融合（云端 GPU 主导）
| 代表论文 | 发表会议/期刊 | 核心思想（如何避免写成“零散补丁”） | 面向边缘 NPU Transformer 的局限性 |
|---|---|---|---|
| **TASO** | SOSP 2019 | 自动生成并形式化验证**等价图替换规则库**，结合目标硬件代价模型搜索最优等价图 | 面向云端 GPU FP32/FP16；未考虑 INT8 量化 `Rescale` 不可逆截断与极小片上 SRAM |
| **PET** | SOSP 2021 | 提出**部分等价变换**与自动修正机制，突破严格等价重写的搜索空间上限 | 面向 GPU 张量核，未建模 2D CNN 遗留微块约束（如 `NHCWB16`、Y-striping） |
| **DNNFusion** | PLDI 2021 | 按算子映射关系（1-to-1 / 1-to-N / Reorg）抽象出通用融合分类体系与融合规则 | 聚焦移动端 CPU/GPU，未解决极小 SRAM 下大权重 GEMM 跨层级联的权重重读爆炸 |
| **Unity** | OSDI 2022 | 将**代数图变换**与**并行策略**纳入统一联合搜索空间，打破前后端解耦 | 面向多 GPU 分布式训练，目标为通信开销而非单芯片片上 SRAM/外存访存墙 |
| **Roller / Welder** | OSDI 2022 / 2023 | **最值得借鉴的抽象方法**：把不同硬件统一抽象为**硬件对齐微块（rTile）与多级存储容量**，用统一 `TileGraph` 做跨层级算子融合与切块调度 | 仍以 GPU 共享内存 + SIMT 模型为主；未处理低比特量化 `NullPool` 借壳与 Transformer 权重放大 |
| **Mirage** | OSDI 2025 | 跨 Kernel-Block-Thread 三层联合超优化器，自动发现新融合算子 | 编译搜索开销极大，且假设底层可编程生成任意 GPU 核函数，不适用于固定 ISA 的边缘 NPU |

#### 脉络 B：边缘端 NPU / MCU 异构编译与多级存储调度（直接对标基线）
| 代表论文/系统 | 发表会议/期刊 | 核心贡献 | 我们已通过实验证实的现存痛点 |
|---|---|---|---|
| **Deeploy** | IEEE TCAD 2024 | 面向 PULP 异构 MCU（Siracusa + N-Eureka）的轻量确定性编译器，基于 OR-Tools CP 做显式 L1/L2/L3 DMA 切块 | ① 超 L2 大模型“一刀切”降级 L3，激活被迫刷外存；② `l3DmaHack` 废掉 L3 异步双缓冲；③ 长序列 L3 权重重复搬运 `3.4×~4.5×`；④ 无代价模型卸载小算子负收益 |
| **Stream** | IEEE TC 2025 | 面向多核/空间加速器的细粒度行级层融合与多核调度建模框架 | 沿用 CNN 行融合切碎 Transformer 序列维，导致 MobileBERT 权重复用率崩盘，**EDP 恶化 +33%** |
| **ExecuTorch + Arm Vela/Regor** | MLSys 2026 / Arm 工业界 SOTA | PyTorch 官方端侧栈 + Arm 工业级 C++ NPU 后端，支持 PT2E INT8 量化、TOSA 分区与 Ethos-U65/U85 自动级联调度 | ① 前端漏折 Transformer 仿射归一化，导致 `Rescale` 占 U85 **30.4%**、轴错配 `ReduceMax` 占 **14.6%**；② 默认 `[1,1,S,C]` 布局放弃全部级联；③ 解锁 Y-striping 后贪心级联导致权重重读 **62.3×**、EDP 恶化；④ 存在 `faststorage_allocator.cpp:141` 级联出口激活漏驻留官方 Bug |

#### 脉络 C：LLM Agent 引导的编译自动调优（前沿加分方向）
- **Meta LLM Compiler (2024)** / **Compiler-R1 (NeurIPS)**：用大语言模型与强化学习优化编译器 Pass 排序；
- **Autocomp (2025)** / **NPUEval (2025)** / **AgentCompile (2025–2026)** / **Artisan (2026)**：确立了**“LLM Agent 读懂硬件 Profiling 报告输出高层策略提示 + 确定性编译器安全执行与验证”**的新范式，把昂贵仿真环境下的搜索次数从数千次压缩到个位数。

### 2.2 研究空白（Research Gap 一眼看清）

| 优化维度 | 云端图/融合编译器<br>*(TASO / Welder / Mirage)* | 边缘 MCU/NPU 编译器<br>*(Deeploy / Stream)* | 工业界端侧栈<br>*(ExecuTorch + Regor)* | **本文研究工作** |
|---|:---:|:---:|:---:|:---:|
| **低比特 INT8 量化与固定 ISA 边缘 NPU** | ✗ | ✓ | ✓ | **✓** |
| **硬件能力抽象驱动的前端图/轴规范化** | 部分 *(仅 GPU)* | ✗ | 极少 *(仅 CNN)* | **✓** |
| **权重-激活解耦与权重重用感知分段级联** | ✗ | ✗ *(一刀切 / 权重重读)* | ✗ *(贪心级联重读 62×)* | **✓** |
| **单调性能/EDP 保障（绝不负优化）** | ✗ | ✗ | ✗ | **✓** |
| **跨架构双平台实证（Siracusa + Ethos-U85）** | ✗ | 单架构 | 单架构 | **✓** |

---

## 三、通用问题定义模板（可直接用于论文第 1 章 / 第 3 章）

### 3.1 统一硬件能力描述子 $\mathcal{H}$（把“千差万别的硬件”抽象成通用模型）

为避免编译优化退化为针对特定芯片的特例补丁，本文将任意边缘端异构 NPU 平台统一抽象为一个四元组硬件能力描述子：

$$\mathcal{H} = \Big\langle \mathcal{M},\; \mathbf{A}_{\text{tile}},\; \mathcal{P}_{\text{axis}},\; \mathcal{F}_{\text{cap}} \Big\rangle$$

1. **多级存储容量与带宽特征 $\mathcal{M} = \{(C_\ell, B_\ell, e_\ell)\}_{\ell \in \{\text{L1/SRAM}, \text{L2}, \text{L3/DRAM}\}}$**：决定单层权重与激活能否驻留片上，以及片外搬运的时间/能耗惩罚；
2. **硬件微块对齐与切分粒度 $\mathbf{A}_{\text{tile}} = (H_u, W_u, C_u, \text{StripeAxis})$**：决定张量空间/通道维度如何排布才能避免计算槽位空转并解锁硬件级联；
3. **并行计算与归约偏好轴 $\mathcal{P}_{\text{axis}} = (\text{ParDim}, \text{RedDim})$**：决定归约类算子（如 `ReduceMax / ReduceSum`）应将独立批/行维与归约维分别映射到哪一逻辑轴；
4. **指令集与尾段融合能力集 $\mathcal{F}_{\text{cap}} = (\mathcal{O}_{\text{native}}, \mathcal{O}_{\text{epilogue}}, \text{BitWidthLimits})$**：刻画哪些算子可由 NPU 原生加速、哪些后处理可零开销融进主算子尾段（AO），以及会触发高代价模拟路径（如 32-bit `NullPool` 或 CPU 回退）的边界条件。

**双实验平台实例化对照（证明抽象完全通用）：**

| 描述子维度 | **PULP Siracusa + N-Eureka**（显式软件 DMA 架构） | **Arm Ethos-U85-256**（硬件微块 + 自动级联架构） |
|---|---|---|
| $\mathcal{M}$ | L1 `256 KiB` / L2 `2 MiB` / L3 HyperRAM（窄带宽） | 专用 SRAM `384 KiB` / 片外 DRAM（`11.18 GB/s`） |
| $\mathbf{A}_{\text{tile}}$ | 空间像素并行槽位 $=8$（$S=1$ 时利用率跌至 $1/8$） | 微块 `UBlock=[1,4,8]` / `[2,2,8]`；仅支持 Y 轴（`Height`）级联 |
| $\mathcal{P}_{\text{axis}}$ | 8 核 RISC-V 负责非线性/归约，NPU 负责 1×1 Conv | `C` 轴 32 通道并行，`H×W` 空间轴归约 |
| $\mathcal{F}_{\text{cap}}$ | NPU 仅支持静态权重 1×1/3×3 卷积；动态 `MatMul`/Softmax 必须回退 CPU | 原生支持 `Conv/MatMul`；AO 尾段支持单步 ReLU/LUT，**不支持 32-bit `Mul+Rescale` 融合** |

### 3.2 形式化问题定义（Optimization Formulation）

给定待部署的量化 Transformer 计算图 $G = (V, E)$ 与目标边缘异构 NPU 硬件能力描述子 $\mathcal{H}$，本文研究**联合图规范化与权重重用感知存储调度优化问题**：

$$\min_{\;\mathcal{T},\; \Pi,\; \mathcal{S}\;} \; \mathcal{J}\big(G', \Pi, \mathcal{S} \mid \mathcal{H}\big) \in \big\{\text{Latency},\; \text{EDP}\big\}, \qquad G' = \mathcal{T}(G, \mathcal{H})$$

满足如下三类硬约束：
1. **数值与语义等价约束**：对任意合法输入 $x$，经图规范化变换 $\mathcal{T}$ 后的计算图 $G'$ 与原图 $G$ 在浮点/定点语义上严格等价（量化验证误差 `Errors = 0`）；
2. **片上多级存储容量约束**：在任意调度时间步 $t$，驻留在片上第 $\ell$ 级存储中的非本地活跃张量、滚动激活缓冲区与常驻权重缓冲总和不得超过容量上限 $C_\ell$；
3. **单调不退化约束（Monotonic Safety）**：对于任意分段级联决策 $\Pi_k$，仅当其省去的片外激活访存严格大于新增片外权重重读代价（$\Delta D_{\text{act}}(\Pi_k) > \Delta D_{\text{weight}}(\Pi_k)$）时方才准入，否则回退逐层最优基线。

---

## 四、推荐的论文整体系统架构图与篇幅分配

```mermaid
flowchart TD
    In["量化 Transformer 计算图 G"] --> S1
    H["统一边缘 NPU 硬件能力描述子 H<br/>(存储容量 M / 微块对齐 A_tile / 并行轴 P_axis / 融合边界 F_cap)"] --> S1
    H --> S2

    subgraph S1["第 3 章（约 35% 篇幅）：面向硬件约束 H 的前端图与布局规范化"]
        P1["量化前仿射/重缩放折叠<br/>(由 F_cap 驱动：防 32-bit NullPool 断层)"]
        P2["维度与归约轴对齐变换<br/>(由 A_tile, P_axis 驱动：2D 序列折叠 W=8 + 归约轴向量化)"]
        P1 --> P2
    end

    S1 --> S2

    subgraph S2["第 4 章（约 65% 篇幅，核心主干）：权重重用感知的多级存储与级联调度"]
        M1["权重-激活生命周期解耦<br/>(Siracusa: 短命激活锁 L2 + 真异步 L3 双缓冲)"]
        M2["权重重用感知分段级联 WRASC<br/>(Ethos-U85: 瓶颈短段切分 + 边界 SRAM 驻留 + 单调回退闸门)"]
    end

    S2 --> Out["高效异构指令流 / C 代码<br/>(低延迟 + 低 DRAM 流量 + 低 EDP + 零精度损失)"]
```

### 一句话定心丸
- **你不需要纠结“是不是只能改某颗芯片的特例”**：用 **$\mathcal{H}$ 硬件能力描述子**把“图规范化”和“存储级联调度”统一到同一套形式化问题下；
- **论文绝对主轴放在你最扎实、最通用、且已拿下双平台实测数据的第 4 章（存储与调度：Deeploy `1.62×~2.12×` + Regor WRASC `1.35×~4.45×` / EDP `-19%~-32%`）**；
- **第 3 章的前端图规范化**作为“打通前后端抽象鸿沟、为后端调度铺路”的前置章节（2D 序列折叠已经跑出实测数据，后续只需再补上 `NoNorm` 折叠 / `ReduceMax` 轴对齐的轻量实测，整篇论文就完美闭环！）。
