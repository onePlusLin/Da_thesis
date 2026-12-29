# 权重重用感知的边缘 NPU 级联调度优化方法（Weight-Reuse-Aware Cascading）

> **对应论文题目**：《面向边缘端 NPU 的 Transformer 模型异构编译优化方法研究》  
> **关联实验归档**：[experiments_deeploy_ethosu/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/README.md)  
> **目标编译器源码**：Arm Vela / Regor C++ 后端（[cascade_builder.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp)、[scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp)）

---

## 1. 研究动机与痛点实证（为什么现有 SOTA 在 Transformer 上失效？）

边缘端 NPU（如 Arm Ethos-U65/U85、PULP Siracusa + N-Eureka）普遍面临**片上 SRAM 极小（128～384 KiB）、片外 DRAM/HyperRAM 带宽受限且访存能耗高**的物理瓶颈。传统面向 CNN 的编译器依赖**算子级联 / 行级层融合（Operator Cascading / Row-wise Layer Fusion）**，将多层特征图切成条带（Stripe）在片上滚动缓冲（Rolling Buffer）中流式传递，从而消除中间激活的片外读写。

然而，将 CNN 的级联调度直接用于 Transformer（如 MobileBERT、ViT、Llama FFN）时，**学术界与工业界 SOTA 双双遭遇严重的“负优化”陷阱**：

### 1.1 物理根因：CNN 与 Transformer 的访存账本反转

1. **大权重 GEMM 切碎导致“权重复用率”崩盘**：
   - **CNN 浅层卷积**：激活极大（数百 KB～数 MB）、卷积核极小（几 KB）。即使每次只算 $b$ 行，多层权重也能全部常驻片上 SRAM，且单行内还可沿宽度方向复用数十次。
   - **Transformer Linear / FFN**：权重极大（单层数十～数百 KB）、中间激活相对较小。逐层执行（Layer-by-Layer）时，每层权重从片外 DRAM 仅读取 **1 次**，即可一口气复用于全部 $S$ 个 Token（权重复用率 $= S$）。一旦按长度为 $b \ll S$ 的条带做深度跨层级联，多层权重无法同时驻留片上 SRAM，被迫在每算完 $b$ 个 Token 后踢出并在下一轮重读——**权重复用率从 $S$ 暴跌至 $b$，片外权重流量暴涨 $K = \lceil S/b \rceil$ 倍**。
2. **Self-Attention 的“全局同步墙”截断流式流水**：
   - $Q K^\top \to \text{Softmax} \to \cdot V$ 在序列维具有全局数据依赖（第 1 个 Token 的注意力分数也依赖全部 $S$ 个 Key 与整行归约），天然阻断跨 Attention 的传统行级深度优先融合。

### 1.2 学术界与工业界双重 SOTA 实证数据

- **学术界 SOTA（Stream, IEEE TC 2025）**：对 MobileBERT 施用跨层行融合后，延迟几乎无收益，但因密集矩阵乘权重反复重读导致能耗暴涨，**EDP 反而恶化 33%**。
- **工业界 SOTA（Arm ExecuTorch + Vela/Regor, Ethos-U85-256, `Dedicated_Sram_384KB`）**：
  1. **默认布局 (`[1, H=1, W=S, C]`) 被动放弃全部级联**：在 [MobileBERT-1L (`S=128`)](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_1L_S128_u85.log) 上，由于 Regor 仅支持 Y 轴（`Height`）切分级联，全图 53 个算子均为 `Assigned Cascade = 0`。虽然靠权重双缓冲保住了权重零重读（`Weight DRAM = 0.86 MB`，放大系数 $\alpha_W = 1.02\times$），但产生 `2.14 MB` 激活溢写 DRAM，且 `Rescale + ReduceMax` 占去 45.0% 周期，整体 MAC 利用率仅 **23.1%**。
  2. **解锁 Y 轴级联 (`[1, H=S, W=1, C]`) 后直接复现权重重读灾难**：对**同一份** 4×FFN 模型（`128→512→128` × 4，`S=1024`，权重 `0.52 MB`，[out.tosa](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_H1024_perf/out.tosa)）进行严格同模型 A/B 对照（仅切换 `--disable-cascading`）：

| 方案（同一份 `ffn_H1024.tosa`, `Ethos-U85-256`, `384 KiB` SRAM） | 级联状态 | 核心 7 层 FFN 周期 | 全模型总周期 | Peak SRAM | Weight DRAM ($\alpha_W$) | Activation DRAM | Total DRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **Regor 默认开启级联** ([cmp_casc_on.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/cmp_casc_on.log)) | `Cascade 1→7`（7 层全串，86 个 `b=12` 条带） | `11,397,520` | `52,489,555` | `242.0 KiB` | **`32.39 MB` (`62.3×`)** | `131.12 MB` | `165.09 MB` |
| **Regor 禁止级联** (`--disable-cascading`, [cmp_casc_off.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/cmp_casc_off.log)) | `Cascades: 0`（逐层执行） | **`9,781,864`（快 16.5%）** | **`50,873,899`** | `262.3 KiB` | **`0.52 MB` (`1.0×`)** | `161.12 MB` | **`161.65 MB`** |
| **理想最优（2 层短级联 + 权重常驻，`b=256`）** | `3 × 2-op 短级联`（`[1→2],[3→4],[5→6]`） | **`~3,700,000`（预期快 ~3×）** | — | `~265 KiB` | **`0.52 MB` (`1.0×`)** | **消除中间 30 MB 溢写** | **`~131.6 MB`** |

> **关键发现**：Regor 的级联调度器卡在了**“7 层贪心全串死（权重重读 62.3×）”**与**“完全不级联（大激活全量溢写 DRAM）”**两个次优极端之间，同时还闲置了 `120+ KiB` 的片上 SRAM。

---

## 2. Regor 源码级根因定位

在本地 Vela / Regor C++ 源码中，导致上述负优化的代码根因非常明确，共有 **3 处结构性缺陷**：

1. **初始级联构建完全“失明”于权重体积（Weight-Blind `minSchedule`）**：
   - 在 [scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp#L103-L127) 中，Regor 先对 `_maxSchedule` 生成了带权重编码的 `optMaxSchedule`，随后在 **第 126 行** 却用**未经权重缓冲规划**的 `minSchedule` 和 `_maxSchedule` 调用 `cascadeBuilder.BuildCascades(minSchedule.get(), _maxSchedule.get(), initialStagingLimit)`。
   - 此时 `minSchedule` 中所有算子的 `refCost->bufferedWeightTensor.AllocatedSize()` **恒为 `0`**！因此 [cascade_builder.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp#L173) 与 [第 269 行](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp#L269) 累加的 `opWeightBuffer` 全是 `0`，只看到滚动激活缓冲很小（46 KiB），便一路贪心把 7 层 FFN 全部串进同一条级联。
2. **纯容量驱动、缺乏“权重重读 vs 激活节省”的净访存代价函数**：
   - 在 [cascade_builder.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp#L287-L305) 的 `if (_spilling)` 分支中，停止条件仅检查 `cascadeSize > peakStagingUsage`（SRAM 是否装得下），**完全没有计算当后序算子分不到权重缓冲（`Weight buffer = None`）时，条带切分引发的 $(K-1)\cdot W_i$ 片外权重重读惩罚**。
3. **子调度搜索只保“最长级联数”，缺少相对于不级联基线的回退闸门**：
   - 在 [scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp#L2073-L2096) 的 `OptimizeSubSchedule` 中，代码注释明确写道 `Long cascades are better in order to reduce IFM/OFM dram bandwidth`，强制锁死 `cascadeSize <= maxCascadeSize` 禁止拆短级联；且在 [OptimizeSchedule](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp#L1809-L1844) 返回前，**从未将级联后的总周期/总 DRAM 与不级联版本（`optMaxSchedule`）做兜底比对**，导致负优化直接穿透到最终指令流。

---

## 3. 优化方法与数学建模

针对上述通用缺陷，提出 **权重重用感知的分段级联与单调代价守护调度方法（Weight-Reuse-Aware Segmented Cascading, WRASC）**。核心思想是：**先保权重复用，再消激活溢写；宁拆短级联，绝不无缓冲重读大权重。**

### 3.1 符号定义

设候选级联子链为算子序列 $C = (o_s, o_{s+1}, \dots, o_e)$，主序列长度（或特征图高度）为 $S$，级联输出条带高度为 $b$（$1 \le b \le S$），条带总数（即整条级联链的迭代次数）为：

$$K(b) = \left\lceil \frac{S}{b} \right\rceil$$

对任意算子 $o_i \in C$：
- $W_i$：算子 $o_i$ 在片外 DRAM 中的编码权重与 Scale 总字节数（即 `npuWeightsTensor->AllocationSizeBytes()`）；
- $A_i^{\text{in}}, A_i^{\text{out}}$：算子 $o_i$ 完整输入、输出激活张量的字节数；
- $R_{i-1 \to i}(b)$：级联段内 $o_{i-1}$ 与 $o_i$ 之间的片上滚动激活缓冲区（Rolling Buffer）字节数，$R_{i-1 \to i}(b) \approx \frac{b}{S} A_i^{\text{in}}$（按硬件微块对齐）；
- $M_{\text{SRAM}}$：片上可用暂存 SRAM 容量上限（如 `384 KiB`）；
- $M_{\text{nl}}(C)$：级联段 $C$ 执行期间并存的非本地活跃张量（如残差分支）峰值 SRAM 占用。

### 3.2 片上 SRAM 权重驻留预算约束（Weight-First SRAM Constraint）

若要让级联段 $C$ 内的算子子集 $P \subseteq C$ 实现**片上权重完全驻留**（即整个级联周期内权重仅从 DRAM 搬入 SRAM **1 次**，条带间零重读），片上 SRAM 占用必须满足：

$$M_{\text{casc}}(C, P, b) = A_s^{\text{in,sram}} + M_{\text{nl}}(C) + \sum_{i=s+1}^{e} R_{i-1 \to i}(b) + \sum_{o_i \in P} W_i \le M_{\text{SRAM}}$$

- 对于 $o_i \in P$（**权重驻留层**）：片外权重读取量为 $1 \cdot W_i$，新增重读代价为 $0$；
- 对于 $o_i \in C \setminus P$（**无缓冲直读层**，`Buffering::None`）：每个条带都必须从 DRAM 重新流式读取一次全部权重，片外权重读取量暴涨为 $K(b) \cdot W_i$，**新增片外权重重读惩罚**为：

$$\Delta D_{\text{weight}}(o_i, b) = \big(K(b) - 1\big) \cdot W_i = \left(\left\lceil \frac{S}{b} \right\rceil - 1\right) W_i$$

### 3.3 级联净片外访存收益与准入判据（Admission Criterion）

将级联段 $C$ 与逐层执行（Uncascaded）对比：

1. **片外激活搬运节省量 $\Delta D_{\text{act}}(C)$**：
   段内每一条内部边 $(o_{i-1} \to o_i)$，若在逐层执行时因 $A_{i-1}^{\text{out}} + A_i^{\text{out}} + W_i^{\text{buf}} > M_{\text{SRAM}}$（或被后续分配器驱逐）而需要落盘 DRAM，则级联将其压缩为片上滚动缓冲 $R_{i-1 \to i}(b)$，省去 **1 次 DRAM 写 + 1 次 DRAM 读**：

   $$\Delta D_{\text{act}}(C) = \sum_{i=s+1}^{e} \mathbb{I}_{\text{spill}}(o_{i-1} \to o_i) \cdot 2 A_i^{\text{in}}$$

2. **片外权重重读总惩罚 $\Delta D_{\text{weight}}(C, P, b)$**：

   $$\Delta D_{\text{weight}}(C, P, b) = \sum_{o_i \in C \setminus P} \left(\left\lceil \frac{S}{b} \right\rceil - 1\right) W_i$$

3. **净片外 DRAM 访存收益 $\Delta D_{\text{net}}$**：

   $$\Delta D_{\text{net}}(C, P, b) = \Delta D_{\text{act}}(C) - \Delta D_{\text{weight}}(C, P, b)$$

**定理 / 核心准入准则**：一个候选级联配置 $(C, P, b)$ 合法，当且仅当同时满足**净访存正收益**与**预期周期正收益**：

$$\begin{cases}
M_{\text{casc}}(C, P, b) \le M_{\text{SRAM}} & \text{（片上容量可行）} \\
\Delta D_{\text{net}}(C, P, b) > 0 & \text{（片外总流量严格下降）} \\
\displaystyle \sum_{o_i \in C} T_{\text{casc}}(o_i, b, P) < \sum_{o_i \in C} T_{\text{uncasc}}(o_i) & \text{（端到端执行周期严格缩短）}
\end{cases}$$

由 $\Delta D_{\text{net}} > 0$ 可直接推导出**针对无缓冲大权重算子 $o_i$ 的最小允许条带高度下界 $b_{\min}$**：

$$\left(\frac{S}{b} - 1\right) W_i < 2 A_i^{\text{in}} \implies b > b_{\min}(o_i) = \frac{S \cdot W_i}{2 A_i^{\text{in}} + W_i}$$

> **直观物理意义**：
> - 对 **CNN 卷积**（$W_i = 9\text{ KB}, A_i^{\text{in}} = 512\text{ KB}$）：$b_{\min} \approx 0.0087 S$，哪怕每次只切 $b=1$ 行也稳赚不赔；
> - 对 **Transformer FFN**（`ffn_H1024` 中 $S=1024, W_2 = 66.8\text{ KB}, A_2^{\text{in}} = 512\text{ KB}$）：单层无缓冲时要求 $b > 62$；一旦像 Regor 默认那样串入 6 层无缓冲权重（$\sum W = 412\text{ KB}$）而只切 $b=12$（$K=86$），$\Delta D_{\text{weight}} = 85 \times 0.41\text{ MB} \approx 34.8\text{ MB} > \Delta D_{\text{act}} = 30.0\text{ MB}$，不等式立刻判定为**负收益并拒绝**！
> - 反之，若在 $o_2$ 处截断为 **2 层短级联** $C_1 = (o_1, o_2)$：两层权重 $W_1 + W_2 = 70.7 + 66.8 = 137.5\text{ KiB}$ 可**全部放入驻留集 $P = \{o_1, o_2\}$**，此时 $\Delta D_{\text{weight}} = 0$，剩余 SRAM 可取大条带 $b = 256$（滚动缓冲 $128\text{ KiB}$，总占用 $265.5\text{ KiB} < 384\text{ KiB}$），直接拿下 $\Delta D_{\text{net}} = +10\text{ MB/对}$（3 对共省 $+30\text{ MB}$）且权重零重读的全局最优解！

### 3.4 三阶段协同优化流程

1. **阶段一：权重优先的短段级联切分（Weight-First Short Cascade Partitioning）**  
   在 `BuildCascades` 向前扩展级联链时，实时读取真实权重大小 $W_i$，优先将 $\sum W_k$ 纳入 SRAM 预算。一旦追加下一层 $o_{\text{next}}$ 会使（权重驻留总和 + 滚动激活缓冲）超出 $M_{\text{SRAM}}$，且驱逐权重后的重读惩罚 $\Delta D_{\text{weight}} \ge \Delta D_{\text{act}}$，**立即在当前层截断并闭合当前短级联**，从 $o_{\text{next}}$ 开启下一段新级联（自动把 7 层长链拆为 3 段 `[1→2]`、`[3→4]`、`[5→6]` 短级联）。
2. **阶段二：放宽子调度条带搜索的“禁止拆段”枷锁（Unconstrained Stripe & Split Search）**  
   在 `OptimizeSubSchedule` 中不再要求 `cascadeSize <= maxCascadeSize`（即不再强迫维持单条最长级联），而是以**最小化子图估算总周期（含权重与特征图 DRAM 搬运周期）**为目标函数搜索最优条带高度 $b^*$。
3. **阶段三：单调性能回退闸门（Monotonic Cost-Model Fallback Gate）**  
   在 `OptimizeSchedule` 合并每个级联子调度前，对比级联子调度的 $\sum \text{perf.opCycles}$ 与不级联基线 `optMaxSchedule` 的对应算子周期和；若无净加速，则原地回退为 `optMaxSchedule`（**理论上保证任何模型、任何序列长度下绝不出现负优化**）。

---

## 4. Regor C++ 源码具体改造指南

以下改动均位于 `/home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/`，无需改动指令生成器和运行时，改完即可通过 `pip install -e /home/zj/Apps/ethos-u-vela --no-build-isolation --no-deps` 在 ExecuTorch `.venv` 中生效验证。

### 4.1 改点一：把真实编码权重信息传入 `BuildCascades`（[scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp#L103-L130)）

**问题**：第 126 行传入的是未编码权重的 `_maxSchedule`，导致 `CascadeBuilder` 拿不到准确的 `npuWeightsTensor` 大小。  
**改法**：把第 103 行已经算好权重编码与双缓冲的 `optMaxSchedule.get()` 作为 `fallbackSchedule` 传给 `BuildCascades`：

```cpp
// 文件: ethosu/regor/compiler/scheduler.cpp (约第 125-128 行)
// 原代码:
// cascadeBuilder.BuildCascades(minSchedule.get(), _maxSchedule.get(), initialStagingLimit);

// 修改为: 传入已包含真实 npuWeightsTensor 编码体积的 optMaxSchedule
cascadeBuilder.BuildCascades(minSchedule.get(), optMaxSchedule.get(), initialStagingLimit);
```

### 4.2 改点二：在 `CascadeBuilder::BuildCascades` 中引入权重驻留预算与重读代价截断（[cascade_builder.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp#L170-L310)）

**问题**：`refCost->bufferedWeightTensor.AllocatedSize()` 在 `minSchedule` 中为 `0`，导致贪心吞并所有层。  
**改法**：从 `fallbackSchedule->Cost(...)`（或算子的 `TensorUsage::Weights` 输入）读取真实编码权重字节数 `fullWeightBytes`；当全驻留装不下时，计算重读惩罚 `(stripes - 1) * unbufferedWeights` 与激活收益 `2 * savedActBytes`：

```cpp
// 文件: ethosu/regor/compiler/cascade_builder.cpp

// 1) 辅助函数：获取算子真实片外权重字节数
static int64_t GetOpWeightBytes(const SchedulerOperation *op, const SchedulerOpInfo *refCost, const SchedulerOpInfo *fbCost)
{
    if ( refCost && refCost->bufferedWeightTensor.AllocatedSize() > 0 )
        return refCost->bufferedWeightTensor.AllocatedSize();
    if ( fbCost && fbCost->npuWeightsTensor )
        return fbCost->npuWeightsTensor->AllocationSizeBytes();
    if ( const auto *wConn = op->TryInput(TensorUsage::Weights) )
        return wConn->tensor->AllocationSizeBytes();
    return 0;
}

// 2) 在起点算子初始化时 (约第 171-180 行):
int64_t pinnedWeightsBytes = GetOpWeightBytes(op, refCost, fallbackCost);
int64_t savedActDramBytes = 0;

// 3) 在 while (true) 尝试追加 currentOp 时 (约第 268-305 行):
auto *currentFbCost = fallbackSchedule->Cost(currentOp);
int64_t curWeightBytes = GetOpWeightBytes(currentOp, refCost, currentFbCost);
int fullH = currentOp->OFM()->shape.Height();
int stripeH = std::max(1, refCost->stripe.Height());
int numStripes = (fullH + stripeH - 1) / stripeH;

if ( _spilling )
{
    // 加入当前层后，若将段内所有层权重都驻留在 SRAM 所需的总空间:
    int64_t rollingOnlySize = ifmStoredSize + cascadeBuffersSize + segmentNonLocalMax;
    int64_t weightPinnedCascadeSize = rollingOnlySize + pinnedWeightsBytes + curWeightBytes;

    // 省下的中间激活片外往返流量 (写 + 读 = 2 * opFullIfmSize)
    int64_t nextSavedActDram = savedActDramBytes + 2LL * int64_t(opFullIfmSize);

    if ( weightPinnedCascadeSize <= peakStagingUsage )
    {
        // 情况 A (最优): 段内所有层的权重 + 滚动激活都能装进 SRAM -> 零权重重读，允许合并！
        pinnedWeightsBytes += curWeightBytes;
        savedActDramBytes = nextSavedActDram;
        opsInBestCascade = opsInCascade;
        bestCascadeSize = int(weightPinnedCascadeSize);
        bestCascadeLocalSize = ifmStoredSize + cascadeBuffersSize + int(pinnedWeightsBytes);
    }
    else
    {
        // 情况 B: 权重装不下 SRAM，若强行继续级联，当前层权重将被迫重读 numStripes 次
        // 保守按可达最大条带高度估算最小条带数 minPossibleStripes:
        int64_t availForRolling = std::max<int64_t>(ifmBufferSize, peakStagingUsage - (ifmStoredSize + segmentNonLocalMax));
        int maxFeasibleStripeH = int(std::min<int64_t>(fullH, std::max<int64_t>(stripeH, (availForRolling * stripeH) / std::max(1, ifmBufferSize))));
        int minPossibleStripes = std::max(2, (fullH + maxFeasibleStripeH - 1) / maxFeasibleStripeH);

        int64_t weightRefetchPenalty = int64_t(minPossibleStripes - 1) * curWeightBytes;
        int64_t singleEdgeActGain = 2LL * int64_t(opFullIfmSize);

        // 核心准入判据: 若新增权重重读代价 >= 省下的激活流量，或连滚动缓冲都超限，立刻截断为短级联！
        if ( (rollingOnlySize > peakStagingUsage) || (weightRefetchPenalty >= singleEdgeActGain) )
        {
            break;
        }
        savedActDramBytes = nextSavedActDram;
        opsInBestCascade = opsInCascade;
        bestCascadeSize = int(rollingOnlySize);
        bestCascadeLocalSize = ifmStoredSize + cascadeBuffersSize;
    }
}
```

> **注意**：在 `if (_spilling)` 分支中，还需把原第 295 行的 `(uncascadedStagingUsage < peakStagingUsage)` 修正为包含 `curWeightBytes`（即 `uncascadedStagingUsage + curWeightBytes < peakStagingUsage`），否则像 `ffn_H512` 那样 `IFM(256K)+OFM(64K)=320K < 384K`、但加上 `70K` 权重缓冲后实际高达 `390K > 384K` 的层会被误判为“无需级联”，最终在分配阶段被踢回 DRAM。

### 4.3 改点三：在 `OptimizeSubSchedule` 与 `OptimizeSchedule` 中按真实周期选优并加单调回退闸门（[scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp#L1809-L2102)）

**问题 1**：`OptimizeSubSchedule`（第 2073–2096 行）只检查 `proposedMemUsage <= stagingLimitBytes`，不重新调用 `ProposeScheduleBuffering` 评估大条带下的权重驻留收益，且锁死 `cascadeSize <= maxCascadeSize`。  
**问题 2**：`OptimizeSchedule`（第 1809–1844 行）没有跟不级联的 `maxSchedule`（即 `optMaxSchedule`）比总周期。

**改法**：

```cpp
// 文件: ethosu/regor/compiler/scheduler.cpp

// 辅助函数: 计算子区间 [start, end] 在给定 Schedule 下的估算总周期
auto EstimateRangeCycles = [&](Schedule *sched, int startIdx, int endIdx) -> int64_t
{
    int64_t totalCycles = 0;
    for ( int i = startIdx; i <= endIdx; i++ )
    {
        const auto *op = _ops.at(i).get();
        if ( !op->IsNpuOp() ) continue;
        if ( const auto *c = sched->Cost(op) )
            totalCycles += c->perf.opCycles;
    }
    return totalCycles;
};

// 1) 在 OptimizeSubSchedule 循环中 (约第 2064-2098 行):
// 对每个满足内存上限的 proposedSchedule 运行一次 ProposeScheduleBuffering，
// 选择总周期最小 (bestCycles) 的条带高度，而不是盲目取最后一个或锁死 maxCascadeSize:
int64_t bestCycles = std::numeric_limits<int64_t>::max();
for ( auto &proposedStripe : possibleStripes )
{
    auto proposedSchedule = ProposeScheduleStriping(
        proposedStripe, fmt::format("_OPT_{}", proposedStripe.Height()), bufferedSubSchedule.get());
    cascadeBuilder.BuildCascades(proposedSchedule.get(), _maxSchedule.get(), stagingLimitBytes);

    auto evaluatedSchedule = ProposeScheduleBuffering(proposedSchedule.get(), stagingLimitBytes);
    evaluatedSchedule->cascades = proposedSchedule->cascades;

    Address proposedMemUsage = EstimateScheduleMemoryUsage(evaluatedSchedule.get(), nonLocalMemUsage);
    if ( proposedMemUsage <= stagingLimitBytes )
    {
        int64_t curCycles = EstimateRangeCycles(evaluatedSchedule.get(), cascadeInfo.start, cascadeInfo.end);
        if ( curCycles < bestCycles )
        {
            bestCycles = curCycles;
            bestSchedule = evaluatedSchedule;
        }
    }
}

// 2) 在 OptimizeSchedule 合并前加入“单调不退化回退闸门” (约第 1821-1834 行):
int64_t uncascadedCycles = EstimateRangeCycles(maxSchedule.get(), cascadeInfo.start, cascadeInfo.end);
int64_t cascadedCycles = optSubSchedule ?
    EstimateRangeCycles(optSubSchedule.get(), cascadeInfo.start, cascadeInfo.end) :
    EstimateRangeCycles(schedule, cascadeInfo.start, cascadeInfo.end);

if ( cascadedCycles >= uncascadedCycles )
{
    // 级联净收益为负 -> 果断回退该区间到不级联的 maxSchedule (optMaxSchedule)！
    schedule->cascades.erase(pos.first);
    for ( int i = cascadeInfo.start; i <= cascadeInfo.end; i++ )
    {
        auto *op = _ops.at(i).get();
        if ( auto *fb = maxSchedule->Cost(op) )
        {
            auto copy = std::make_unique<SchedulerOpInfo>(*fb);
            copy->cascade = 0;
            copy->firstInCascade = false;
            schedule->SetCost(*op, std::move(copy));
        }
    }
}
```

### 4.4（进阶扩展）序列维规范化（Sequence-Axis Canonicalization Pass）

为了让标准 PyTorch `nn.Linear` 导出的 Transformer（默认 TOSA 形状为 `[1, H=1, W=S, C]`）无需手工改模型也能受益于上述短段权重驻留级联，可在 ExecuTorch 的 TOSA Lowering Pass（或 Regor Graph Optimiser 入口）增加一个轻量级等价变换：
- 当检测到连续的 $1\times 1$ `Conv2D` / Elementwise 子链满足 `H == 1 && W == S`（$S \ge 64$）且中间激活存在片外溢出风险时：
  - **方案 A（零转置开销，硬件微块对齐）**：将序列维重塑为二维网格 `[1, H = S/W_u, W = W_u, C]`（其中 $W_u \in \{2, 4, 8\}$ 匹配 Ethos-U85 的 `OFM UBlock=[2, 2, 8]` 宽度粒度，**既解锁了 Y 轴条带级联，又彻底消除了 `W=1` 时浪费 50% 空间通道的硬件微块损耗！**）。

---

## 5. 预期验证闭环与实验路线

修改并重新编译本地 `ethos-u-vela` 后，可直接用现有实验集一键跑出消融对比：

1. **微基准消融（`PureFFNChain`, `S=512 / 1024`, `Dedicated_Sram_384KB`）**：
   - Baseline 1：Regor 默认（7 层全级联，`Weight DRAM = 32.39 MB`，核心层 `11.40M` 周期）
   - Baseline 2：Regor `--disable-cascading`（零级联，`Act DRAM = 161.12 MB`，核心层 `9.78M` 周期）
   - **Ours (WRASC + 2D Sequence Folding `H = S/8, W = 8`)**：2 层权重常驻短级联（`Weight DRAM = 0.52 MB` 零重读 + 中间大激活零溢写 + UBlock 100% 满载）。
2. **端到端 Transformer 模型集验证（`Ethos-U85-256` & `Ethos-U65-256`）**：
   - **MobileBERT**（`S=128 / 256 / 512`）
   - **MiniViT-4L**（`S=64 / 256`）
   - **KWT2-Audio**（`S=98`）
   - **TinyStories-Llama**（Prefill 长序列场景）
3. **跨架构方法论统一（论文主线叙事）**：
   - 在 **Deeploy + Siracusa (PULP + N-Eureka)**（软件显式管理 L3→L2→L1 DMA）与 **ExecuTorch + Regor (Arm Ethos-U85)**（硬件微块 + 自动级联调度）两大代表性边缘异构 NPU 架构上，统一证明核心论点：
     > **面向边缘 NPU 的 Transformer 编译优化不能照搬 CNN 的“盲目深层行融合”或“一刀切外存降级”，而必须通过“权重-激活解耦 + 权重重用率感知的分段驻留调度”，在守住 $\alpha_W \approx 1.0\times$ 的前提下最小化片外激活溢写。**

---

## 6. 源码落地与实测验证结果（已编译跑通！）

已在本地 `/home/zj/Apps/ethos-u-vela` 完成上述算法实现并增量编译安装至 ExecuTorch `.venv`（补丁已归档至 [regor_wrasc.patch](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/regor_wrasc.patch)，原版二进制已备份为 `regor.cpython-312-x86_64-linux-gnu.so.orig`）。

**实操中额外发现并修复的两处 Arm Regor 5.3.0 官方源码隐藏 Bug**：
1. **`faststorage_allocator.cpp:141`（级联出口激活漏驻留 Bug）**：原代码仅对 `if (cost->cascade == 0)` 的算子输出考虑 SRAM 分配，遗漏了每段级联最后一个算子（`cost->cascade == schedOp->Index()`）的完整输出张量，导致分段短级联的出口边界激活永远被强制踢回 DRAM。修正为 `if (cost->cascade == 0 || cost->cascade == schedOp->Index())` 后，边界激活成功驻留片上 SRAM。
2. **`scheduler.cpp:1475 & 1703`（级联内权重常驻缓冲误杀）**：CNN 时代的 `STARTUP_DELAY_CYCLES = 1000` 与 `originalPerf < newPerf` 判定在多条带大权重级联中错误拒绝 `SingleSlice` 权重缓冲；加入 `cascadeWeightReuseBenefit = !canSlice && (stripeRepeats > 1) && (cyclesFullBuffered < cyclesUnmoved)` 后得以解除。

**15 组严格同 `.tosa` 三方消融核心实测结论**（完整数据见 [wrasc_ablation_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/wrasc_ablation_summary.csv) 与 [EthosU_MobileBERT与Regor级联实测报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/EthosU_MobileBERT与Regor级联实测报告.md)）：
- **`FFN_S512_H512W1`**：WRASC 自动构建 3 段 `[1→2],[3→4],[5→6]` 短级联，核心 7 层 FFN 从 `4,893,288` 周期压降至 **`2,012,178` 周期（加速 `2.43×`）**，总 DRAM 从 `81.09 MB` 降至 `68.96 MB`；
- **`FFN_S512_H64W8`（叠加 2D 序列折叠 `W=8`）**：核心 7 层进一步压降至 **`1,099,781` 周期（较同布局原版快 `1.35×`，较 1D 原版快 `4.45×`）**，总 DRAM 降至 **`6.64 MB`（较同布局原版降 `26.7%`，较 1D 原版降 `12.2×`）**；
- **`FFN_S1024_H1024W1` & `FFN_S1024_H128W8`**：单调代价回退闸门自动拦截原版级联的 `62.3×` / `17.4×` 权重重读灾难，无需任何手工参数即恢复 `0.52 MB (1.0×)` 权重流量，核心 7 层均比原版默认级联快 **`1.17×`**（叠加 2D 折叠较 1D 原版快 **`3.83×`**）；
- **`MobileBERT_1L_S128` 回归保护**：全指标与原版 **100% 比特级一致（`1,886,556` 周期，`0.86 MB` 权重 DRAM，零回归）**。
