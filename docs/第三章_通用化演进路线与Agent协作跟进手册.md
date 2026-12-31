# 第三章方向调整：单核 NPU 编译优化的通用化演进路线与 Agent 协作跟进手册

> **文档定位**：承接 [研究主线.md](file:///home/zj/Apps/Da_thesis/docs/研究主线.md) 与 [第三章_单核NPU硬件感知编译与协同调度理论与实验报告.md](file:///home/zj/Apps/Da_thesis/docs/第三章_单核NPU硬件感知编译与协同调度理论与实验报告.md)，明确后续研究的**创新层次重定位、从特例向通用理论的抽象路线、下一阶段模型/算子补齐与迭代任务清单**，以及**约束 Agent 高效迭代的标准化工作流**。  
> **创建日期**：2026-12-30

---

## 一、现状审视与核心方向调整

### 1.1 已有成果与关键缺口诊断

在 Arm Regor 5.3.0 (`Ethos-U85-256 / 384 KiB`) 上，当前四级补丁（`Core4 = RESCALE + REDUCE + PACK + CASC`）已取得 `11/11` 零回退加速（8 个未修改原生 Transformer 几何平均 `1.78×`，`U85-512` 达 `1.91×`，2D 折叠长序列 FFN 达 `2.81×`）。但对照论文答辩与顶会审稿标准，存在两个必须正视的现实问题：

1. **学术贡献层次混杂（特例感偏重）**：现有 4 个 Pass 混杂了底层 kernel 降级修补（`UseNullPool`）、写死通道常量（`C_1 = 16`）与固定容量阈值（`192 KiB`），容易被质疑为“针对 Ethos-U85 / Regor 的工程启发式补丁”；
2. **核心调度创新在原生未修改模型上尚未完全释放**：在 8 个未修改原生 Transformer 上，`+Pack+Casc` 消融增益目前均为 **`1.00×`（级联数 `0 → 0`）**，加速几乎全部来自前两个降级/对齐 Pass；真正的级联与权重优先调度优势目前仅体现在 2 个预先折叠好的合成 FFN 链（`FFN_S512_H64W8 / FFN_S1024_H128W8`）上。

### 1.2 调整后的第 3 章贡献定位（分清“主创新”与“支撑层”）

| 原 Pass | 重新定位 | 学术定位说明 |
| :--- | :--- | :--- |
| **`RESCALE`** | **工程前置清理 / 代价驱动降级规范化** | 属于前端量化与后端降级脱节的诊断与清理（用代价选择替代布尔 `Supports()`），定位为建立干净单核基线的前置步骤，不单独夸大为核心创新 |
| **`REDUCE`** | **硬件微块对齐支撑层** | 属于图-硬件微块并行度对齐的协同优化；扩展至 `ReduceSum/ReduceMean` 与非整除尺寸后，作为算子规范化支撑组件 |
| **`PACK` + `CASC` + 连通残差域 `FOLD`** | **★ 第 3 章核心学术创新（主菜）** | 整合为 **“布局-相序-权重三元协同级联调度”**：同时破解“1D 布局锁死级联 / 局部折叠破坏 `NHCWB16` 边界 → 打包 Chaining 否决 Cascading 相序死锁 → 激活优先引发 17×–62× 权重重读反噬”三环耦合死锁，在**未修改原生 Transformer** 上真正解锁正向级联 |

---

## 二、从“特例补丁”升维为“通用编译方法”的抽象蓝图

### 2.1 统一硬件能力描述子 $\mathcal{H}$

为使方法脱离 Regor 独有代码、可统一实例化到 **Arm Regor (Ethos-U85)** 与 **Deeploy (Siracusa)** 及自研通用编译器层，定义硬件无关的四元组描述子：

$$\mathcal{H} = \big\langle \mathcal{U},\; \mathcal{E},\; \mathcal{M},\; \mathcal{F} \big\rangle$$

- $\mathcal{U} = (H_u, W_u, C_u)$：硬件微块/向量最小并行粒度（Ethos-U85 为 `(1, 2, 16)`；Siracusa/PULP/RVV 为对应通道/向量宽度）；
- $\mathcal{E}$：各执行单元对逻辑算子的多路径降级集合 $\mathcal{L}(o)$、等效吞吐与尾段融合（Epilogue Chaining）契约；
- $\mathcal{M} = \{(C_\ell, B_\ell, e_\ell, \text{async}_\ell)\}$：多级存储容量、带宽、能效与异步重叠能力；
- $\mathcal{F}$：硬件砖块布局格式（如 `NHCWB16` vs 线性 `NHWC`）及跨格式重排代价。

### 2.2 四级优化的去魔法数字与通用化改造目标

| 现有特例写法 | 通用化升级目标（写入编译器与论文公式） | 跨平台复用效果（Regor & Deeploy） |
| :--- | :--- | :--- |
| 硬编码 `Int32→Int8 Rescale` 改 `Mul` | **多路径代价驱动降级**：$l^*(o) = \arg\min_{l \in \mathcal{L}(o)} \big(T_{\text{exec}}(l, \mathcal{H}) + T_{\text{mem}}(\text{width}(l), \text{fusable}(l))\big)$ | Regor 自动淘汰 `UseNullPool`；Deeploy 自动规避极小矩阵 `Batch_RQ` 卸载 NPU 负收益 |
| 硬编码 `C_1=16` 且仅支持 `ReduceMax/Min` | **$\mathcal{U}$-感知分层树状归约**：通道因子取自 $\mathcal{H}.\mathcal{U}.C_u$；扩展至任意结合律归约（`ReduceMax/Min/Sum/Mean`）；支持非整除尺寸（主块 $\lfloor S/C_u \rfloor \times C_u$ + 尾块余数） | 同时覆盖 Softmax（`ReduceMax + ReduceSum`）与 LayerNorm/RMSNorm（`ReduceSum/Mean`），兼容 ViT `S=197` |
| 硬编码 `C<16` 拒融 `Transpose`；硬编码 `192 KiB` 解绑残差 `Add` | **相序耦合解析收益不等式**：<br>① 微块填充率保护：$T_{\text{main}}(\text{fused}) - T_{\text{main}}(\text{unfused}) > T_{\text{transpose}}$ 则拒融；<br>② Chaining vs. Cascading 解绑：当 $A_{\text{mid}} > C_{\text{SRAM}} - M_{\text{live}} - W_{\text{total}}$ 且 $T_{\text{cascade\_save}}(A_{\text{mid}}) > \Delta T_{\text{chain}}$ 时自动解绑 | 彻底消灭 `16` 与 `192 KiB` 魔法数字，在 `256K / 384K / 512K / 2M` 全容量档位自动成立 |
| `CascadeBuilder` 扣权重 + 事后守卫；局部 `FOLD` 独立运行 | **布局-权重-内存联合分段规划（Segment DP）**：在残差连通域上联合优化分段边界、折叠因子 $W_{\text{fold}}$、条带高度 $H_{\text{stripe}}$ 与权重驻留集，显式计入跨边界格式重排代价 $T_{\text{reformat}}$ 与异步重叠 $T_{\text{overlap}}$ | 统一表达 Regor 的权重优先级联 + 连通残差域 `FOLD` 与 Deeploy 的 ActL2 + 异步 L3 调度；单层成段内置于候选集，天然单调零回退 |

---

## 三、分阶段迭代跟进计划（Roadmap & Checklist）

### 阶段 A：补齐压力模型/算子矩阵 + 接通数值正确性底线
- [ ] **A1. 补齐基准测试矩阵**
  - 保留现有 11 个工作负载（9 原生未修改 + 2 长序列 FFN）；
  - 新增 **非 16 整除边界模型**：`ViT-S197`（含 `[CLS]` token，`197 % 16 != 0`）；
  - 新增 **高频非线性微基准**：独立 `LayerNorm / RMSNorm`、`SwiGLU`、`Causal Attention (S=256/512)`；
  - 扩展 **容量临界扫描**：对主力模型覆盖 `256 KiB / 384 KiB / 512 KiB / 1 MiB` 4 档 SRAM。
- [ ] **A2. 建立自动化端到端精度校验门禁**
  - 接入 Arm Corstone-320 FVP（或 TOSA 参考解释器 + 指令流比对），对 `RESCALE / REDUCE / PACK / CASC` 及后续新 Pass 自动校验输出误差，确保所有优化保持严格数值等价。

### 阶段 B：核心瓶颈迭代攻关（每次只攻一个点，严格全量零退化）
- [ ] **B1. `Core4` 剩余瓶颈深度 Profiling（只读诊断）**
  - 对 `MobileBERT_S512`、`TinyLlama_SwiGLU_2L_S512`、`Conformer_2L_S256` 在 `Core4` 下做 Top-5 拆解：剩余算子周期占比、DRAM 流量 Top-5 张量、以及 FFN 级联被拒的精确源码行号。
- [ ] **B2. 攻克“连通残差域 `FOLD` + 边界重排代价模型”** *(最高优先级)*
  - 将 `1D → 2D` 折叠作用域从“局部单 FFN”扩展至**完整残差连通域（Connected Residual Component）**，避免在残差 `Add` 处打碎 `NHCWB16`；
  - 显式建立 $T_{\text{reformat}}$ 边界代价判据，在波及 `Attention` 导致额外 `Transpose` 或重排亏本时自动回退；
  - **验收目标**：在 8 个未修改原生 Transformer 中，使具备高激活 FFN 的模型真正跑出 **正向级联数（`>0`）**，在 `Core4` 基础上实现进一步周期与 DRAM 双降，且全基准集 `0` 回退。
- [ ] **B3. 去魔法数字与 `REDUCE` 通用扩展**
  - 将 `PACK` 中的 `16` 与 `192 KiB` 替换为 `arch` 动态参数 + 解析不等式；
  - 将 `REDUCE` 扩展至 `ReduceSum / ReduceMean` 与非整除尾块（验证 `ViT-S197` 与 `LayerNorm/RMSNorm`）。
- [ ] **B4. 探索剩余第二梯队瓶颈**
  - 根据 B1 诊断结果，视收益决定是否推进 `Transpose` 冗余消除、Softmax 局部块级融合或权重压缩/驻留细化。

### 阶段 C：跨后端统一理论收口（衔接第 3 章正文与第 4 章）
- [ ] **C1. 提炼第 3 章统一理论框架与伪代码**
  - 将阶段 B 验证稳定的全部组件，按 $\mathcal{H}$ 描述子与四级统一公式/分段 DP 写清数学形式化与复杂度分析。
- [ ] **C2. 跨平台一致性验证（Deeploy + Siracusa 对照）**
  - 用同一套代价与调度模型解释并对比 Deeploy (`Siracusa`) 与 Regor (`Ethos-U85`) 的实测曲线，证明方法并非单一后端特例。
- [ ] **C3. 输出单核精确代价接口给第 4 章（多核异构划分与并行调度）**
  - 将第 3 章的单核精确时间/存储/权重放大模型，作为第 4 章 FFN `2 × 2` 切分-融合耦合决策（见 [研究主线.md](file:///home/zj/Apps/Da_thesis/docs/研究主线.md) 问题二）的核内代价底座。

---

## 四、引导 Agent 高效迭代的 4 条硬规矩与 Prompt 模板

为防止 Agent 在迭代中“乱堆特例 `if`”、“只报喜不报忧”或“修一个模型坏一片”，每轮任务按以下 4 步约束执行：

### 规矩 1：先只读诊断、后设计，禁止直接改代码
> **可用 Prompt**：
> “先不要改任何源码。针对当前 `Core4` 版本，对 `MobileBERT_1L_S512`、`TinyLlama_SwiGLU_2L_S512` 和 `Conformer_2L_S256` 做一次 Top-5 剩余瓶颈诊断：① 剩余算子类型周期占比；② 剩余 DRAM 流量最大的 5 个张量；③ FFN 链未能触发级联的精确源码拒绝位置（文件、行号与触发条件）。”

### 规矩 2：强制“禁魔法数字 + 事前反例预测”
> **可用 Prompt**：
> “基于上面的诊断，给出 2 个通用化改进方案。要求：① 禁止写死 `16 / 192 KiB` 等具体常量，必须写成依赖硬件架构参数（`UBlock` / SRAM 容量 / 带宽）的解析判据；② 动工前先列出每个方案最可能在哪些场景（CNN、短序列、非 16 整除 `S=197`、Attention 边界）产生负收益，以及如何通过代价模型避免。”

### 规矩 3：强制“独立开关 + 全量回归表 + 零退化验收”
> **可用 Prompt**：
> “按选定方案实现，并挂在独立环境变量开关 `REGOR_OPT_XXX` 下（关闭时与原版行为严格一致）。完成后自动运行完整基准回归与精度校验脚本，输出全量模型的 `Cycles / Speedup / DRAM / SRAM / Cascades` 对比表。只要任意模型出现周期倒退（`Speedup < 1.00×`）或 DRAM 反弹，**禁止加模型名/尺寸特判**，必须定位代价模型漏算了哪项开销。”

### 规矩 4：每轮自动沉淀“双面实验账本”
> **可用 Prompt**：
> “把本轮迭代的假设、核心改动、全量消融表、暴露出的失败反例（若有）以及抽象出的通用规律，以新增小节形式追加记录到实验日志，不覆盖历史基线数据。”

---

## 五、迭代记录区（后续每轮追加）

| 轮次 | 日期 | 目标 | 开关名 | 全量收益摘要 | 暴露的新问题 / 提炼规律 | 状态 |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| `Iter-0` | 2026-12-30 | 建立 `Core4` 基线与反面 `FOLD` 实证 | `RESCALE/REDUCE/PACK/CASC` | 8 原生 Transformer `1.78×`（U85-512 `1.91×`），11 模型 `1.79×` 零回退 | 原生 Transformer 仍 `0` 级联；局部 `FOLD` 在残差 `Add` 边界破坏 `NHCWB16` | 已归档 |
| `Iter-1` | 待定 | `Core4` 剩余瓶颈只读诊断 + 连通残差域 `FOLD` | `REGOR_OPT_FOLD_V2` | — | — | 待启动 |
| `Iter-2` | 待定 | 去魔法数字（`PACK` 解析不等式）+ `REDUCE` 扩展 `ReduceSum` / 非整除 | `REGOR_OPT_REDUCE_V2` / `PACK_V2` | — | — | 待启动 |
| `Iter-3` | 待定 | FVP/TOSA 数值校验闭环 + 第 3 章理论收口 | — | — | — | 待启动 |
