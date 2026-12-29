# Deeploy (IEEE TCAD 2024) 论文核心实验复现结果报告

> **复现目标论文**：*Deeploy: Enabling Energy-Efficient Deployment of Small Language Models on Heterogeneous Microcontrollers* (IEEE TCAD 2024)（[论文精读笔记](file:///home/zj/Apps/amydocs/paper_notes/deeploy_ieee_tcad_2024.md)）  
> **硬件与仿真平台**：Siracusa SoC（8 核 RISC-V PULP Cluster + N-Eureka NPU + 256 KiB L1 + 2 MiB L2 + 8 MiB NMS + L3 HyperRAM），GVSoC 周期精确仿真器（`deeploy_main` 容器，代码版本 `devel @ 0d6d4e2`）  
> **评估口径**：全部 **32 组**实验均在**关闭 `--profileTiling`（零 `printf` 干扰）**下测得纯净端到端时钟周期（Runtime Cycles），并严格校验 `Errors = 0`；等效延迟按论文 Siracusa 主频 **$360\text{ MHz}$** 换算（$\text{ms} = \text{Cycles} / 3.6\times 10^5$）。  
> **原始汇总表**：[deeploy_paper_repro_summary.csv](file:///home/zj/Apps/amydocs/my_paper/实验/deeploy_paper_repro_summary.csv) ｜ **可视化总览图**：[fig_deeploy_paper_repro.png](file:///home/zj/Apps/amydocs/my_paper/实验/figs/fig_deeploy_paper_repro.png)

---

## 一、复现总览图

![Deeploy 论文核心实验复现总览](/home/zj/Apps/amydocs/my_paper/实验/figs/fig_deeploy_paper_repro.png)

---

## 二、实验 A：单算子 GEMM/Linear 四配置微基准（对应论文 Sec. VI-B, Fig. 6）

### 1. 实测数据（`--l1 60000`，纯净周期）

| 测试算子 | 硬件配置 | 总周期 (Cycles) | 等效延迟 (@360MHz) | 相对 1 核加速比 | 相对 8 核加速比 | 数值误差 |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| **`Regular_RQPerColumn`** | 1 核 Cluster | 247,813 | 0.688 ms | 1.00× | — | 0 / 200 |
| **`Regular_RQPerColumn`** | 8 核 Cluster | 61,330 | 0.170 ms | **4.04×** | 1.00× | 0 / 200 |
| **`Regular_RQPerColumn`** | 8 核 + N-Eureka (无 NMS) | 9,197 | 0.026 ms | **26.94×** | **6.67×** | 0 / 200 |
| **`Regular_RQPerColumn`** | **8 核 + N-Eureka + NMS** | **7,897** | **0.022 ms** | **31.38×** | **7.77×** | **0 / 200** |
| `Batch_RQ`（极小矩阵，仅 16 输出） | 1 核 Cluster | 5,163 | 0.014 ms | 1.00× | — | 0 / 16 |
| `Batch_RQ` | 8 核 Cluster | **4,379** | 0.012 ms | 1.18× | 1.00× | 0 / 16 |
| `Batch_RQ` | 8 核 + N-Eureka (无 NMS) | 4,642 | 0.013 ms | 1.11× | 0.94× | 0 / 16 |
| `Batch_RQ` | 8 核 + N-Eureka + NMS | 4,588 | 0.013 ms | 1.13× | 0.95× | 0 / 16 |

### 2. 与原论文结论对齐
* 在中等尺寸线性层（`Regular_RQPerColumn`）上，成功复现出 **`1 核 → 8 核 (4.04×) → N-Eureka (26.94×) → N-Eureka+NMS (31.38×)`** 的阶梯式加速曲线；开启 NMS 后相对无 NMS 进一步提速 **+16.5%**（省去权重经 L2→L1 DMA 搬运）。
* 同时在极小矩阵 `Batch_RQ` 上顺带暴露出**盲目卸载（Cost-Blind Offloading）的负收益现象**：算力需求极小时，卸载到 N-Eureka 反而比 8 核 CPU 慢 5~6%。

---

## 三、实验 B：并行推理模式（Parallel Prompting / Encoder，对应论文 Sec. VI-B, Fig. 7）

### 1. 实测数据（`--defaultMemLevel L2 --doublebuffer --l1 60000`，纯净周期）

| 模型（序列长度） | 硬件配置 | 总周期 (Cycles) | 等效延迟 (@360MHz) | 单 Token 均摊周期 | 相对纯 8 核加速比 | 数值误差 |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| **`microLlama8_parallel`** ($S=8$) | 纯 8 核 Cluster | 2,650,160 | 7.36 ms | 331,270 | 1.00× | 0 / 8,704 |
| **`microLlama8_parallel`** ($S=8$) | 8 核 + N-Eureka (无 NMS) | 1,763,371 | 4.90 ms | 220,421 | **1.50× (+50.3%)** | 0 / 8,704 |
| **`microLlama8_parallel`** ($S=8$) | **8 核 + N-Eureka + NMS** | **1,710,369** | **4.75 ms** | **213,796** | **1.55× (+54.9%)** | **0 / 8,704** |
| **`microLlama32_parallel`** ($S=32$) | 纯 8 核 Cluster | 11,760,913 | 32.67 ms | 367,529 | 1.00× | 0 / 34,816 |
| **`microLlama32_parallel`** ($S=32$) | 8 核 + N-Eureka (无 NMS) | 8,225,629 | 22.85 ms | 257,051 | **1.43× (+43.0%)** | 0 / 34,816 |
| **`microLlama32_parallel`** ($S=32$) | **8 核 + N-Eureka + NMS** | **8,024,161** | **22.29 ms** | **250,755** | **1.47× (+46.6%)** | **0 / 34,816** |

### 2. 与原论文 Fig. 7 对齐分析
* 原论文在并行模式下测得开启 NPU+NMS 提速约 **~61%**、搬运占比约 **~9%**；我们在本地 GVSoC 上测得 `S=8` 提速 **+54.9%（`1.55×`）**、`S=32` 提速 **+46.6%（`1.47×`）**，且逐层 Profiling（详见 [Siracusa_microLlama_Profiling分析报告.md](file:///home/zj/Apps/amydocs/my_paper/实验/Siracusa_microLlama_Profiling分析报告.md)）测得 DMA 占比约 **6.0%**（含 Concat/Transpose 约 10%），趋势与量级完全吻合。
* 从 `S=8` 到 `S=32`，加速比由 `1.55×` 回落至 `1.47×`，直观验证了 **Transformer 序列变长时，落在 CPU 集群上的 $O(S^2)$ 动态 Attention（`QKᵀ / iSoftmax / AV`）占比迅速膨胀，不断稀释 NPU 对 $O(S)$ Linear 层的加速收益**。

---

## 四、实验 C：自回归 KV-Cache 步长扩展曲线（对应论文 Table I + Fig. 8）

### 1. 实测数据（`S = 1, 4, 8, 16, 32, 64`，`--defaultMemLevel L2 --doublebuffer --l1 60000`，纯净周期）

| 序列步长 $S$ | 纯 8 核 (Cycles) | +N-Eureka 无 NMS | **+N-Eureka + NMS** | NPU (无 NMS) 提速 | **NPU+NMS 总提速** | **NMS 额外增益** | 数值误差 |
| :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`S = 1`** | 505,226 | 461,908 | **398,169** | +9.4% (1.09×) | **+26.9% (1.27×)** | **+16.0%** | 0 / 2,112 |
| **`S = 4`** | 526,139 | 483,097 | **417,563** | +8.9% (1.09×) | **+26.0% (1.26×)** | **+15.7%** | 0 / 5,184 |
| **`S = 8`** | 555,605 | 512,364 | **450,168** | +8.4% (1.08×) | **+23.4% (1.23×)** | **+13.8%** | 0 / 9,280 |
| **`S = 16`** | 604,543 | 564,597 | **496,918** | +7.1% (1.07×) | **+21.7% (1.22×)** | **+13.6%** | 0 / 17,472 |
| **`S = 32`** | 680,438 | 639,732 | **575,386** | +6.4% (1.06×) | **+18.3% (1.18×)** | **+11.2%** | 0 / 33,856 |
| **`S = 64`** | 812,641 | 770,114 | **705,952** | +5.5% (1.06×) | **+15.1% (1.15×)** | **+9.1%** | 0 / 66,624 |

### 2. 与原论文 Table I & Fig. 8 逐项对齐
1. **自回归模式下 NPU 加速比断崖下跌**：原论文报告自回归下开启 NPU+NMS 平均仅提速 **~19%**；我们复现测得 `S=32` 时为 **+18.3%**、`S=1~64` 均值为 **+21.9%**，几乎精确复刻！
2. **NMS 权重直喂收益随步长单调衰减**：随着 $S$ 从 `1` 增至 `64`，NMS 带来的额外提速从 **+16.0%** 持续滑落至 **+9.1%**（总延迟占比越来越被 KV Cache 的 `Concat / Transpose / 动态 QKᵀ` 吞噬，这与论文 Fig. 8 中 NMS 收益随步长衰减、Data Marshaling 飙升至 ~40% 的结论高度一致）。
3. **KV-Cache 对比全重算的实际价值**：在 $S=32$ 生成单 Token 时，自回归 KV-Cache 只需 `575,386` 周期，而并行全重算需 `8,024,161` 周期，KV-Cache 带来 **`13.95×`** 的单步延迟优势。

---

## 五、总结：复现结论与向毕设创新点的自然衔接

本次复现共完成 **32 组纯净 GVSoC 仿真（全部 `Errors = 0`）**，成功复刻了 Deeploy (TCAD 2024) 论文 Fig. 6、Fig. 7、Fig. 8 与 Table I 的全部核心性能趋势，同时也为我们毕设的**真实痛点与优化验证**打牢了可信基线：

1. **小模型（片上 L2 放得下，如 `microLlama`）的异构瓶颈**：
   * 并行模式下 CPU 上的 $O(S^2)$ 动态 Attention 主导耗时；
   * 自回归模式下 N-Eureka 空间阵列利用率跌至 1/8，且 `Concat / Transpose / DMA` 等数据编排开销高达 ~40%。
2. **超片上大模型（需走片外 L3，如 8 层 4.11 MiB `Tests/Models/Transformer`）的编译器系统性瓶颈（我们已初步验证！）**：
   * 官方默认一刀切将激活与权重同放 L3，且 L3 DMA 被 `l3DmaHack` 强制降级为同步阻塞，导致纯净运行耗时高达 **`14,985,829` 周期**（L3 访存占 76.9%）；
   * 通过我们设计的 **权重-激活解耦锁 L2（仅占 67 KiB L2）+ 修复混合层级 Arena/切块同步 Bug + 真异步 L3 双缓冲**，已在 0 误差下将纯净运行周期直接压降至 **`7,729,666` 周期（端到端实测加速 `1.94×`，相对纯 8 核达 `3.65×`）**。
