# Siracusa (+N-Eureka + NMS) 全套 `microLlama` 逐层 Profiling 复现与瓶颈分析报告

> **实测时间**：2026-12-22  
> **测试环境**：`deeploy_main` 容器，[Deeploy](file:///home/zj/Apps/Deeploy) `devel` (`0d6d4e2`)，GVSoC 周期精确仿真器  
> **硬件配置**：Siracusa（8 核 RISC-V PULP Cluster + N-Eureka NPU + NMS `--neureka-wmem`），纯片上模式 `--defaultMemLevel L2 --doublebuffer --l1 60000`  
> **全部 7 组实测逐层 CSV 明细（均 `Errors = 0`）**：
> * 并行 Prompting ($S=8$)：[microLlama8_parallel_8core_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama8_parallel_8core_profile.csv) ｜ [microLlama8_parallel_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama8_parallel_profile.csv)
> * 自回归 Decode ($S=1$)：[microLlama1_8core_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama1_8core_profile.csv) ｜ [microLlama1_npu_nowmem_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama1_npu_nowmem_profile.csv) ｜ [microLlama1_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama1_profile.csv)
> * 自回归 Decode ($S=32$)：[microLlama32_8core_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama32_8core_profile.csv) ｜ [microLlama32_npu_wmem_profile.csv](file:///home/zj/Apps/amydocs/my_paper/实验/microLlama32_npu_wmem_profile.csv)
> * **可视化对比图**：
>   * [fig1_speedup_and_breakdown.png](file:///home/zj/Apps/amydocs/my_paper/实验/figs/fig1_speedup_and_breakdown.png)（纯 8 核 vs NPU+NMS 加速与结构对比）
>   * [fig2_percentage_composition.png](file:///home/zj/Apps/amydocs/my_paper/实验/figs/fig2_percentage_composition.png)（9 大算子/搬运 100% 占比拆解）
>   * [fig3_autoregressive_scaling.png](file:///home/zj/Apps/amydocs/my_paper/实验/figs/fig3_autoregressive_scaling.png)（自回归 $S=1 \to S=32$ 各算子增长倍率）
>   * [fig4_npu_cpu_imbalance.png](file:///home/zj/Apps/amydocs/my_paper/实验/figs/fig4_npu_cpu_imbalance.png)（NPU vs CPU 三维倒挂：算子数 / 计算量 MACs / 实测耗时，及 N-Eureka 吞吐暴跌证明）

---

## 1. 全部 7 组端到端加速比总览（复现论文 Fig. 7 & Fig. 8）

| 推理场景 | 硬件配置 | 校验误差 | 层数 | 纯测量总周期 (`Kernel+DMA`) | 56 层 Linear 含 DMA | 相对纯 8 核提速 | 等效延迟 (@360 MHz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **并行 Prompting ($S=8$)**<br>`microLlama8_parallel` | 纯 8 核 Cluster | `0 / 8704` | 241 | 2,654,101 | 1,097,648 (41.36%) | $1.00\times$ | 7.37 ms |
| **并行 Prompting ($S=8$)**<br>`microLlama8_parallel` | **8 核 + N-Eureka + NMS** | `0 / 8704` | 241 | **1,719,534** | **149,283 (8.68%)** | **$1.54\times$ (+54.3%)** | **4.78 ms** |
| **自回归 Decode ($S=1$)**<br>`microLlama1` | 纯 8 核 Cluster | `0 / 2112` | 247 | 494,631 | 232,750 (47.06%) | $1.00\times$ | 1.37 ms |
| **自回归 Decode ($S=1$)**<br>`microLlama1` | 8 核 + N-Eureka (无 wmem) | `0 / 2112` | 247 | 450,601 | 189,434 (42.04%) | $1.10\times$ (+9.8%) | 1.25 ms |
| **自回归 Decode ($S=1$)**<br>`microLlama1` | **8 核 + N-Eureka + NMS** | `0 / 2112` | 247 | **400,250** | **139,125 (34.76%)** | **$1.24\times$ (+23.6%)** | **1.11 ms** |
| **自回归 Decode ($S=32$)**<br>`microLlama32` | 纯 8 核 Cluster | `0 / 33856` | 257 | 663,704 | 233,345 (35.16%) | $1.00\times$ | 1.84 ms |
| **自回归 Decode ($S=32$)**<br>`microLlama32` | **8 核 + N-Eureka + NMS** | `0 / 33856` | 257 | **569,827** | **140,412 (24.64%)** | **$1.16\times$ (+16.5%)** | **1.58 ms** |

> **与论文原数据的高度一致性**：
> * **并行模式加速**：我们实测 $S=8$ 端到端提速 **+54.3%**（56 层 Linear 单项提速 **$7.35\times$**），论文 $S=32$ 报告 **+61%**；
> * **自回归模式加速衰减**：我们实测从 $S=1$ 的 **+23.6%** 一路掉到 $S=32$ 的 **+16.5%**，完美落在论文 256 步平均 **+19%** 区间内；
> * **NMS 权重直喂消融（$S=1$）**：关闭 `--neureka-wmem` 时，56 层 Linear 自身 DMA 高达 `65,147` cycles，开 NPU 整网仅提速 **+9.8%**；开启 `--neureka-wmem` 后 Linear DMA 直降至 `15,548`（**砍掉 76.1%**），整网提速翻倍至 **+23.6%**。

---

## 2. 按算子大类汇总百分比表格（NPU+NMS 模式，分母 = 全网纯测量总周期）

*(下表将每类算子的 **纯 Kernel 计算周期** 与 **全网 Pre/Post DMA 搬运周期** 拆开列示，各列百分比之和精确等于 100.00%。)*

| 算子大类（执行引擎） | `microLlama8_parallel` ($S=8$)<br>Cycles (占比) | `microLlama1` ($S=1$)<br>Cycles (占比) | `microLlama32` ($S=32$)<br>Cycles (占比) | $S=1 \to S=32$<br>周期增长倍数 |
| :--- | :---: | :---: | :---: | :---: |
| **N-Eureka Linear**（NPU，56 层） | 127,370 (**7.41%**) | 123,577 (**30.87%**) | 124,396 (**21.83%**) | **$1.01\times$（几乎不变）** |
| **动态 MatMul ($QK^T$/$AV$/RoPE)**（CPU，32 层） | 965,645 (**56.16%**) | 52,592 (**13.14%**) | 79,154 (**13.89%**) | $1.51\times$ |
| **Transpose**（CPU，56~72 层） | 72,560 (**4.22%**) | 20,554 (**5.14%**) | 45,610 (**8.00%**) | **$2.22\times$** |
| **Concat（KV Cache 拼接）**（CPU，16 层） | 0 (**0.00%**) | 28,037 (**7.00%**) | 54,871 (**9.63%**) | **$1.96\times$** |
| **iSoftmax**（CPU，8 层） | 95,719 (**5.57%**) | 8,192 (**2.05%**) | 48,899 (**8.58%**) | **$5.97\times$** |
| **iRMSNorm**（CPU，17 层） | 114,591 (**6.66%**) | 29,898 (**7.47%**) | 29,016 (**5.09%**) | $0.97\times$ |
| **iHardswish / Mul / Add**（CPU，40 层） | 167,434 (**9.74%**) | 48,340 (**12.08%**) | 60,955 (**10.70%**) | $1.26\times$ |
| **RequantShift / 其他独立算子**（CPU，16~32 层） | 73,288 (**4.26%**) | 24,063 (**6.01%**) | 42,623 (**7.48%**) | $1.77\times$ |
| **DMA 搬运开销（全部 Pre+Post）** | 102,927 (**5.99%**) | 64,997 (**16.24%**) | 84,303 (**14.79%**) | $1.30\times$ |
| **纯测量总计（Kernel + DMA）** | **1,719,534 (100%)** | **400,250 (100%)** | **569,827 (100%)** | **$1.42\times$** |

### 2.1 纯 8 核对照数据（用于 Fig. 7 柱状图对比）

| 算子大类 | `microLlama8_parallel` 纯 8 核<br>Cycles (占比) | `microLlama1` 纯 8 核<br>Cycles (占比) | `microLlama32` 纯 8 核<br>Cycles (占比) |
| :--- | :---: | :---: | :---: |
| **Linear（CPU，56 层静态权重）** | 1,022,730 (**38.53%**) | 167,168 (**33.80%**) | 167,304 (**25.21%**) |
| **动态 MatMul ($QK^T$/$AV$/RoPE)** | 949,950 (**35.79%**) | 52,407 (**10.60%**) | 79,857 (**12.03%**) |
| **Transpose** | 72,345 (**2.73%**) | 20,852 (**4.22%**) | 45,428 (**6.84%**) |
| **Concat** | 0 (**0.00%**) | 27,941 (**5.65%**) | 54,801 (**8.26%**) |
| **iSoftmax** | 95,548 (**3.60%**) | 8,266 (**1.67%**) | 48,783 (**7.35%**) |
| **iRMSNorm** | 115,277 (**4.34%**) | 29,258 (**5.92%**) | 29,161 (**4.39%**) |
| **iHardswish / Mul / Add** | 168,581 (**6.35%**) | 48,502 (**9.81%**) | 60,897 (**9.18%**) |
| **RequantShift / 其他** | 73,479 (**2.77%**) | 24,188 (**4.89%**) | 41,999 (**6.33%**) |
| **DMA 搬运开销（全部 Pre+Post）** | 156,191 (**5.88%**) | 116,049 (**23.46%**) | 135,474 (**20.41%**) |
| **纯测量总计（Kernel + DMA）** | **2,654,101 (100%)** | **494,631 (100%)** | **663,704 (100%)** |

---

## 3. 从 7 组实测数据提炼的四大“开题硬核结论”

1. **并行 Prompting ($S=8$)：NPU 把 Linear 从 38.53% 压扁到 7.41%，但 32 个动态 MatMul 反客为主独占 56.16%！**
   * 开启 NPU+NMS 后，56 个静态 Linear 耗时从 `1,097,648` 骤降至 `149,283`（**提速 $7.35\times$**），端到端提速 **+54.3%**；
   * 然而 **非 NPU 部分合计占比高达 92.59%**，其中 32 个跑在 CPU 上的动态 MatMul（$QK^T$/$AV$/RoPE）一举独占 **56.16%**（叠加 `iSoftmax` 5.57% + `Transpose` 4.22% = **65.95%**）。
2. **自回归 Decode ($S=1 \to S=32$)：NPU 遭遇“固定启动墙”，端到端加速比跌至 16.5%！**
   * 56 个 N-Eureka Linear 在 $S=8$（`127,370`）、$S=1$（`123,577`）、$S=32$（`124,396`）下耗时几乎完全锁死在 **~12.5 万 cycles**，证明自回归 GEMV 模式下 NPU 算力利用率暴跌至 1/8 以下；
   * 随步长增长，纯数据搬运与布局重排（**`DMA` + `Concat` + `Transpose`**）从 $S=1$ 的 **28.38%** 飙升至 $S=32$ 的 **32.43%**（若计入独立 `RequantShift` 7.48% 则达 **39.91%**，精准复刻论文 Fig. 8 的 **~40% Data Marshaling**！），同时 `iSoftmax` 暴涨 **$6.0\times$**（2.05% → 8.58%）。
3. **NMS 权重直喂在自回归早期极其关键**：
   * $S=1$ 下不启用 `--neureka-wmem` 时，NPU 相对 8 核仅提速 **+9.8%**；启用 `--neureka-wmem` 砍掉 76% 的 Linear DMA 后提速才拉到 **+23.6%**——再次印证“边缘 NPU 跑 Transformer，瓶颈在访存而非算力”。
4. **给毕设的量化优化天花板（直接可用于开题答辩）**：
   * **在自回归模式 ($S=32$)**：`DMA (14.79%) + Concat (9.63%) + Transpose (8.00%) + RequantShift (7.48%)` 合计 **39.91%**；若通过 **原地 KV Cache 静态槽位（消除 Concat）+ 全局布局传播/Strided DMA（消除 Transpose）+ NPU→CPU 片上 L1 融合（消除 L2↔L1 往返 DMA）** 砍掉其中 60%~70%，单这一项就能带来 **~1.3× ~ 1.4×** 的端到端加速（比把 NPU 再加速 10 倍收益还大！）；
   * **在并行模式 ($S=8$)**：`动态 MatMul (56.16%) + iSoftmax (5.57%) + Transpose (4.22%)` 合计 **65.95%**；叠加 **跨异构单元异步并发（NPU 算投影的同时 8 核 CPU 算注意力/非线性）+ Attention 分块片上融合**，可瞄准超过 65% 的绝对核心热区。

---

## 4. 工程排障记录（备忘）

1. **Siracusa 32 KiB `.rodata` 隐藏坑**：Siracusa 链接脚本 `link.ld` 将 `.rodata` 放在 32 KiB L2 Private Bank 0（`0x1c000000~0x1c008000`），开启 `--profileTiling` 后 240+ 层长日志字符串会溢出 32 KiB 导致 `pos_alloc_init` 崩溃；将生成的 `Network.c` 中 `*_prefix` 移入 `.l2_data` 并去除横幅 `printf` 即可在不修改 Deeploy 源码的前提下 0 误差跑通。
2. **`profiling2csv.py` 正则滞后**：当前版本输出 `Pre-Kernel / Kernel / Post-Kernel`，旧版 [profiling2csv.py](file:///home/zj/Apps/Deeploy/DeeployTest/profiling2csv.py) 的 `Input DMA / Output DMA` 正则无法直接匹配，本次已统一按 `Pre-Kernel → Input DMA`、`Post-Kernel → Output DMA` 解析生成 7 份完整 CSV。
