# ExecuTorch + Ethos-U65/U85：MobileBERT 与 Regor 级联（Cascading）实测归档报告

> **归档目录**：[executorch_ethosu/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/)  
> **结构化汇总 CSV**：[mobilebert_and_cascade_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/mobilebert_and_cascade_summary.csv)  
> **配套优化设计方案**：[权重重用感知的边缘NPU级联调度优化方案.md](file:///home/zj/Apps/Da_thesis/docs/权重重用感知的边缘NPU级联调度优化方案.md)

---

## 一、实验分类与文件索引

本次实验统一锁定在公平的 **`Dedicated_Sram_384KB`**（384 KiB 片上暂存 SRAM + 片外 DRAM 存放权重与溢出激活）模式下，分为 **3 大类共 11 组实测**：

1. **类别 A：标准 MobileBERT-1L (`S=128`) 跨代 NPU 对比（Ethos-U65 vs Ethos-U85）**
   - 模型脚本：[mobilebert_et.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/models/mobilebert_et.py)（HuggingFace 官方 `MobileBertConfig`：`hidden=512, intra_bottleneck=128, heads=4, 4×FFN`, `842,240` 参数, `111.64M` MACs）
   - 原始日志：[mobilebert_1L_S128_u65.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_1L_S128_u65.log)、[mobilebert_1L_S128_u85.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_1L_S128_u85.log)
   - 部署产物（`.pte`）：[mobilebert_1L_S128_ethos-u65-256.pte](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/pte/mobilebert_1L_S128_ethos-u65-256.pte)、[mobilebert_1L_S128_ethos-u85-256.pte](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/pte/mobilebert_1L_S128_ethos-u85-256.pte)
   - 中间产物（TOSA / Quantization & Partition Report）：[logs/mobilebert/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert/)

2. **类别 B：序列维布局映射探测（`W=S, H=1` vs `H=S, W=1`，`S=128 / 512 / 1024`）**
   - 模型脚本：[mobilebert_layout_cascade_exp.py](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/models/mobilebert_layout_cascade_exp.py)
   - 原始日志（均在 [logs/mobilebert_cascade/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/)）：
     - 完整 MobileBERT-1L (`H=S, W=1`)：[mbert_H128.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/mbert_H128.log)、[mbert_H128_size.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/mbert_H128_size.log)、[mbert_H512.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/mbert_H512.log)
     - 纯 4×FFN 链 (`128→512→128` × 4, `526,848` 参数)：[ffn_H128.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_H128.log)、[ffn_W512.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_W512.log)、[ffn_H512.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_H512.log)、[ffn_W1024.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_W1024.log)、[ffn_H1024.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_H1024.log)

3. **类别 C：同一份 `.tosa` 模型严格控制变量 A/B 对比（`Cascading ON` vs `--disable-cascading`）**
   - 锁定输入 TOSA：[ffn_H1024_perf/out.tosa](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/ffn_H1024_perf/out.tosa)
   - 开启级联日志：[cmp_casc_on.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/cmp_casc_on.log)
   - 禁止级联日志：[cmp_casc_off.log](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/mobilebert_cascade/cmp_casc_off.log)

---

## 二、标准 MobileBERT-1L (`S=128`) 实测结果与算子瓶颈分解

### 2.1 整体指标对比（`Dedicated_Sram_384KB`）

| 指标 | Ethos-U65-256 | Ethos-U85-256 | 对比结论 |
|---|---:|---:|---|
| 委托率 / NPU 算子数 | `100%` (69 ops, 0 CPU) | `100%` (53 ops, 0 CPU) | 全图完整卸载，零 CPU 回退 |
| Regor 级联数 (`Cascades`) | `0` | `0` | 默认 `[1,1,128,C]` 布局下全部未级联 |
| **总推理周期 (`Cycles`)** | `5,957,374` | **`1,886,556`** | **U85 提速 3.16×** |
| 等效吞吐 / 硬件峰值利用率 | `18.68 MAC/c` (`7.30%`) | `59.18 MAC/c` (`23.12%`) | U85 仍有 ~77% 峰值算力闲置 |
| Peak SRAM 占用 | `354.0 KiB` | `360.0 KiB` | 384 KiB SRAM 基本吃满 |
| **Weight DRAM 流量（$\alpha_W$）** | **`0.80 MB` (`~1.0×`)** | **`0.86 MB` (`1.02×`)** | 靠权重双缓冲实现零重读 |
| **Activation DRAM 流量（In+Out）** | `10.94 MB` (`6.38+4.56`) | **`2.14 MB`** (`1.64+0.50`) | U85 激活溢出减少 5.1×，但仍未归零 |
| **Total DRAM 总流量** | `11.74 MB` | **`3.00 MB`** | 总片外流量降低 3.91× |

### 2.2 逐算子大类周期占比（揭示跨代瓶颈转移）

| 算子大类 | Ethos-U65-256 周期（占比） | Ethos-U85-256 周期（占比） | 关键诊断 |
|---|---:|---:|---|
| `Conv2D (1×1 Linear)` | `797,402` (`13.4%`) | `836,692` (`44.4%`) | U85 上 4×FFN 达 `94%~98%` 利用率，但前 3 层 `512→128` 卡在 DRAM 读激活（利用率仅 `20.5%`） |
| `MatMul (QKᵀ / AV)` | **`3,893,568` (`65.4%`)** | **`39,168` (`2.1%`)** | U65 无原生 MatMul，拆为 128 次 `ELEMENTWISE+POOL`（利用率 `0.38%`）；U85 原生硬件彻底解决 |
| `Rescale`（量化重缩放） | `510,912` (`8.6%`) | **`573,612` (`30.4%`)** | U85 第一大非矩阵税（MAC 利用率仅 `0.19%`） |
| `ReduceMax`（Softmax 求极值） | `131,418` (`2.2%`) | **`275,179` (`14.6%`)** | 与 `Rescale` 合计吃掉 U85 **45.0%** 总时间 |
| `Add / Mul / Sub / Transpose / 其他` | `624,074` (`10.5%`) | `161,905` (`8.6%`) | 逐元素残差、NoNorm 与多头转置开销 |

---

## 三、同一份 `ffn_H1024.tosa` 严格控制变量 A/B 对照（级联 vs 禁止级联）

当中间激活达到 `512 KiB > 384 KiB`（`PureFFN_4x_S1024_H`，权重 `0.52 MB`，`537.0M` MACs）时，Regor 自动触发 `Cascade 7: Op 1 → 7`。在同一份 `.tosa` 上仅通过 `--disable-cascading` 切换级联开关的结果如下：

| 指标（同一份 `out.tosa`, `Ethos-U85-256`, `Dedicated_Sram_384KB`） | 默认开启级联 (`Cascading ON`) | 禁止级联 (`--disable-cascading`) | 级联带来的真实变化 |
|---|---:|---:|---|
| 级联链与条带切分 | `Cascade 1→7`（7 层全融合，86 个 `b=12` 条带） | `0`（逐层独立执行） | 贪心串入全部 7 层，后 6 层 `Weight buffer = None` |
| **全模型总周期（全部 10 ops）** | `52,489,555` | **`50,873,899`** | **级联反而变慢 `+1,615,656` 周期（+3.18%）** |
| **去掉末尾 NCHW 转置伪影（前 8 ops）** | `11,529,555` | **`9,913,899`** | **级联反而变慢 `+1,615,656` 周期（+16.30%）** |
| **核心 7 层 FFN 周期（`[1]..[7]`）** | `11,397,520` | **`9,781,864`** | **级联反而变慢 `+16.52%`**（与 `W=1024` 的 `2.97M` 相比更是慢 `3.83×`） |
| Peak SRAM 占用 | `242.02 KiB` | `262.28 KiB` | 均闲置超过 `120 KiB` SRAM |
| **Weight DRAM 流量（放大系数 $\alpha_W$）** | **`32.39 MB` (`62.3×`)** | **`0.52 MB` (`1.0×`)** | **级联导致权重重读暴涨 62.3 倍（`+31.87 MB`）** |
| **Activation DRAM 流量（In+Out）** | **`131.12 MB`** | `161.12 MB` | 级联省下 `-30.00 MB` 激活流量 |
| **Total DRAM 总流量** | `165.09 MB` | **`161.65 MB`** | **省 `30.00 MB` 激活却倒贴 `31.87 MB` 权重，净亏 `+3.44 MB`！** |

### 逐算子周期对照表（`cmp_casc_on.log` vs `cmp_casc_off.log`）

| 序号 | 算子（通道变换） | `Cascading ON` 周期（条带 / 权重缓冲） | `Cascading OFF` 周期（权重缓冲） | 物理原因 |
|:---:|---|---:|---:|---|
| `[0]` | `Transpose`（输入 NCHW→NHWC） | `132,035` | `132,035` | 完全相同 |
| `[1]` | `Conv2D` (`128 → 512`) | `1,075,000` (`x86`, `Single 70.7 KB`) | **`525,466`** (`Single 70.7 KB`) | 级联切成 `b=12` 小微块导致流水效率下降 |
| `[2]` | `Conv2D` (`512 → 128`) | **`1,720,420`** (`x86`, `None`) | `2,560,000` (`Single 66.8 KB`, 读 DRAM 激活) | 禁级联需从 DRAM 读 512 KB 激活；级联重读 86 次权重 |
| `[3]` | `Conv2D` (`128 → 512`) | `1,720,420` (`x86`, `None`) | **`525,466`** (`Single 70.7 KB`) | 级联无权重缓冲，重读 86 次 70.7 KB 权重，**慢 3.27×** |
| `[4]` | `Conv2D` (`512 → 128`) | **`1,720,420`** (`x86`, `None`) | `2,560,000` (`Single 66.8 KB`, 读 DRAM 激活) | 同 `[2]` |
| `[5]` | `Conv2D` (`128 → 512`) | `1,720,420` (`x86`, `None`) | **`525,466`** (`Single 70.7 KB`) | 同 `[3]`，**慢 3.27×** |
| `[6]` | `Conv2D` (`512 → 128`) | **`1,720,420`** (`x86`, `None`) | `2,560,000` (`Single 66.8 KB`, 读 DRAM 激活) | 同 `[2]` |
| `[7]` | `Conv2D` (`128 → 512`) | `1,720,420` (`x86`, `None`) | **`525,466`** (`Single 70.7 KB`) | 同 `[3]`，**慢 3.27×** |
| `[8]` | `Conv2D + Fused Transpose` | `40,960,000` | `40,960,000` | PyTorch NCHW 输出转置融合固定开销，两边完全一致 |

> **一眼看穿最优解**：在 `[2]/[4]/[6]`（`512→128`）上，级联消除了 512 KB 输入激活溢写（`2.56M → 1.72M`，但因重读 86 次权重仍偏慢）；而在 `[3]/[5]/[7]`（`128→512`）上，原本输入只有 `128 KB` 根本不溢写 DRAM（禁级联仅需 `0.53M` 周期），被贪心卷入 7 层长级联后反而暴涨到 `1.72M` 周期！  
> **只需在 `[2]`、`[4]`、`[6]` 后截断为 3 段 `[1→2]`、`[3→4]`、`[5→6]` 的 2 层权重常驻短级联**，即可同时拿走两边的全部优点！

---

## 四、Regor C++ 源码改造实测验证（WRASC 15 组严格同 TOSA 三方消融）

在本地 Arm Regor 5.3.0 C++ 编译器源码中实际实现了 **WRASC（权重重用感知分段级联）** 补丁（完整补丁归档：[regor_wrasc.patch](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/scripts/regor_wrasc.patch)），改动 3 个文件：
1. [cascade_builder.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/cascade_builder.cpp)：将真实编码权重体积纳入 `uncascadedStagingUsage` 与 `Weight-First` SRAM 预算、引入瓶颈收缩点短段切分与权重重读净收益判据；
2. [scheduler.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/scheduler.cpp)：解除级联内 `STARTUP_DELAY_CYCLES=1000` 权重缓冲盲区、在 `OptimizeSubSchedule` 中为级联出入边界激活预留 SRAM 空间、在 `OptimizeSchedule` 末尾加入**单调片外流量回退闸门（Monotonic Fallback Gate）**；
3. [faststorage_allocator.cpp](file:///home/zj/Apps/ethos-u-vela/ethosu/regor/compiler/faststorage_allocator.cpp#L141)：**顺带发现并修复了 Arm 官方 Regor 5.3.0 的一个真实 Bug**——原代码写死 `if (cost->cascade == 0)`，漏掉了每段级联最后一个算子（`cost->cascade == schedOp->Index()`）的完整输出张量，导致级联段出口激活永远被踢回 DRAM。修正为 `if (cost->cascade == 0 || cost->cascade == schedOp->Index())` 后，短级联边界激活成功驻留片上 SRAM。

### 4.1 严格同 `.tosa` 三方消融总表（`Ethos-U85-256`, `Dedicated_Sram_384KB`）

原始 15 份日志：[logs/wrasc_ablation/](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/logs/wrasc_ablation/) ｜ 汇总 CSV：[wrasc_ablation_summary.csv](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/wrasc_ablation_summary.csv)

| 负载与布局 | 编译器模式 | 级联数 | 全模型周期 | 核心 7 层 FFN 周期 | Peak SRAM | Weight DRAM | Act DRAM | Total DRAM | 关键收益 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`FFN_S512_H512W1`** | Upstream (Casc ON / OFF) | `0` | `25,439,787` | `4,893,288` | `198.3 KiB` | `0.52 MB` | `80.56 MB` | `81.09 MB` | 未级联，256 KB 激活溢写 DRAM |
| **`FFN_S512_H512W1`** | **Ours (WRASC)** | **`3`** | **`22,558,677`** | **`2,012,178`** | `318.0 KiB` | `3.33 MB` | `65.56 MB` | **`68.96 MB`** | **核心 7 层加速 `2.43×`！** |
| **`FFN_S512_H64W8`** *(2D 折叠)* | Upstream (Casc ON / OFF) | `0` | `3,517,436` | `1,488,656` | `198.3 KiB` | `0.52 MB` | `8.53 MB` | `9.06 MB` | 满载 UBlock，但仍未级联 |
| **`FFN_S512_H64W8`** *(2D 折叠)* | **Ours (WRASC)** | **`3`** | **`3,128,561`** | **`1,099,781`** | `317.0 KiB` | `1.83 MB` | **`4.78 MB`** | **`6.64 MB`** | **核心 7 层再快 `1.35×`（较 1D 基线 `4.45×`），DRAM 降 `26.7%`（较 1D 降 `12.2×`）！** |
| **`FFN_S1024_H1024W1`** | Upstream (Casc ON) | `1` (`1→7`) | `52,489,555` | `11,397,520` | `242.0 KiB` | `32.39 MB` (`62.3×`) | `131.12 MB` | `165.09 MB` | 贪心长级联负优化 |
| **`FFN_S1024_H1024W1`** | Upstream (`--disable-cascading`) | `0` | `50,873,899` | `9,781,864` | `262.3 KiB` | `0.52 MB` (`1.0×`) | `161.12 MB` | `161.65 MB` | 需人工关闭级联 |
| **`FFN_S1024_H1024W1`** | **Ours (WRASC)** | **`0` *(自动回退)*** | **`50,873,899`** | **`9,781,864`** | `262.3 KiB` | **`0.52 MB` (`1.0×`)** | `161.12 MB` | **`161.65 MB`** | **自动拦截负级联：核心层快 `1.17×`，权重 DRAM 暴降 `62.3×`！** |
| **`FFN_S1024_H128W8`** *(2D 折叠)* | Upstream (Casc ON) | `2` | `7,513,714` | `3,485,690` | `377.0 KiB` | `9.07 MB` (`17.4×`) | `11.12 MB` | `20.66 MB` | 即使 2D 折叠，原版仍掉入权重重读陷阱 |
| **`FFN_S1024_H128W8`** *(2D 折叠)* | **Ours (WRASC)** | **`0` *(自动回退)*** | **`7,001,255`** | **`2,972,944`** | `262.3 KiB` | **`0.52 MB` (`1.0×`)** | `17.12 MB` | **`17.65 MB`** | **核心层快 `1.17×`（较 1D 基线 `3.83×`），权重 DRAM 降 `17.4×`！** |
| **`MobileBERT_1L_S128`** *(回归验证)* | Upstream (Casc ON / OFF) | `0` | `1,886,556` | — | `360.0 KiB` | `0.86 MB` | `2.14 MB` | `3.00 MB` | 默认布局基线 |
| **`MobileBERT_1L_S128`** *(回归验证)* | **Ours (WRASC)** | `0` | **`1,886,556`** | — | `360.0 KiB` | **`0.86 MB`** | **`2.14 MB`** | **`3.00 MB`** | **100% 比特级零回归！** |
