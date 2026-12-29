# Deeploy (Siracusa) 与 ExecuTorch (Ethos-U65/U85) 异构编译实验归档

> 本目录与同级 `../experiments/`（Carfield 多核部署实验）并列，专门归档 **Deeploy + Siracusa (GVSoC)** 原论文复现、多模态超片上大模型痛点实证、原型优化实测，以及 **ExecuTorch + Arm Ethos-U65 / Ethos-U85 (Vela/Regor)** 跨平台横向参照实验的全部文档、图表、CSV、脚本与原始日志。

---

## 一、目录结构一览

```text
experiments_deeploy_ethosu/
├── README.md                                  # 本总索引
├── docs/                                      # 正式分析报告、复现手册与跨平台评估口径
│   ├── Deeploy论文实验复现计划与实操手册.md
│   ├── Deeploy论文实验复现结果报告.md           # 32 组原论文 Fig.6/7/8 复现总表
│   ├── Siracusa_microLlama_Profiling分析报告.md # microLlama 算子级瓶颈剖析
│   ├── EthosU_MobileBERT与Regor级联实测报告.md  # MobileBERT (U65/U85) 与 Regor 级联严格 A/B 对照报告
│   └── 跨平台评估指标与计算口径手册.md           # 标准 LaTeX 公式与跨平台对标口径 (另见 ../../docs/ 优化方案)
├── figures/                                   # 全部 300-DPI 高清论文配图 (5 张)
│   ├── fig_deeploy_paper_repro.png            # 原论文 Exp A/B/C 三联复现图
│   ├── fig1_speedup_and_breakdown.png
│   ├── fig2_percentage_composition.png
│   ├── fig3_autoregressive_scaling.png
│   └── fig4_npu_cpu_imbalance.png
├── scripts/                                   # 可复用模型生成与原型优化脚本
│   ├── gen_edge_transformers.py               # 一键生成 KWT2 / MiniViT / TinyStories-4L INT8 ONNX
│   ├── run_mvp_act_l2.py                      # 权重-激活解耦锁 L2 + 修复混合层级 3 个底层 Bug
│   ├── run_mvp_async_all.py                   # 叠加解除 l3DmaHack 真异步 L3 双缓冲
│   ├── fix_rodata.py                          # 修复 Siracusa 32 KiB .rodata 溢出（大网 profile 用）
│   └── regor_wrasc.patch                      # Arm Regor 5.3.0 权重重用感知分段级联 (WRASC) C++ 补丁
├── deeploy_siracusa/
│   ├── csv/                                   # 结构化汇总与逐层 Profiling CSV (12 份)
│   │   ├── deeploy_paper_repro_summary.csv            # 原论文 32 组复现汇总
│   │   ├── cross_model_l3_optimization_summary.csv    # 4 跨模态超 L2 模型优化总表 (1.62x~2.12x)
│   │   ├── Transformer17M_{L3_8core,L3_npu,ActL2}_profile.csv
│   │   └── microLlama{1,32,8_parallel}_*_profile.csv
│   └── logs/                                  # GVSoC 原始仿真日志
│       ├── paper_repro/                       # Exp A / B / C 全部 32 组日志
│       ├── custom_models/                     # KWT2 / MiniViT / TinyStories-4L（含 L1=180KB、L2=1.5MB 消融）
│       └── transformer_and_microllama/        # Transformer-8L 与 microLlama 原始日志
└── executorch_ethosu/
    ├── ethosu_summary.csv                     # Ethos-U65 vs Ethos-U85 全量模型对比汇总（含 MobileBERT）
    ├── mobilebert_and_cascade_summary.csv     # MobileBERT 与 Regor 级联/布局 11 组完整实验汇总表
    ├── wrasc_ablation_summary.csv             # WRASC C++ 改造后 15 组严格同 TOSA 三方消融汇总表
    ├── models/                                # PyTorch 模型脚本（MiniViT / KWT2 / TinyStories / microLlama32 / MobileBERT）
    │   ├── mobilebert_et.py                   # HuggingFace MobileBERT-1L (S=128) PT2E 量化与编译脚本
    │   └── mobilebert_layout_cascade_exp.py   # H/W 序列布局探测与 4×FFN Regor 级联触发实验脚本
    ├── logs/                                  # ExecuTorch + Vela (Regor) 编译与周期/带宽报告
    │   ├── mobilebert_1L_S128_{u65,u85}.log   # 标准 MobileBERT-1L 完整 verbose-schedule 日志
    │   ├── mobilebert/                        # MobileBERT TOSA 与量化/分区报告
    │   ├── mobilebert_cascade/                # H/W 布局扫描 + 同一 out.tosa 级联 ON/OFF 严格 A/B 日志
    │   └── wrasc_ablation/                    # WRASC 15 组严格同 TOSA 三方消融原始日志
    └── pte/                                   # 导出的 .pte 部署文件（含 MobileBERT U65/U85）
```

---

## 二、核心实测结果速查

### 1. Deeploy (TCAD 2024) 原论文复现（32 组纯净 GVSoC 仿真，全 `Errors = 0`）
* **实验 A（Fig. 6，`Regular_RQPerColumn`）**：`1 核` (`247.8k`) → `8 核` (`61.3k`, 4.04×) → `+NPU` (`9.2k`, 26.9×) → `+NPU+NMS` (`7.9k`, **31.4×**)。
* **实验 B（Fig. 7，并行模式）**：`microLlama8_parallel` 提速 **1.55× (+54.9%)**，`microLlama32_parallel` 提速 **1.47× (+46.6%)**。
* **实验 C（Fig. 8 & Table I，自回归 KV-Cache）**：步长 $S = 1 \to 64$ 时，NPU+NMS 提速从 **+26.9%** 单调衰减至 **+15.1%**（`S=32` 为 **+18.3%**，与原论文 ~19% 高度一致）。

### 2. 跨模态超 L2 大模型原型优化（Siracusa + N-Eureka，纯净无 `printf` 周期，全 `Errors = 0`）

| 模型 | 模态与特点 | 权重 | 官方 L3 基线 | **ActL2 + 真异步 L3** | 实测加速比 | L2 动态池 |
| :--- | :--- | :---: | ---: | ---: | :---: | :---: |
| `KWT2_Audio` | 语音 12L, $S=98$ | 2.25 MiB | 54,490,387 | **25,699,068** | **2.12×** | 213 KiB |
| `Transformer-8L` | 通用 8L, $S=16$ | 4.11 MiB | 14,985,829 | **7,729,666** | **1.94×** | 67 KiB |
| `MiniViT_Vision` | 视觉 4L, $S=64$ | 3.00 MiB | 24,193,167 | **12,850,054** | **1.88×** | 194 KiB |
| `TinyStories_4L_AR32` | NLP 4L 自回归 | 3.00 MiB | 6,733,290 | **4,150,571** | **1.62×** | 222 KiB |

### 3. 工业界跨平台参照与 Regor 级联痛点实证（ExecuTorch + Vela/Regor，统一 `Dedicated_Sram_384KB`）
* **`MiniViT-4L`**：`Ethos-U65-256` 为 `11,301,958` cycles（DRAM `19.97 MB`，激活溢出 `16.88 MB`）；`Ethos-U85-256` 为 `3,120,876` cycles（DRAM `3.98 MB`，激活溢出 `0.11 MB`）。
* **`MobileBERT-1L (S=128)`**：
  * `Ethos-U65-256`：`5,957,374` cycles，DRAM `11.74 MB`（`MatMul` 因无原生硬件吃掉 **65.4%** 总周期）；
  * `Ethos-U85-256`：`1,886,556` cycles（快 **3.16×**），Weight DRAM `0.86 MB`（$\alpha_W = 1.02\times$），但因默认 `[1,1,128,C]` 布局 `Cascades = 0`，仍溢出 `2.14 MB` 激活，且 `Rescale + ReduceMax` 占去 **45.0%** 周期。
* **Regor 级联同模型严格 A/B 实证（`PureFFN_4x_S1024_H`, 同一份 `out.tosa`）**：
  * **默认开启级联（`Cascade 1→7`, 86 个 `b=12` 条带）**：核心 7 层 `11,397,520` cycles，**Weight DRAM 暴涨至 `32.39 MB`（`62.3×` 权重重读）**，总 DRAM `165.09 MB`；
  * **禁止级联（`--disable-cascading`）**：核心 7 层 **`9,781,864` cycles（关掉级联反而快 16.5%）**，Weight DRAM **`0.52 MB`（`1.0×`）**，总 DRAM `161.65 MB`；完整数据见 [EthosU_MobileBERT与Regor级联实测报告.md](file:///home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/docs/EthosU_MobileBERT与Regor级联实测报告.md)。
