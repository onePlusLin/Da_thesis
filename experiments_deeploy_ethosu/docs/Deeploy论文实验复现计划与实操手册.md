# Deeploy (TCAD 2024) 论文实验复现计划与实操手册

> **对应论文**：[Deeploy: Enabling Energy-Efficient Deployment of Small Language Models on Heterogeneous Microcontrollers (IEEE TCAD 2024)](file:///home/zj/Apps/amydocs/source_paper/Scherer%20等%20-%202024%20-%20Deeploy%20Enabling%20Energy-Efficient%20Deployment%20of%20Small%20Language%20Models%20on%20Heterogeneous%20Microcontrol.pdf)（[单篇精读笔记](file:///home/zj/Apps/amydocs/paper_notes/deeploy_ieee_tcad_2024.md)）  
> **服务目标**：掌握 Deeploy 编译与 Profiling 工作流，在本地 GVSoC 仿真环境复现论文核心性能与瓶颈数据，为毕设《面向边缘端 NPU 的 Transformer 模型异构编译优化方法研究》建立可量化的基线（Baseline）与开题动机（Motivation）。

---

## 1. 复现范围与评估口径说明

### 1.1 论文全部 5 组实验盘点与复现优先级

| 编号 | 论文实验（对应图表） | 论文实验内容 | 本地现成模型路径（相对 `DeeployTest/`） | 复现优先级 | 原因说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **实验 A** | **Linear/GEMM 微基准**<br>（Sec. VI-B, **Fig. 6**） | 对比 4 种硬件配置：`1 核` → `8 核` → `8 核+N-Eureka` → `8 核+N-Eureka+NMS`，验证 Linear 转 $1\times 1$ 卷积与 NMS 权重直喂的加速效果 | `Tests/Kernels/Integer/GEMM/Batch_RQ`<br>`Tests/Kernels/Integer/GEMM/Regular_RQPerColumn` | **★ 必复现**<br>（入门练手） | 最快熟悉 Deeploy 的 4 种部署开关、代码生成结构与 GVSoC 执行流程 |
| **实验 B** | **并行模式 / 单层 Transformer 周期拆解**<br>（Sec. VI-B, **Fig. 7**） | 测并行推理（等价 Encoder）开启 NPU+NMS 前后的端到端加速比与各算子/搬运周期占比（论文：提速 61%，搬运占 9%） | `Tests/Kernels/Integer/Attention`<br>`Tests/Models/microLlama/INT8/microLlama{8,16,32}_parallel` | **★ 必复现**<br>（核心基线） | 掌握 `--profileTiling` + `profiling2csv.py` 与 `--plotMemAlloc`，定位算子瓶颈 |
| **实验 C** | **自回归 KV Cache vs 并行模式 & 步长开销曲线**<br>（Sec. VI-C/D, **Table I 延迟 + Fig. 8**） | 测 TinyStories Llama2 随序列步长增长时的周期、Data Marshaling 占比（论文：自回归下升至 40%，NPU 仅提速 19%）及 NMS 收益衰减（33%→7%） | `Tests/Models/microLlama/INT8/microLlama{1,2,4,8,16,32,64,128,256}`<br>及对应 `*_parallel` | **★ 必复现**<br>（毕设核心 Motivation） | 抽测 `S = 1, 8, 32, 64` 即可复刻自回归内存墙与 NPU 空转现象，直接支撑毕设创新点 |
| **实验 D** | **MLPerf Tiny 对比 DORY**<br>（Sec. VI-E, **Table II**） | 在 4 个 CNN 模型上对比 Deeploy 与 DORY | `Tests/Models/MLPerf/{KeywordSpotting,ImageClassification,AnomalyDetection,VisualWakeWords}` | **◯ 可选** | 毕设聚焦 Transformer，无需花时间重搭 DORY；可任选 1 个 CNN 抽查熟悉流程 |
| **实验 E** | **真板功耗与手机/手表横向对比**<br>（Table I 功耗列、Sec. VI-F） | Keysight N6715C 实板测功耗（$\mu\text{J/token}$），对比 iPhone 13 / Galaxy Watch | 无真板（本地为软件仿真器 GVSoC） | **✕ 无需复现** | 仿真器无法测真实毫瓦功耗，毕设评估口径统一锁定在 **Cycle、DMA 搬运周期、内存峰值、数值精度** |

### 1.2 论文真板 vs 本地 GVSoC 仿真的口径对齐
* **论文条件**：Siracusa 16nm 真板，$360\text{ MHz}$ 主频、$0.8\text{ V}$ 电压、$256\text{ KiB}$ L1、$2\text{ MiB}$ L2、$4\text{ MiB}$ NMS。
* **本地复现口径**：在 `deeploy_main` 容器内使用 **GVSoC 周期精确仿真器**（含 `siracusa` 芯片模型、`neureka.so` 及 `wmem` 子系统）。
  * 主要记录指标：**总时钟周期（Cycles）**、**等效延迟（$\text{Cycles} / 360\text{ MHz}$）**、**逐层计算周期（`totalKernelCycles`）**、**逐层 DMA 输入/输出搬运周期（`totalInputDmaCycles` / `totalOutputDmaCycles`）**、**片上 L1/L2 内存峰值**、**数值校验误差（Errors = 0）**。
  * **预期目标**：GVSoC 与真板绝对 Cycle 可能有小幅差异，但 **4 种硬件配置的加速比趋势、逐层耗时占比（Fig. 7）和随步长变化的搬运占比趋势（Fig. 8）应与论文一致**。

---

## 2. 本地环境与工具速查

### 2.1 容器与代码版本注意
* **本地代码目录**：[Deeploy](file:///home/zj/Apps/Deeploy)（当前 `devel` 分支 `0d6d4e2`，与 `deeploy_main` 容器完全匹配；**复现期间请勿直接 `git pull` 到 2026-12 后的 Python 3.12 重构版，以免与容器内旧工具链冲突**）。
* **进入容器命令**：
  ```bash
  # 若容器处于退出状态先启动
  docker start deeploy_main
  docker exec -it deeploy_main bash
  cd /app/Deeploy/DeeployTest
  ```

### 2.2 核心脚本与常用参数速查

| 脚本 / 参数 | 作用说明 |
| :--- | :--- |
| [deeployRunner_tiled_siracusa.py](file:///home/zj/Apps/Deeploy/DeeployTest/deeployRunner_tiled_siracusa.py) | Siracusa 仅用 RISC-V Cluster（1 核或 8 核）+ Tiling + GVSoC 仿真 |
| [deeployRunner_tiled_siracusa_w_neureka.py](file:///home/zj/Apps/Deeploy/DeeployTest/deeployRunner_tiled_siracusa_w_neureka.py) | Siracusa 8 核 Cluster + N-Eureka NPU + Tiling + GVSoC 仿真 |
| [profiling2csv.py](file:///home/zj/Apps/Deeploy/DeeployTest/profiling2csv.py) | 解析 `--profileTiling` 日志，生成逐层 `ops / KernelCycles / InputDmaCycles / OutputDmaCycles` 表格与 CSV |
| `--cores <1\|8>` | 指定 Cluster 使用核数（用于 1 核 vs 8 核对比） |
| `--neureka-wmem` | 开启 Siracusa 专用权重存储器（NMS），N-Eureka 权重直喂不占 L1 |
| `--defaultMemLevel <L2\|L3>` | 指定默认模型驻留层级（单算子用 `L2`，完整模型如 `Attention`/`microLlama` 用 `L3`） |
| `--doublebuffer` | 开启 DMA 双缓冲（计算当前 Tile 与预取/写回相邻 Tile 重叠） |
| `--l1 <bytes>` | 约束 L1 便签内存预算（例如 `10000`、`16000`、`20000`、`60000`） |
| `--profileTiling` | 开启逐层 Tiling 周期埋点（配合 `-v` 输出详细 trace，供 `profiling2csv.py` 解析） |
| `--plotMemAlloc` | 导出 2-D 静态内存生命周期分配图至 `DeeployState` 目录 |
| `--memAllocStrategy <MiniMalloc\|TetrisCo-Opt\|TetrisRandom>` | 切换静态内存分配策略（可顺带做内存分配算法消融实验） |

---

## 3. 必复现实验详细步骤与记录表

> 建议在容器内新建一个统一日志目录保存所有实验结果，方便后续画图：
> ```bash
> mkdir -p /app/Deeploy/DeeployTest/repro_logs
> ```

---

### 实验 A：单算子 Linear/GEMM 四种异构配置对比（对应论文 Fig. 6）

#### 实验目的
1. 跑通 Deeploy 最基础的编译 → 代码生成 → GVSoC 仿真 → 精度校验全流程；
2. 量化对比 `1 核` → `8 核` → `8 核 + N-Eureka` → `8 核 + N-Eureka + NMS` 在线性层上的加速比；
3. 阅读生成的 `Network.c`，直观理解 `RequantizedGemmToPwPass`（Linear 转 $1\times 1$ PW Conv）、闭包卸载（`pi_cl_team_fork`）与 DMA 双缓冲代码结构。

#### 执行命令
```bash
# 配置 1：单核 RISC-V (Cluster 1 核)
python3 deeployRunner_tiled_siracusa.py \
  -t Tests/Kernels/Integer/GEMM/Batch_RQ \
  --cores 1 --l1 20000 \
  2>&1 | tee repro_logs/expA_gemm_1core.log

# 配置 2：8 核 RISC-V Cluster
python3 deeployRunner_tiled_siracusa.py \
  -t Tests/Kernels/Integer/GEMM/Batch_RQ \
  --cores 8 --l1 20000 \
  2>&1 | tee repro_logs/expA_gemm_8core.log

# 配置 3：8 核 Cluster + N-Eureka NPU（无 NMS，权重经 L2->L1）
python3 deeployRunner_tiled_siracusa_w_neureka.py \
  -t Tests/Kernels/Integer/GEMM/Batch_RQ \
  --cores 8 --l1 16000 \
  2>&1 | tee repro_logs/expA_gemm_npu_nowmem.log

# 配置 4：8 核 Cluster + N-Eureka NPU + NMS 权重直喂 (--neureka-wmem)
python3 deeployRunner_tiled_siracusa_w_neureka.py \
  -t Tests/Kernels/Integer/GEMM/Batch_RQ \
  --cores 8 --l1 16000 --neureka-wmem \
  2>&1 | tee repro_logs/expA_gemm_npu_wmem.log
```
*(可选加测：`Tests/Kernels/Integer/GEMM/Regular_RQPerColumn`，进一步验证不同矩阵维度下的加速趋势。)*

#### 代码走读检查点
* 打开生成目录 `TEST_SIRACUSA/.../Network.c`，确认：
  1. `RequantizedGemm` 是否已被转换为 N-Eureka 的 pointwise 卷积调用；
  2. 启用 `--neureka-wmem` 后，权重数组是否被分配到了权重内存段（`wmem`）且省去了 L2→L1 的权重 DMA 搬运。

#### 数据记录表（实验 A）

| 测试算子 | 配置 | 总周期 (Cycles) | 相对 1 核加速比 | 相对 8 核加速比 | 数值误差 (Errors) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GEMM/Batch_RQ` | 1 核 Cluster | | $1.0\times$ | — | |
| `GEMM/Batch_RQ` | 8 核 Cluster | | | $1.0\times$ | |
| `GEMM/Batch_RQ` | 8 核 + N-Eureka (无 wmem) | | | | |
| `GEMM/Batch_RQ` | 8 核 + N-Eureka + NMS (`wmem`) | | | | |

---

### 实验 B：单层 Attention 与并行推理模式周期拆解 + 内存可视化（对应论文 Fig. 7）

#### 实验目的
1. 验证完整整数 Attention 子图与并行模式 Transformer（等价 Encoder）的端到端编译与数值对齐；
2. 导出 CP-SAT / MiniMalloc 生成的 **2-D 静态内存生命周期分配图**；
3. 拉出**逐层计算周期 vs DMA 搬运周期**的明细 CSV，验证论文核心现象：**开启 NPU 后，Linear 层大幅缩水，而 Cluster 上的 Softmax / RMSNorm / 动态 $QK^T$ / 激活与搬运成为绝对主导（>70%~80%）**。

#### 执行命令
```bash
# B-1：单层 Attention + 静态内存分配可视化 (--plotMemAlloc)
python3 deeployRunner_tiled_siracusa_w_neureka.py \
  -t Tests/Kernels/Integer/Attention \
  --defaultMemLevel L3 --doublebuffer --l1 10000 --neureka-wmem \
  --plotMemAlloc --profileTiling -v \
  2>&1 | tee repro_logs/expB_attention_npu_wmem.log

python3 profiling2csv.py repro_logs/expB_attention_npu_wmem.log \
  -o repro_logs/expB_attention_npu_wmem.csv --table

# B-2：并行模式 microLlama8_parallel —— 对比纯 8 核 vs NPU+NMS
# (1) 纯 8 核 Cluster + 双缓冲
python3 deeployRunner_tiled_siracusa.py \
  -t Tests/Models/microLlama/INT8/microLlama8_parallel \
  --cores 8 --defaultMemLevel L3 --doublebuffer --l1 10000 \
  --profileTiling -v \
  2>&1 | tee repro_logs/expB_llama8p_8core.log

python3 profiling2csv.py repro_logs/expB_llama8p_8core.log \
  -o repro_logs/expB_llama8p_8core.csv --table

# (2) 8 核 + N-Eureka + NMS + 双缓冲
python3 deeployRunner_tiled_siracusa_w_neureka.py \
  -t Tests/Models/microLlama/INT8/microLlama8_parallel \
  --cores 8 --defaultMemLevel L3 --doublebuffer --l1 10000 --neureka-wmem \
  --profileTiling -v \
  2>&1 | tee repro_logs/expB_llama8p_npu_wmem.log

python3 profiling2csv.py repro_logs/expB_llama8p_npu_wmem.log \
  -o repro_logs/expB_llama8p_npu_wmem.csv --table
```
*(若 `microLlama8_parallel` 耗时可控，建议追加 `microLlama32_parallel` 以直接对齐论文 Fig. 7 的 $S=32$ 设定。)*

#### 数据记录表（实验 B）

| 模型 | 配置 | 总周期 | 计算周期合计 (`Kernel`) | DMA 搬运合计 (`In+Out DMA`) | 搬运占比 (%) | 端到端加速比 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Integer/Attention` | 8 核 + NPU + NMS | | | | | — |
| `microLlama8_parallel` | 纯 8 核 Cluster | | | | | $1.0\times$ |
| `microLlama8_parallel` | 8 核 + NPU + NMS | | | | | |
| `microLlama32_parallel` | 纯 8 核 Cluster | | | | | $1.0\times$ |
| `microLlama32_parallel` | 8 核 + NPU + NMS | | | | | |

> **关键分析项（用于开题报告）**：在导出 CSV 中，将算子归为 4 类统计周期占比——**① NPU 线性层（Linear/PWConv）**、**② Cluster 动态矩阵乘（$QK^T$ / $AV$）**、**③ 非线性与归一化（iSoftmax / iRMSNorm / iHardswish / Add）**、**④ 数据搬运与编排（DMA + Concat + Transpose/Reshape）**。

---

### 实验 C：自回归 KV Cache 模式 vs 并行模式 & 步长扩展曲线（对应论文 Table I + Fig. 8）

#### 实验目的
1. 复现自回归逐 Token 生成（Autoregressive KV Cache）与并行全重算（Parallel）的周期差距；
2. 扫描多个代表性序列步长（建议 **`S = 1, 8, 32, 64`**，时间充裕可补 `16, 128`），复现论文 Fig. 8 的两条关键瓶颈曲线：
   * **曲线 1**：自回归模式下，开启 NPU 的端到端加速比远低于并行模式（论文仅 ~19%）；
   * **曲线 2**：随着序列长度增长，KV Cache 导致的 **Data Marshaling（DMA + Concat/搬运）占比居高不下（论文均值 ~40%）**，且 NMS 节省权重搬运的相对收益随步长增长而衰减（论文 33% → 7%）。

#### 执行命令（以 `S = 1, 8, 32, 64` 为例，可按步长逐个跑或写简单 `for` 循环）
```bash
# C-1：自回归模式 —— 纯 8 核 Cluster（基线）
for S in 1 8 32 64; do
  python3 deeployRunner_tiled_siracusa.py \
    -t Tests/Models/microLlama/INT8/microLlama${S} \
    --cores 8 --defaultMemLevel L3 --doublebuffer --l1 10000 \
    --profileTiling -v \
    2>&1 | tee repro_logs/expC_ar_S${S}_8core.log
  python3 profiling2csv.py repro_logs/expC_ar_S${S}_8core.log \
    -o repro_logs/expC_ar_S${S}_8core.csv
done

# C-2：自回归模式 —— 8 核 + N-Eureka（无 NMS，对比 Fig. 8 Plot 3）
for S in 1 8 32 64; do
  python3 deeployRunner_tiled_siracusa_w_neureka.py \
    -t Tests/Models/microLlama/INT8/microLlama${S} \
    --cores 8 --defaultMemLevel L3 --doublebuffer --l1 10000 \
    --profileTiling -v \
    2>&1 | tee repro_logs/expC_ar_S${S}_npu_nowmem.log
  python3 profiling2csv.py repro_logs/expC_ar_S${S}_npu_nowmem.log \
    -o repro_logs/expC_ar_S${S}_npu_nowmem.csv
done

# C-3：自回归模式 —— 8 核 + N-Eureka + NMS (--neureka-wmem)
for S in 1 8 32 64; do
  python3 deeployRunner_tiled_siracusa_w_neureka.py \
    -t Tests/Models/microLlama/INT8/microLlama${S} \
    --cores 8 --defaultMemLevel L3 --doublebuffer --l1 10000 --neureka-wmem \
    --profileTiling -v \
    2>&1 | tee repro_logs/expC_ar_S${S}_npu_wmem.log
  python3 profiling2csv.py repro_logs/expC_ar_S${S}_npu_wmem.log \
    -o repro_logs/expC_ar_S${S}_npu_wmem.csv
done
```
> **排障提示**：CI 中已严格验证过 `microLlama1` 在 `--l1 10000` 下的 `wmem` 双缓冲；若在更大步长（如 `S=32/64`）遇到 CP-SAT 求解 L1 空间不足或超时，可按需调大 `--l1`（例如 `20000` 或 `60000`，Siracusa 真实 L1 为 `256 KiB`）或切换 `--doublebuffer` 为单缓冲对照记录。

#### 数据记录表（实验 C）

| 步长 $S$ | 8 核总周期 | NPU (无 wmem) 总周期 | NPU+NMS 总周期 | NPU+NMS 相对 8 核提速 | NPU+NMS 搬运/编排占比 (%) | NMS 相对无 wmem 降延 (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S = 1` | | | | | | |
| `S = 8` | | | | | | |
| `S = 32` | | | | | | |
| `S = 64` | | | | | | |

---

## 4. 可选参考实验（按需执行）

1. **完整多头 Transformer 模型抽测**（验证更大参数量下的 L3 切块与双缓冲）：
   ```bash
   python3 deeployRunner_tiled_siracusa_w_neureka.py \
     -t Tests/Models/Transformer \
     --cores 8 --defaultMemLevel L3 --doublebuffer --l1 30000 \
     2>&1 | tee repro_logs/opt_transformer_npu.log
   ```
2. **MLPerf Tiny 抽测 1 个 CNN**（仅用于熟悉卷积路径，无需对比 DORY）：
   ```bash
   python3 deeployRunner_tiled_siracusa.py \
     -t Tests/Models/MLPerf/KeywordSpotting \
     --cores 8 --defaultMemLevel L2 --doublebuffer --l1 128000
   ```
3. **对照参考：MemPool + 初代 ITA 跑通记录**（已于 2026-12-21 实测通过：`ICCT_ITA` 0/10 误差，单核配置 `106,353,466 cycles`；无 Tiling）：
   ```bash
   python3 deeployRunner_mempool.py -t Tests/Models/CCT/Int/ICCT_ITA
   ```

---

## 5. 复现进度自检表（对应开题可行性闭环）

- [ ] **环境勾**：进入 `deeploy_main` 容器，跑通 **实验 A** 的 4 种 GEMM 配置，确认数值误差均为 `0` 且看到 N-Eureka + NMS 明显加速。
- [ ] **代码理解勾**：走读 `TEST_SIRACUSA/.../Network.c`，理清 `RequantizedGemmToPwPass`、闭包封装、DMA 双缓冲及 MiniMalloc 地址表的生成结果。
- [ ] **单层 / 并行模型勾**：跑通 **实验 B**（`Integer/Attention` + `microLlama8_parallel`），拿到 `--plotMemAlloc` 静态内存图和 `profiling2csv.py` 逐层耗时表。
- [ ] **瓶颈量化勾**：跑通 **实验 C**（`microLlama{1,8,32,64}`），画出与论文 Fig. 7 / Fig. 8 对应的数据拆解图，量化出 **可优化瓶颈占比（访存等待、非加速算子、串行空闲气泡）**。
- [ ] **理论收益估算勾**：基于实验 B/C 的真实实测 CSV 数据，用阿姆达尔定律 / Roofline 模型估算毕设拟提出优化方法（如跨引擎异步并发、Attention 分块融合、KV Cache 数据流重构）的理论加速天花板。
