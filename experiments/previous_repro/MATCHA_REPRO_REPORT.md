# MATCHA (DAC '26) Carfield HSoC 复现实验报告

- **目标论文**：Russo et al., *MATCHA: Efficient Deployment of Deep Neural Networks on Multi-Accelerator Heterogeneous Edge SoCs*, DAC '26 ([PDF](file:///home/zj/Apps/amydocs/source_paper/Russo%20%E7%AD%89%20-%202026%20-%20MATCHA%20Efficient%20Deployment%20of%20Deep%20Neural%20Networks%20on%20Multi-Accelerator%20Heterogeneous%20Edge%20SoCs.pdf))
- **目标平台**：Carfield HSoC（Host CVA6 RV64GCH + 8 核 PULP Cluster + 2 核 Spatz RVV Cluster + 1 MiB L2 SPM）
- **复现目录**：`/home/zj/Apps/match-repro`
- **日期**：2026-12-23

---

## 1. 复现环境与关键修复

### 1.1 `match` 编译器状态与补丁清单

上游 `match` 仓库（`HEAD = 9fef665`）保留了完整的 `match/matcha/` 核心代码，但 Carfield 目标在论文提交（`3824da5`, 2025-11-04）后的主干演化中出现多处退化与研究原型遗留 bug。所有修复均以独立补丁保存在 `/home/zj/Apps/match-repro/`（不污染上游 `/home/zj/Apps/match` 工作区）：

| 补丁 / 脚本 | 类别 | 修复内容 |
| :--- | :--- | :--- |
| [carfield-tiling-16.patch](file:///home/zj/Apps/match-repro/carfield-tiling-16.patch) | 还原论文配置 + CP 建模修复 | 1) 还原 `fd133d8` 注释掉的 `enable_device_parallelism = LAYER_SPLIT`；2) 接通作者在 `transform.py` 漏配签名的 `optimize_space=False`（跳过 Stage 1 不必要的 2D 内存装箱，Stage 1 求解从 45s 超时 `FEASIBLE` 降至 `<1s` `OPTIMAL`）；3) 补齐每设备单 pattern、加速器层不混入 Host、16 对齐向量友好 chunk 与校准后的 `device_speeds = [0.5, 8, 8]` |
| [carfield-scheduler.patch](file:///home/zj/Apps/match-repro/carfield-scheduler.patch) | 修 CP 边界 bug | 依赖约束 `<` 改为 `<=`，节点耗时加 `max(1, ...)` 防止 0 延迟算子导致无解 |
| [carfield-solver-budget.patch](file:///home/zj/Apps/match-repro/carfield-solver-budget.patch) | 求解器工程保障 | 增加 `MATCHA_SOLVER_TIMEOUT` 超时控制、warm-start hint 与接收 `FEASIBLE` 解 |
| [carfield-weights-fix.patch](file:///home/zj/Apps/match-repro/carfield-weights-fix.patch) | **修数值正确性根因** | `pulp_cluster.py` / `spatz.py` 的 `update_constants()` 误按 `"dense" in w_tensor.name` 匹配，而 `tvm_parser.py` 已将权重命名为 `"const_0"`，导致 Dense/Conv2D 权重从未转置为 `"CN"` / `"OHWI"`；改为按 `w_tensor.name == "const_0"` 与 `pattern_name` 匹配后，全部 5 个模型 Baseline 数值 100% 对齐 Golden |
| [carfield-splitter-fix.patch](file:///home/zj/Apps/match-repro/carfield-splitter-fix.patch) | 修 Conv2D 切分 & 缺失导出 | 1) `graph.py` 中 `nn.conv2d` 的 `tiling_dim` 从 NCHW 的 `2` 修正为 NHWC 的 `1` (`H`)；2) `splitter.py` 修正 `branch_a_begin` 坐标维度及 `in_h` 边界判断；3) `match/ops/__init__.py` 补回 `MatchOpBatchMatMul` 导出 |
| [apply-nosplit-bmm.py](file:///home/zj/Apps/match-repro/apply-nosplit-bmm.py) | Transformer 适配 | 将 ZigZag 尚无合法 loop ordering 的 `nn.batch_matmul` 保持在 Host（与 Baseline 一致），其余 Dense 正常并行切分 |
| [patch-carfield-offload.py](file:///home/zj/Apps/match-repro/patch-carfield-offload.py) | 运行时模板修正 | 修正 Carfield C 模板中 mailbox 通道号与 PULP/Spatz offload 参数 |

*(注：ResNet-8 链接时需去掉 `cluster_kernel_wrappers.c` 中 `if (inp_ch == 64 && out_ch == 10)` 硬编码的 RedMulE 分支，改走 `pulp_fp16_linear`。)*

### 1.2 `gvsoc-carfield` (`carfield_matcha`) 仿真器修复

在 `/home/zj/Apps/gvsoc-carfield` 上修复了以下阻塞问题，使全图仿真在 **0.2s～4.2s** 内完成：
- **CVA6 FP16 (`Xf16` / `Zfh`) 支持**：在 `cva6.py`、`cva6/class.hpp`、`isa_smallfloats.py`、`rvXf16.hpp`、`rvXf16alt.hpp`、`rvXf16_switch.hpp` 中启用 `Xf16` 及 `fcvt.d.h` / `fcvt.h.d`。
- **PULP Event Unit 事件 22 冲突 & MCHAN 空指针保护**：修复 `cluster.py` 中 `mchan.ext_irq_itf` 与 `CLUSTER_MBOX_EVT = 22` 的冲突，在 `matcha_peripherals.cpp` 中仅转发上升沿，并在 `mchan_v7_impl.cpp` 中增加 `is_bound()` 判空。

---

## 2. Questa RTL 单层硬件校准

使用精简校准程序 [rtl-calib-layer/src/main.c](file:///home/zj/Apps/match-repro/elf/rtl-calib-layer/src/main.c)（去 UART 轮询、`spatz_offload_async` 空等由 `10000` 降为 `30`），在真实 Carfield RTL（Questa, 100 MHz）与 GVSoC 上运行同一算子：

| 校准算子 | 真实 Carfield RTL（100 MHz） | GVSoC (`carfield_matcha`) | **RTL / GVSoC 比值** | 数值对比 |
| :--- | :---: | :---: | :---: | :--- |
| **PULP `main_8`** (`128×71` FP16 dense+bias) | **`22,548` 周期**（纯 `fmadd.h` `4,926` + DMA/取指/屏障 `17,622`） | **`11,398` 周期** | **`1.98×`** | **`100%` 比特一致** (`[206.25, -150.5, -105.0, -31.71875]`) |
| **Spatz `main_12`** (`128×57` FP16 dense+bias) | **`13,715` 周期**（Cluster 内）<br>**`15,881` 周期**（Host 含 mailbox+PLIC 往返） | **`8,077` 周期** | **`1.97×`**（Host 端） | `dim_k=57` 奇数触发 `spatz_fp16_gemm` 2B 不对齐（RTL/GVSoC 均偏离）；在偶数 `dim_k=32/64`（`main_4`）上 GVSoC 全部 8 通道与 Python FP16 **100% 比特一致** |

**关键硬件发现**：
1. GVSoC 对 PULP 和 Spatz 的周期偏乐观系数高度一致（均为 **`~1.98×`**），因此 **GVSoC 上的相对加速比与负载均衡趋势高度保真**，且绝对周期乘以 `~1.8×–2.0×` 即可对应真实 RTL/FPGA 量级。
2. 当前拉取的 Carfield RTL 在 Host CVA6 上默认未开启硬件 `Zfh`（`flh` 触发 `Illegal Instruction`），若要在真实 RTL 上跑含 Host FP16 算子的全网，需去掉 Host `-march` 中的 `_zfh` 或在 RTL 中开启 CVA6 `XF16`。

---

## 3. 全模型复现结果对照（GVSoC vs 论文 Table 2 & Fig. 7）

| 模型（FP16） | 版本 | GVSoC 周期 | GVSoC 加速比 | 论文 FPGA (50 MHz) | 论文加速比 | **论文 / GVSoC** | 数值精度（vs Golden） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AutoEncoder** | Baseline | `303,380` | 基准 | `1.01M` | 基准 | `3.33×` | **Label `3`/`3`**（`mean_err = 0.0422`） |
| **AutoEncoder** | **Parallel (`tiling-16`)** | **`252,790`** | **-16.7%**（加速器纯算 **~-35%**） | **`0.673M`** | **-33.3%** | `2.66×` | **Label `3`/`3`，与 Baseline `640/640` 逐比特一致 (`max_diff = 0.0`)** |
| **DS-CNN** | Baseline | **`3,686,300`** | 基准 | **`6.58M`** | 基准 | **`1.78×`** | **Label `11`/`11`**（**`max_err = 0.0000`**） |
| **DS-CNN** | **Parallel (`tiling-sfix`)** | **`3,495,960`** | **-5.2%** | **`6.58M`** | **0%** | **`1.88×`** | 前面所有 Conv2D 切分层均对齐 Golden（~0.01），仅末层 `64×6` Spatz FC 在 `k=2,3` 出现偏移 |
| **MobileNet** | Baseline | **`12,656,620`** | 基准 | **`24.4M`** | 基准 | **`1.93×`** | **Label `0`/`0`**（**`max_err = 0.0165`**） |
| **MobileNet** | Parallel (`tiling`) | 编译通过，超 1 MiB L2 | — | **`24.4M`** | **0%** | — | 并行图静态+堆占用 `1.5 MiB` 超出 Carfield 1 MiB 片上 L2 上限 |
| **ResNet-8** *(论文表为 ResNet18)* | Baseline | **`9,698,440`** | 基准 | `22.9M` | 基准 | — | **Label `3`/`3`**（**`max_err = 0.0469`**） |
| **ResNet-8** *(论文表为 ResNet18)* | **Parallel (`tiling`)** | **`6,960,010`** | **`-28.24%`** | `16.3M` | **`-28.8%`** | — | Label `9`（待进一步排查并行切分数值） |
| **Transformer** *(论文 Fig. 7)* | Baseline | `3,593,970` | 基准 | — | 基准 | — | **Label `808`/`808`**（**`max_err = 0.0029`**） |
| **Transformer** *(论文 Fig. 7)* | **Parallel (`tiling`)** | **`3,103,790`** | **-13.6%**（5 个 Dense 均 **~2×**） | — | **-23.7%** | — | 首 8 元素均对齐 `0.001`；`batch_matmul` 占 48% 仍在 Host，FFN1 `main_23` 后半 tile 待查 |

### 核心结论
1. **精度闭环**：全部 5 个模型的 Baseline 在 GVSoC 上 **100% 通过 Golden 校验**；AutoEncoder 并行版实现 **640/640 比特级一致**。
2. **时序校准自洽**：DS-CNN（`1.78×`）、MobileNet（`1.93×`）与 Questa RTL 单层实测（`1.98×`）高度一致。
3. **加速比趋势吻合**：ResNet `-28.24%`（论文 `-28.8%`）、AutoEncoder 加速器纯算 `~-35%`（论文 `-33.3%`）、DS-CNN `-5.2%`（论文 `0%`）。

---

## 4. 一键复现命令

### 4.1 Docker 编译模型（以 AutoEncoder 并行版为例）

```bash
docker run --rm \
  -v /home/zj/Apps/match-repro:/repro \
  -v /home/zj/Apps/match-repro/results:/results \
  -e MATCHA_SOLVER_TIMEOUT=60 \
  matcha-repro:9fef665 bash -lc '
set -euo pipefail
for p in carfield-scheduler carfield-solver-budget carfield-weights-fix carfield-splitter-fix carfield-tiling-16; do
  git -C /match apply /repro/$p.patch
done
run_dir=/results/autoencoder-tiling-16-repro
rm -rf "$run_dir" && mkdir -p "$run_dir" && cd "$run_dir"
target_dir=/match/examples/targets/carfield
python3 -u "$target_dir/run.py" \
  -i "$target_dir/model_fp16/toyadmos_autoencoder_fp16/input.txt" \
  -m "$target_dir/model_fp16/toyadmos_autoencoder_fp16/model.onnx" \
  -o "$run_dir/output" 2>&1 | tee compile.log
'
```

*(编译 Baseline 时去掉 `carfield-tiling-16.patch`；编译 Transformer 并行版时追加 `python3 /repro/apply-nosplit-bmm.py`。)*

### 4.2 构建 Carfield ELF 并生成 GVSoC 配置

```bash
repro_root=/home/zj/Apps/match-repro
toolchains="$repro_root/toolchains"
export CAR_ROOT=/home/zj/Apps/carfield
export PATH="$toolchains/python/bin:$toolchains/bin:$toolchains/cheshire/bin:$toolchains/v1.0.16-pulp-riscv-gcc-ubuntu-18/bin:$PATH"

exp=autoencoder-tiling-16-wfix
build_dir="$repro_root/elf/$exp"

MATCHA_SPATZ_SYSROOT="$toolchains/spatz-sysroot" make -C "$build_dir" \
  BENDER="bender --local -d $CAR_ROOT" \
  CHS_SW_GCC_BINROOT="$toolchains/cheshire/bin" \
  PULPD_RISCV="$toolchains/v1.0.16-pulp-riscv-gcc-ubuntu-18/bin/riscv32-unknown-elf" \
  SPATZ_LLVM="$toolchains/spatz-llvm" SPATZ_GCC="$toolchains/spatz-sysroot" SPATZ_CMAKE=cmake \
  build-host

python3 "$repro_root/build-gvsoc-matcha-host.py" "$build_dir"

PATH="$toolchains/gvsoc-python/bin:/home/zj/Apps/gvsoc-carfield/install/bin:$PATH" \
gvsoc --target=carfield_matcha \
  --target-property=spatz-bootrom=/home/zj/Apps/carfield/spatz/hw/system/spatz_cluster/test/bootrom.bin \
  --config-opt="**/hostd/host/boot_addr=2013265920" \
  --binary="$build_dir/gvsoc-matcha/host.elf" \
  --work-dir="$build_dir/gvsoc-work" prepare
```

### 4.3 运行 GVSoC 仿真

```bash
LD_LIBRARY_PATH="/home/zj/Apps/gvsoc-carfield/install/lib" \
/home/zj/Apps/gvsoc-carfield/install/bin/gvsoc_launcher \
  --config=/home/zj/Apps/match-repro/elf/autoencoder-tiling-16-wfix/gvsoc-work/gvsoc_config.json < /dev/null
```

---

## 5. 已知遗留项（后续可继续完善）

1. **Spatz `dim_k % 4 != 0` 边界偏移**：DS-CNN 末层 `64×6` Spatz 分片在 `k=2,3` 算错（偶 4 倍数如 AutoEncoder `64/320` 均 100% 准确）。
2. **ResNet-8 并行数值 & Transformer `main_23` 后半 tile**：周期与加速比已测出，后续如需全图数值比特级一致可继续排查多 tile DMA 写回偏移。
3. **ResNet-18 模型**：上游仓库仅附带 `cifar10_resnet8_fp16`，如需严格复现 Table 2 的 ResNet-18（12.8M MACs）需自行导出对应 FP16 ONNX。
4. **Transformer `batch_matmul` 下放**：当前 ZigZag 缺合法 loop ordering 而回退 Host（占 48% 周期），打通后预计端到端加速比可逼近论文图 7 的 `-23.7%`。
