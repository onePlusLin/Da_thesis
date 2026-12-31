# 第三章 Regor 方法复核与补充实验

[审阅意见](/home/zj/Apps/Da_thesis/docs/notes/第三章_Regor优化方法独立复核.md) · [图表](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/review.svg) · [版本记录](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/versions.json)

原始数据来自[8 项消融](/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/regor_multimodel_opt/fvp_ablation_8models_u85_256_384kb.csv)、[硬件扫描](/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/regor_multimodel_opt/fvp_cross_hardware_sweep.csv)和[大图诊断](/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/regor_multimodel_opt/diag_large_models_1mb_2mb_3840kb_fvp.csv)。复核使用 [Regor 补丁](/home/zj/Apps/Da_thesis/experiments_deeploy_ethosu/executorch_ethosu/regor_multimodel_opt/regor_opt_5passes.patch)和对应的上游提交。这里区分重读旧日志、重新编译与新增 FVP 模拟。主表和大图的模拟周期来自已有日志。

R 为 RESCALE，D 为 REDUCE，P 为 PACK，C 为 CASC。RDPC 是原文的四项全开，FOLD 默认关闭。静态表中 upstream 指没有补丁的 Regor，base 指有补丁且所有开关关闭，off 后缀表示额外禁用级联。对主表 8 项逐一核对了 upstream 与 base。周期加速比取同图基线除以候选再求几何平均。模拟 PMU 外部拍数取事件 85 与 91 之和，片上拍数取事件 166 与 172 之和。Vela 的 dram 列为编译估算字节数，不能与总线拍数互换。

## 数据索引

| 表 | 含义 |
|---|---|
| [记录](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/checked.csv)与[程序](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/plans.csv) | 主表 40 行、跨硬件 36 行和大图 63 行，共 139 行。119 份不同的原始日志，其中大图 43 份。相同配置的委托内容、图和输入一致时复用记录，measured_path 是日志来源。 |
| [编译结果](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/ablate.csv)与[成对差异](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/contrasts.csv) | 8 图 ×（16 组开关 + 上游 + 禁用级联）共 144 次编译。每个开关固定其他三项，共 64 对比较。changed 为空表示所列指标无变化。 |
| [大图](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/large.csv)、[编译](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/big_grid.csv)与[形状](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/shapes.csv) | 21 组、每组 6 种编译策略。delta_cycles_pct_vs_RD 的分母为 RD，正值表示变慢。ext_change_pct_vs_base 的分母为原始基线。形状来自四项全开的调度输出。 |
| [独立交叉实验](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/factorial.csv)与[汇总](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/factorial_summary.csv) | 5 图 × 4 档 × 2 方案，再加 5 个 D 单开方案，新增 45 次 FVP。固定每图权重与 NumPy 随机种子 42 的 INT8 输入，检查输出与 TOSA 参考的原始字节。两种预算共用 512 KiB 执行器。 |
| [穷举](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/pairs.csv)、[独立归约](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/micro.csv)与[因子枚举](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/factors.csv) | 3 套量化参数，每套 65,536 个输入对、3 个实现。report_R 为历史双乘法，revision_R 为新版单乘法。归约另测 6 种长度，对 5 种可拆长度枚举 19 个候选，chosen 表示启发式的原始选择。 |
| [含残差 FFN](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/residual.csv)和[旧压力图](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/legacy_ffn.csv) | 辅助实验，含相同命令复用的记录。用于核对第 2.2 节的归因。旧版 P 与新版 P 规则不同。 |

[输入归档](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/inputs.zip)含复核时的正文、补丁、原始三张表、导出脚本、额外配置和 8 份 TOSA 图。[证据归档](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/evidence.zip)保留原日志与输出、45 次新模拟的日志与输出、形状摘录、跟踪统计和辅助实验材料。归档内 extra 目录的早期报告和脚本仅用于追溯版本，不参与最新版主表汇总。原始路径中含有临时目录，离线校验直接读取归档。

## 验证与重跑

使用系统 Python 直接校验归档、计数器、输出、命令流摘要、成对差异和交叉表，不依赖原缓存。校验新增实验时对照运行时记录的 TOSA 参考摘要。不要加 -O。

```bash
/usr/bin/python3 -B /home/zj/Apps/Da_thesis/experiments/regor_ch3_review/reproduce/check.py
```

用本机已有 ExecuTorch Python 3.12 环境、Vela Git 对象、CMake 与 Ninja 重建上游和补丁版，在新临时目录中运行 144 次编译，对比两份 CSV 的 SHA-256。脚本不会安装包或修改工作树。

```bash
/home/zj/Apps/executorch/.venv/bin/python -B /home/zj/Apps/Da_thesis/experiments/regor_ch3_review/reproduce/replay.py
```

为上一条命令追加 `--fvp --jobs 3` 可再运行 45 次交叉实验，要求本机保留[版本记录](/home/zj/Apps/Da_thesis/experiments/regor_ch3_review/versions.json)中的 Arm FVP、执行器、依赖和脚本。追加 `--archives` 可从 /tmp/fvp_full_suite 与 /tmp/fvp_large_models_diag 的完整原缓存重新解析三组数据，并重编译 126 个大图方案。后一个选项依赖未打包的大图和程序文件。重跑结果在命令打印的新临时目录中。复现脚本不负责重新生成原作者的所有 FVP 实验或历史微基准。

FVP 周期是模拟计数。每图每档固定一个测试输入，数值一致性限于所测条件。没有测量真实芯片延迟、全应用吞吐、功耗、能量或任务精度。
