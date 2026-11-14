# G5 与原生 D-FINE 续训结果汇总（2026-11-14）

原 G5 A 已提供同初值、同续训协议的对照：前31轮 B 的最佳 AP 比 A 高0.055280，第31轮仅高0.008075，末轮 APs 低0.005601。当前单种子结果没有显示候选池监督策略稳定、实质性的独立增益，但也不能据此断言其真实效果严格为零。原生 D-FINE 自身续训最佳 AP 提高0.570649，进一步说明续训协议本身可以改善分数。

本文仅汇总已有日志，没有新增训练、重评估或修改权重。原始逐轮指标以各实验的 `metrics.jsonl` 为准；AP/APs 均为百分制，轮次从1计，最佳轮按 AP 选取，APs 为同一 checkpoint 的值而非单独的 APs 峰值。

## 1. 训练协议及可比范围

- A/B/C/C2 都从同一个已训练六层固定带宽 G5 checkpoint 的 `ema.module` 初始化；每边33 bins、5×7条带、64通道门控、DDF=0、300个 decoder query 保持。来源记录 AP29.2134765，本轮实际初始 AP约29.182908；增量以本轮初始评估为准。A 的初值与其他组仅有约0.000004 AP的数值差。
- A 保留原生 Top300 encoder 辅助监督及原匹配/归一化；B 使用1200候选池监督，encoder 框损失改为自身 Hungarian 匹配和 GT 数归一化，只有被选池匹配映射进 decoder 的跨层匹配并集。B不是只扩大候选数。C在B上增加边界评分；C2再使边界证据受候选 query 条件门控。它们的筛选均不读取 GT。
- 原生 D-FINE 使用其自己的归档 checkpoint/source，保留 DDF=1.5，无G5条带分支；历史标注保留ID0，与G5归档口径不同。因此它主要用于比较自身续训前后，不能把其与G5的绝对AP差当作纯结构或DDF效果。
- 共同采用 seed0、8GPU、总batch32、AdamW固定学习率：backbone `1e-5`，encoder/decoder/G5 `2.5e-5`；C/C2新前端为 `1e-3`。非归一化参数weight decay `1.25e-4`，norm不衰减；AMP、FP32 criterion、全局梯度裁剪0.1。
- 只加载模型权重，**重新创建 optimizer/scaler/EMA**，EMA decay=0.999、warmups=0；不恢复原训练的优化器或调度进度。增强及多尺度从续训epoch0重新开启，停止阈值保持72，不执行阶段checkpoint回载。这里是改变学习率、重新设置优化状态及EMA并重启增强的微调协议，不能描述为原80轮训练仅机械增加若干epoch。
- A和baseline计划32轮，B/C/C2计划80轮；本表强基座各组均未到epoch72，因此未经历末段停止增强。A、B、C、C2训练长度不同，不能直接用各自全程最高值主张某结构更优。

## 2. 全部已完成验证轮

| 组 / 作业 | 初始 AP / APs | 完整轮数 / 状态 | 最佳轮 | 最佳 AP / 同轮 APs | 最后完整轮 AP / APs |
| --- | --- | --- | ---: | --- | --- |
| 原 G5 A / 21509 | 29.182911 / 19.684765 | 31 / CANCELLED | 9 | 29.594480 / 20.180840 | 29.572167 / 20.430831 |
| 原生 D-FINE / 21617 | 28.119640 / 18.497119 | 32 / COMPLETED | 27 | 28.690288 / 19.189293 | 28.653853 / 19.189206 |
| 全池监督 B / 21385 | 29.182908 / 19.684765 | 32 / 提前停止 | 10 | 29.649761 / 20.212831 | 29.632127 / 20.465287 |
| 边界评分 C / 21385 | 29.182908 / 19.684765 | 51 / 提前停止 | 37 | 29.701146 / 20.441907 | 29.584957 / 20.460153 |
| 条件门控 C2 / 21501 | 29.182908 / 19.684765 | 59 / 取消 | 47 | 29.712571 / 20.626273 | 29.644119 / 20.815525 |

**状态修正：** Slurm 已确认 A 作业21509为 `CANCELLED`，`metrics.jsonl`只有31条完整轮记录；其 `status.json`仍为陈旧的 `training`，不能据此认为还在训练或已经完成32轮。baseline作业21617已 `COMPLETED`，确有32条完整记录。B/C/C2分别只计32/51/59轮，不计中断的下一轮。

## 3. 统一前31轮比较

共同观察窗口取五组完整轮数的最小值31。窗口最佳比较给予相同选checkpoint机会；末轮比较固定在第31轮。baseline列在表中供预算核对，不用于隔离G5结构收益。

| 组 | 前31轮最佳轮 | 窗口最佳 AP / 同轮 APs | 第31轮 AP / APs |
| --- | ---: | --- | --- |
| 原 G5 A | 9 | 29.594480 / 20.180840 | 29.572167 / 20.430831 |
| 原生 D-FINE | 27 | 28.690288 / 19.189293 | 28.656578 / 19.166539 |
| 全池监督 B | 10 | 29.649761 / 20.212831 | 29.580242 / 20.425230 |
| 边界评分 C | 20 | 29.618710 / 20.256071 | 29.535013 / 20.278077 |
| 条件门控 C2 | 10 | 29.566617 / 20.204082 | 29.559310 / 20.267674 |

- **B相对A：** 窗口最佳差为 +0.055280 AP / +0.031991 APs；第31轮差为 +0.008075 AP / −0.005601 APs。A自身最佳较初始提高0.411569 AP，B提高0.466853；不能再把B全部提升归给全池监督。这个对照检验的是池监督及匹配/归一化整套改变，未拆开候选数的作用。
- **C相对A：** 窗口最佳差为 +0.024230 AP / +0.075231 APs，第31轮为 −0.037154 AP / −0.152754 APs。C相对B的窗口最佳AP差为 −0.031051。当前结果不支持边界评分带来稳定收益。
- **C2相对A：** 窗口最佳差为 −0.027864 AP / +0.023242 APs，第31轮为 −0.012857 AP / −0.163157 APs。C2的59轮峰值29.712571不能与A31轮峰值直接当作同预算收益；C2比C更长训练的峰值差也不能单独证明门控有效。
- **baseline自身：** 完整32轮最佳较初始提高 +0.570649 AP / +0.692174 APs，第32轮AP仍为28.653853。续训收益不只发生在G5或1200候选监督模型上。
- 当前为单种子、单条训练轨迹。接近的分数支持“尚未证明稳定独立收益”，不支持“辅助监督效果严格为零”，也不支持按全程峰值排序宣布新增模块有效。

## 4. 权重、源码与原始日志定位

四个G5组共同初始化权重（加载 `ema.module`，不恢复optimizer）：

```text
/cluster/home/zzy/D-FINE/desired_results/desired_results_12floor/visdrone_g5_no_distill_6gpu_20261019_232603/results/best_stg2.pth
```

原生D-FINE初始化权重：

```text
/cluster/home/zzy/D-FINE/desired_results/visdrone_dfine_ddf_on_seed0_ap28.1196/training/best_stg2.pth
```

各组实际运行源码为下列 `source/`，其中展开配置即训练读取的配置；根目录 `manifest.json` 记录来源和协议，`submission.json` 记录作业。结果目录中的 `best.pth` 对应全程按AP选择的最佳轮，`last.pth` 对应最后完整轮，均不是“前31轮最佳”专用文件。

### 原 G5 A（作业21509）

```text
源码：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/source
配置：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/source/configs/g5_reference.yml
标准输出：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/logs/21509.out
标准错误：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/logs/21509.err
初始指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/results/g5_reference/initial_metrics.json
逐轮指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/results/g5_reference/metrics.jsonl
状态记录：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/results/g5_reference/status.json
最佳权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/results/g5_reference/best.pth
最后权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_native_control32_20261113/results/g5_reference/last.pth
```

### 原生 D-FINE（作业21617）

```text
源码：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/source
配置：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/source/configs/dfine_baseline_control32.yml
标准输出：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/logs/21617.out
标准错误：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/logs/21617.err
初始指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/results/dfine_baseline/initial_metrics.json
逐轮指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/results/dfine_baseline/metrics.jsonl
状态记录：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/results/dfine_baseline/status.json
最佳权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/results/dfine_baseline/best.pth
最后权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/dfine_baseline_control32_20261113/results/dfine_baseline/last.pth
```

### 全池监督 B（作业21385）

```text
源码：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/source
配置：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/source/configs/b_pool_control.yml
标准输出：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/logs/21385.out
标准错误：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/logs/21385.err
初始指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/b_pool_control/initial_metrics.json
逐轮指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/b_pool_control/metrics.jsonl
状态记录：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/b_pool_control/status.json
最佳权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/b_pool_control/best.pth
最后权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/b_pool_control/last.pth
```

### 边界评分 C（作业21385）

```text
源码：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/source
配置：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/source/configs/c_boundary_score.yml
标准输出：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/logs/21385.out
标准错误：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/logs/21385.err
初始指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/c_boundary_score/initial_metrics.json
逐轮指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/c_boundary_score/metrics.jsonl
状态记录：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/c_boundary_score/status.json
最佳权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/c_boundary_score/best.pth
最后权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112/results/c_boundary_score/last.pth
```

### 条件门控 C2（作业21501）

```text
源码：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/source
配置：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/source/configs/c_boundary_score.yml
标准输出：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/logs/21501.out
标准错误：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/logs/21501.err
初始指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/results/c_boundary_score/initial_metrics.json
逐轮指标：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/results/c_boundary_score/metrics.jsonl
状态记录：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/results/c_boundary_score/status.json
最佳权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/results/c_boundary_score/best.pth
最后权重：/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score_c2_query_gate80_20261113/results/c_boundary_score/last.pth
```

## 5. 弱基座记录与研究结论

早期AP28.518593归档基座的C完成80轮，最佳第42轮AP29.111530/APs19.747084，最后28.379489/19.575359；B仅6轮，最佳/最后28.771218/19.299657。二者前6轮最佳AP差仅 +0.004939（C−B），末轮差 −0.031679。上述数值沿用[候选池监督文档](g5_encoder_pool_supervision_20261113.md)，不与本轮较强初始化混合归因。

目前可以明确的是：新微调协议带来的收益需要先由原模型对照扣除；补齐A后，B相对A的独立优势仍很小且末轮未表现出APs增益。1200候选监督仍可作为研究实现和训练配套记录，现有证据不足以把它列为已验证的论文性能创新。边界评分与query条件门控也尚未在共同31轮窗口中超过这个限制。下一方案的动机应立足已完成的诊断证据，不能把这些全程峰值当作已确认结构增益。

相关记录：[baseline续训协议及结果](dfine_baseline_continuation32_20261113.md)、[1200候选监督机制及文献定位](g5_encoder_pool_supervision_20261113.md)、[C2定义](g5_boundary_score_c2_20261113.md)。
