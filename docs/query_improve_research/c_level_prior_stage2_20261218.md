# 分层 C 和 query 可靠性排序的第二阶段长训练

作业 25077 已正常完成。使用一个完整 8 GPU 节点，不指定或排除节点。实验目录为 `/cluster/home/zzy/D-FINE/output/c_level_prior_stage2_20261218/`。基于 [25074 的原状态两轮续训](c_level_resume_20261218.md)和 [25075、25076 的评分对照及跨轮次验证](c_query_prior_20261218.md)启动。以下短试结果均为 VisDrone 验证集 548 图，单位为百分点。

| 比较 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|
| 原训练第 86 轮 EMA |30.35453|50.90484|30.47526|20.96521|
| 同一权重，分层 C |30.43492|51.16490|30.49887|21.08086|
| 同一权重，分层 C 加可靠性分数 |30.47821|51.16804|30.61224|21.15177|
| 25074 续训两轮的原 C 同步对照 NN |30.33193|50.88457|30.39637|20.93017|
| 25074 续训两轮的分层 C，加固定可靠性分数 |30.47412|51.14179|30.67705|21.11312|

历史第 86 轮同权干预为 +0.12367 AP、+0.13698 AP75、+0.18656 APs。续训两轮的组合相比同步原 C 对照为 +0.14218 AP、+0.28068 AP75、+0.18295 APs。两种对照不可互换。五个历史时点平均为 +0.13359 AP、+0.15768 AP75、+0.15993 APs。同一验证集和相近时点可能高度相关。不能把这个组合的收益全部归于选择，也不能据此声称超过归档模型。长训练结果见下文。

## 实际协议

- 取原训练 `g5_wide_evidence_full120_20261209/results/epoch_072.pth`，恢复第 72 轮结束的原始权重、EMA、优化器、AMP scaler、调度器和各 rank 已保存的随机状态。仅将原始初始化文件用于构造对象，不重新做前 72 轮。在原 120 轮时钟上续训内部 epoch 72 到 119，共 48 轮，19,392 次尝试。原训练到这里为 29,088 次尝试、29,079 次成功、9 次跳步。全局 batch 16、SyncBN、AMP、EMA、原余弦衰减。原文件未保留 worker 内部状态。
- 强增强停止后输入保持 640×640。C 原 1,200 候选池和正常监督不变。按 [25052 分层规则](c_level_selection_20261218.md)选择 300 个身份，同步获取内容、参考框和有梯度的 Q 证据。保留完整 Q 空间采样和显式边界条件内容重构、六层共享宽带 G5，DDF 关闭。
- 训练不加末层排序标量。验证分别记录 raw、EMA 在分层选集上的完整指标，以及在同一选集加六项读出的指标。六项只取入选时的原分数、类别间隔、粗框像素宽高对数、来源层两项标记。原 LQE 保留，最终排序时将标量加到该 query 的各类 logits。这个读出不改变边界框或 query 内类别顺序，但影响绝对置信度。它没有额外的边界特征；边界证据用于原 C 评分及分层移出风险。
- 分层静态风险系数和六项读出均来自前次训练的训练集拟合，固定不再训练，不能称为没有先前模型信息的从零独立重复。未使用验证 GT 作为在线输入。每轮按加读出后的 AP 选择 best_raw 和 best_ema，同时保存每轮完整状态。归档与终极消融未变。

## 复查入口

- 冻结源为 `source/tools/train_c_level_stage2.py`、`source/tools/train_c_level_resume.py`、`source/tools/train_c_level_adaptation.py`、`source/tools/evaluate_c_prior_transfer.py`。配置 `source/configs/query_research/g5_c_wide_evidence_full120.yml`，系数 `source/configs/query_research/c_level_static_risk_25047.json` 和 `source/prior.pt` 中 native 列的前六项。启动脚本为 `source/slurm_files/train_c_level_stage2.slurm`。
- 用 `results/initial.json` 核对第 72 轮未干预 EMA。按 `results/status.json`、`results/metrics.jsonl` 及 Slurm 状态确认进度。每轮 `metrics.coco_eval_bbox`、`raw_metrics.coco_eval_bbox` 为含可靠性排序的结果，`level_only.ema` 和 `level_only.raw` 是同权分层对照。权重自身不包含动态选择和排序的执行逻辑，直接通过普通模型入口评估不会得到相同结果。复核时用冻结脚本中的 `with_prior` 和 `measure`。


## 25077 完成结果

单节点 8 GPU 用时 5 小时 21 分 43 秒，退出 0。第 73 至 120 轮共 48 条完整记录，续训阶段成功 19,382 步，AMP 跳步 10 次。以完成轮次标注，以下为 EMA。第 85 轮的两行使用同一份权重和同一选集。

| 方案 | 轮次 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|---:|
| 原始模型最佳 AP | 86 | 30.35453 | 50.90484 | 30.47526 | 20.96521 |
| 原权重直接分层并加排序 | 86 | 30.47821 | 51.16804 | 30.61224 | 21.15177 |
| 续训后只用分层 | 85 | 30.42112 | 51.18072 | 30.49217 | 21.00064 |
| 续训组合最佳 AP | 85 | 30.47181 | 51.15816 | 30.59300 | 21.07361 |
| 续训组合最佳 AP75 | 89 | 30.41248 | 51.11781 | 30.61861 | 21.19430 |
| 续训组合最佳 APs | 92 | 30.37013 | 51.02178 | 30.54081 | 21.24236 |
| 续训组合末轮 | 120 | 27.48850 | 47.22576 | 27.12348 | 19.12893 |

相对原始最佳 AP，续训最佳高 0.11727 AP、0.11774 AP75、0.10840 APs。第 85 轮六项排序单独贡献 +0.05069 AP、−0.02255 AP50、+0.10084 AP75、+0.07297 APs。排序不改变任何框，AP75 改善不能解释为回归误差下降。第 80 至 90 轮组合在 AP、AP75、APs 上逐轮高于原始同轮，均值分别高 0.14154、0.14308 和 0.16664。

在第 80、84、86、88、90 轮，固定相同的分层加排序策略，续训相对直接使用原权重平均为 +0.01117 AP、−0.04118 AP75、+0.01434 APs。没有稳定的额外训练收益。保留第 85 轮 `results/best_ema.pth` 中的 `ema.module`。后续优先同时检查原第 86 轮与本次第 85 轮，避免只对单一权重优化。

## 仓库入口

在已安装完整 Q、已加载 EMA 并设置为 FP32 eval 的 640×640 模型上，继续沿用宽带 G5 的执行上下文。分层选择与排序开关的最小示例为

```python
import torch
from tools.c_level_query_prior import level_c_with_prior
from tools.train_g5_wide_evidence_full120 import wide_training_context

with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False), level_c_with_prior(model):
    outputs = model(images)
```

[入口](../../tools/c_level_query_prior.py)从仓库直接读取[六项系数](../../configs/query_research/c_query_prior_25075.json)，与 25075 的 native 列逐项相同。只用分层选集时用 `level_c_selection(model)` 替换最后一个上下文。两者均不更改默认模型。另附[训练集拟合入口](../../tools/evaluate_c_query_prior.py)、[第二阶段训练入口](../../tools/train_c_level_stage2.py)及对应 Slurm 脚本。新提交时将冻结源码中的训练辅助函数收进第二阶段训练脚本，原实验目录保持不动。
