# 首层边界采样调节：24轮微调实验

日期：2026-11-25。用户在阅读120步短测结果后要求开展微调实验。本次执行一组24轮训练，检验更长预算下的效果；模型设计沿用已验证的首层stride8采样调节，不再增加变量。

## 初始化与方法

- 从原C21385第37轮`ema.module`与全零`first_sampling_head.projection.weight`开始。直接复用22884的`initial_sampling.pth`所存初值，核对全部原C张量和零空间头；不使用120步末态，不恢复其optimizer/scaler/EMA。
- C仍在1200候选中选300；原query内容、初始参考框、detach、六层G5和DDF关闭设置保留，不启用内容重构。
- C已有`4×3×32`选中边界证据经无仿射LayerNorm及384→48无bias投影，预测`2*tanh`的每轴输入像素位移。仅作用于首层stride8的8头×3点，DN槽位位移为0；不新增证据采样或损失。
- 模型代码与22884冻结版本一致。此前已验证初始12指标精确复现、两步真实定位梯度、DN映射及800尺度显存容量；本次不重复这些预检。正式训练前仍完整验证548图并校验12指标。

## 固定协议

| 项目 | 设置 |
|---|---|
| 预算 | 24轮，每轮404次尝试，共9696次；记录实际更新与跳步 |
| 资源 | 一个节点8GPU，不指定或排除节点 |
| seed | 0 |
| batch | 训练16（每卡2），验证32 |
| 可训练范围 | G5、C前端、新空间头按原生可训练范围联合微调，BN保持eval |
| 学习率 | backbone 1e-5，其余G5 2.5e-5，C前端和空间头1e-3；固定LR |
| 优化 | AdamW，betas=(0.9,0.999)，weight decay=1.25e-4，norm不衰减，clip=0.1 |
| AMP | 初始scale256，growth interval9697，沿用长微调协议，overflow仍会回退 |
| EMA | decay0.999，warmups0；沿用长训练的PairEMA，对原生冻结参数/固定buffer保持精确不变 |
| 增强 | 从epoch0重启既有训练增强与多尺度配置 |

不新增C对照组。训练入口复用既有`g5_pair`长循环，新增明确的`--first-sampling-training`标识；此入口名称来自历史实验，本次只提交采样模型一组。

## 评价及产物

每轮报告AP/AP50/AP75/APs及完整12指标、真实更新数与跳步，保存`best.pth`和`last.pth`（含训练参数与EMA）。第24轮是预先指定终点，最佳轮作为补充结果。

训练完成后自动对末轮EMA做固定权重ON/OFF和分阶段定位检查，复用22884已验证的评估器：共同粗框只匹配一次，比较pre-box、首层G5后框、最终框的IoU、四边误差和小目标改善/退化比例；同时检查筛选/初始输入不变、实际采样位移和跨注意力输出变化。最终指标与几何诊断共同判断收益，不把120步的结果当成收敛结论。

入口：`tools/prepare_boundary_first_sampling_training.py`冻结源码和初值，`slurm_files/run_boundary_first_sampling_training.slurm`依次训练与末轮诊断。文档和结果继续保存在本轮约定目录；不自动commit。

输出目录：`output/g5_boundary_first_sampling_24ep_20261125/`；已提交作业 **22891**。训练入口相关14项局部测试、配置/初值2项测试通过，Slurm语法检查通过。启动前确认3个相关模型文件与22884冻结代码完全相同、全部原C张量一致且新空间头为全零。

启动验证通过：548图初始12项指标与原C的最大差为0，AP=29.7011462068。已观察到14次有效optimizer更新、0跳步，AMP scale256；作业正在训练，尚无完整轮次结果。

后续状态（2026-11-25）：用户要求改做两模型各80轮backbone-only全量训练，22891已取消。保存完成9轮/3636次更新，最佳AP29.755615；取消时轨迹累计3648次，第10轮开头12次更新未保存为完整轮权重。旧结果保留，未用作新实验初值。新计划见[80轮全量训练](sampling_v256_full80_plan_20261125.md)。

产物位置：`source/`为实际冻结源码及配置；`manifest.json`记录来源与预算；`initial_sampling.pth`为全零空间头初值；`results/sampling/`保存每轮`metrics.jsonl`、`status.json`、`best.pth`、`last.pth`和每rank训练轨迹；`final_ema.json`及对应`.pairs.json.gz`为末轮固定权重ON/OFF与阶段几何记录。
