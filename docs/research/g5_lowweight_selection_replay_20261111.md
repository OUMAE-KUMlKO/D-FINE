# 固定低权重B checkpoint的筛选对照

用户批准在同一完整验证集上比较原始Top300和代表性重排，仅进行推理，不训练。

## 固定条件

- 模型：`output/g5_boundary_aux_control_lowweight80_20261110/source/`冻结实现。
- checkpoint：该实验`results/aux_control/best.pth`的`ema.module`，第80轮，记录AP28.482742。
- 数据：同一548张VisDrone验证图，原640×640预处理、类别映射、postprocessor和COCO evaluator。
- 推理：沿用原评估FP32，batch4（与原8卡验证每卡batch一致），`eval()`与无梯度模式。
- 只切换`model.query_force_original_selection`：true为原始类别Top300；false为类别logit＋0.5代表性logit重排。
- 两模式均保留300 query、原始query内容/参考框、六层G5；不改变权重、排序系数或使用GT引导选择。

## 执行与判读

1. 新增独立评估入口，调用冻结源码原有evaluate函数；严格加载同一EMA状态。
2. 先评估原始选择，再评估代表性重排；记录全部COCO指标、图像覆盖和候选替换数量。
3. 检查原始模式复现训练记录，保存重排减原始的成对指标差值。
4. 申请单节点1GPU完成推理，不指定或排除节点，遵守总并发不超过8GPU。

这次评估检验评分头在现有检测器上的直接推理收益，不能替代后续联合训练对照。
不修改原冻结训练源或checkpoint，不提交git commit。

运行目录：`output/g5_lowweight_selection_replay_20261111/`。

## 执行记录

作业号 **21346**，单节点1GPU，不指定或排除节点。
CPU检查已通过：CLI/语法、合成候选检查、冻结源码导入、EMA严格加载，以及548图/batch4的原生评估组件初始化。
入口为`tools/evaluate_boundary_query_selection.py`，已复制到运行目录source/tools。
正式评估结果写入`results/summary.json`及两个模式子目录；启动状态见`results/status.json`，日志为`logs/21346.out`、`logs/21346.err`。

## 完成结果

两模式均完成同一548图验证、顺序一致，所有候选原值检查通过，未执行参数更新。
原始模式AP相对checkpoint训练记录差+0.004661点，以下差值均使用本次同条件原始模式。

| 指标 | 原始Top300 | 代表性重排 | 差值 |
|---|---:|---:|---:|
| AP | 28.487403 | 28.450629 | -0.036774 |
| AP50 | 48.202756 | 48.202268 | -0.000488 |
| AP75 | 28.229007 | 28.175887 | -0.053119 |
| APs | 18.934322 | 18.961047 | +0.026725 |
| APm | 40.274695 | 40.186262 | -0.088433 |
| APl | 60.627965 | 60.523796 | -0.104170 |

代表性重排在全部548图发生候选替换，共20127个；平均每图36.728个（300槽位的12.243%），最多141个。
本次固定checkpoint的直接重排没有带来总体AP收益；AP与AP75略降，APs微增，整体近似持平。不能据此推断重新联合训练必然失败，也不能宣称筛选已经有效。
原始模式/重排模式耗时分别76.04/75.03秒（包含原生评估与候选核对，不作为性能benchmark）。详细证据见运行目录results/summary.json及各模式metrics.json。
