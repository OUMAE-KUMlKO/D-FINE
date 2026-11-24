# 固定尺度规则在最终轮权重上的复核

日期：2026-11-20。用户批准按上一轮建议继续推进。

## 预先固定的比较

22366在两个seed的最佳第4轮EMA上比较了16/24/32输入像素阈值，只有32像素同时提升两个seed的AP/AP75/APs，平均AP增益约0.02个百分点。本轮检查这一规则是否仅适用于最佳检查点。

选择22335/seed0和22354/seed1已保存的最后第5轮`last.pth`，严格加载各自`ema.module`。最后一轮按训练进度预先指定，不依据本轮评估结果选择。

每个seed仅比较两组：

1. 原模型：全部query的内容残差α=1。
2. 固定条件规则：C选中粗框的`s=sqrt(w_norm*input_width*h_norm*input_height)`严格小于32输入像素时α=1.5，其余α=1。

共4次完整验证集推理，不重复16/24扫描，不修改筛选、初始框、模型权重、边界采样或损失，不启动训练。

## 评估与判断

沿用22366的评估和固定GT几何实现。单节点8GPU顺序处理两个seed，总batch32、FP32、548张图。基线全部12指标必须复现相应last checkpoint记录；在每个seed的当前共同粗框上匹配一次，条件组复用索引，保持C评分、Top300和初始框完全一致。

报告AP/AP50/AP75/APs/APm/APl、小目标固定GT最终IoU、四边误差及改善/退化比例，并比较第4轮与第5轮中**各自基线到条件增强**的增量。不同轮的query选择与Hungarian对应可以不同，不能当作跨轮逐目标固定对应。

若两seed在最后一轮仍整体AP不下降、小目标AP与几何有一致改善，可保留固定规则作进一步验证候选；若方向不稳，则保留原α=1，不追加阈值搜索或以长训练掩盖推理规则的不稳定。

本轮沿用同一验证集和同一训练轨迹相邻轮，只检验检查点适用性，不构成独立seed或独立数据上的泛化验证。

## 执行清单

- [x] 核实两份last checkpoint为最终第5轮，记录各自指标。
- [x] 评估入口增加选择已有阈值的参数，固定本轮只用32。
- [x] 冻结源码、配置和manifest，完成局部验证。
- [x] 完成单节点4组推理并保存结果分析。

权重路径：

- `output/g5_frozen_frontend_joint_20261120/results/c_frontend_content/last.pth`
- `output/g5_frozen_frontend_joint_seed1_20261120/results/c_frontend_content/last.pth`

产物目录：`output/g5_content_scale_conditioned_last_20261120/`。研究文档继续保存在`docs/query_improve_research/`。不自动commit。

## 执行记录

两份权重均为epoch=4、last_epoch=4，包含完整`ema.module`；checkpoint的12项指标与各自训练日志第5轮完全一致，AP分别为29.328715、29.349223，并非best指标。元信息保存在产物目录的`checkpoint_metadata.json`。

评估入口新增`--thresholds`参数，默认保留既有16/24/32点，本轮通过`EVAL_THRESHOLDS=32`仅比较基线与32像素规则。3项既有门控/固定匹配测试、CLI加载及Slurm语法检查通过。源码、配置和manifest已冻结，作业 **22367** 已提交，最多单节点8GPU。

22367正常完成，退出码0，用时1分44秒。4组检查全部通过，两个末轮基线的12项指标偏差均为0。固定规则在两个seed上仍提高AP/AP75/APs，平均增量分别为+0.032730/+0.062727/+0.044972个百分点；小目标几何改善方向重现，中目标平均IoU及大目标AP仍存在代价。完整结果见[22367分析](content_conditioned_scale_last_results_22367_20261120.md)。本轮已完成，未扩展阈值或启动训练。
