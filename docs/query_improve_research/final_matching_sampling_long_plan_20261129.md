# 最终层匹配监督的40轮同预算验证

## 要回答的问题

23282一轮AP持平、APs在raw/EMA均略升，AP75尚无一致额外收益。不能据此宣称改进成功，但监督集合存在明确差异。此前23181在第6轮达到最佳、随后高IoU目标逐渐受损；因此本次用相同40轮预算检验最终层配对能否改变这一轨迹。已有23181直接作对照，不另训C或union模型。

## 固定协议

- source84 `output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth` 的`ema.module`，不延续23282 optimizer/EMA，也不使用23181最佳作初值。
- 仅We18,432参数训练，全部其他参数和BN冻结，原detach保留，300query/DDF关闭/C筛选/六层G5均不变。
- 目标为原权重5/2的final自身Hungarian pairs定位损失，继续使用原union跨卡query数分母。完整native criterion与所有匹配仍计算，元数据按新pairs重算，不增加matcher。
- seed0，数据epoch84–123；train16/val32、640弱增强；每轮404次尝试，共16160次；AdamW、WD1.25e-4、clip0.1、AMP256/growth10000、We EMA0.99均同23181。
- 学习率沿用40轮cosine，首轮1e-5、末轮1e-6；不改衰减周期或梯度归一化。

## 运行与评价

每轮评估raw、EMA和临时恢复source We的模型；冻结状态和source12指标须保持。首轮必须自动复现23282的raw/EMA全部12指标及404更新/0跳步，容差沿用原METRIC_TOLERANCE；失败自动终止。

保存`last.pth`、按AP选择的`best_raw.pth`/`best_ema.pth`，额外保留第6轮`epoch6.pth`（含raw+EMA），与23181第6轮作固定同轮比较。报告整体轨迹、相同epoch6/40、各自同预算最佳及其对应AP50/AP75/APs；不混用各指标不同轮次的峰值。

匹配统计每轮跨rank汇总，描述监督集合而非检测覆盖。后续若AP仍持平，不仅以局部IoU改善或某轮峰值宣称有效；必要的固定GT几何分析应采用已保留同轮权重。

## 实现与停止边界

仅扩展`tools/train_final_sampling_long.py`的`--objective final_boxes|final_matched_boxes`与局部tests，默认旧行为保持；新模式复用短实验capture及策略、严格验证对应pilot元数据。`src`不改。

单节点8GPU，不指定或排除节点。冻结本次源码与配置。完成初始化复现、确认真实训练更新后结束监控，40轮自行运行；首轮复现由脚本自动检查。保留既有最佳与所有旧实验，不自动commit。

提交记录：作业23283；结果目录`output/g5_final_matching_sampling_long40_20261129/`。

启动核验：source12指标偏差0，首个真实optimizer更新完成、0跳步，目标为final_matched_boxes。按用户要求停止监控；首轮完整复现尚待脚本自动检查，未宣称已通过。
