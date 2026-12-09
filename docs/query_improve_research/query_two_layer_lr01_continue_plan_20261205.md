# 两层query内容重构：学习率降低至1/10续训

日期：2026-12-05。用户同意停止原学习率续训，调整学习率后重新续训。保持轻量执行，不提交commit。

## 起点与唯一实验变量

- 源checkpoint仍为23723的`output/g5_query_boundary_content_two_layer_full120_20261204/results/best_stg2.pth`，内部第86轮、原外层第101轮，EMA AP30.3256969967、raw AP26.5222256766。
- 从该完整状态恢复raw、EMA、AdamW动量与步数、AMP scaler和两个scheduler，与23752使用相同起点；不从23752已经下降的末轮接续。
- 所有参数组LR乘0.1：backbone从1.25e-5降至1.25e-6，其余（含decoder和两个内容头）从2.5e-4降至2.5e-5。
- 完成原始状态恢复和原协议检查后，再调整optimizer及scheduler/warmup的LR相关状态，不重启warmup，不清空动量，不修改更新计数。
- 其余沿用23752：内部索引86至119共34轮，seed0重建，弱增强，原完整criterion及首层采样最终定位梯度，C一次、300query、双层内容头、首层采样、六层G5和DDF关闭。
- 继续使用无自动回载的显式循环；每轮分别验证raw/EMA并保存完整最新及最佳状态。

## 执行与验证

- [x] 停止23752：最后完整验证到内部第95轮，停止发生于第96轮训练中；已有指标和checkpoint保留。
- [x] 为续训入口增加可选`--lr-factor`，默认1.0保留原行为，新实验指定0.1。
- [x] 5项局部测试通过：真实AdamW恢复后降LR不改变动量/步数，scheduler及完成的warmup不会将LR弹回；原连续训练回归测试通过。
- [x] 独立冻结源码并提交作业23753，一个8GPU节点，不指定或排除节点。
- [x] 全548张初始验证精确复现源EMA；与23752初始raw/EMA各12项指标的最大差异均为0。实际三组LR为`[1.25e-6, 2.5e-5, 2.5e-5]`，已观察到3次成功更新。

新目录：`output/g5_query_boundary_content_two_layer_lr01_continue120_20261205/`。代码入口：`tools/continue_query_boundary_content_two_layer.py`；脚本：`slurm_files/run_query_boundary_content_two_layer_lr01_continue120.slurm`。

本实验检验后期学习率是否导致验证性能退化；即使改善，也不能单独归因为第二层内容重构的结构收益。

作业23753已进入训练。启动证据见新实验目录的`results/initial_validation.json`和`results/second_startup_updates.json`；原始模型、EMA、优化器计数34731及EMA计数34744从与23752相同的状态恢复。
