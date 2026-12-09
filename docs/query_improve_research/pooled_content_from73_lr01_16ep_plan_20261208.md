# 第73轮完整状态降低学习率续训16轮

日期：2026-12-08。用户在了解第73轮起点及观察窗口依据后，同意按最新建议续训：**从第73轮完整状态继续16轮，在续训第8轮和第16轮分析。** 此决定替代先前未提交的8轮准备方案。

## 确定协议

- 起点：`output/g5_boundary_pooled_content_full120_20261206/results/best_raw.pth`，completed_epochs73/epoch72。
- 分别恢复raw、EMA、AdamW状态、AMP scaler及双scheduler；不用EMA替换raw，不重启warmup，不重置BN。原状态已有29482次成功更新、10次跳步，EMA计数29492，AMP scale512。
- 起点raw AP29.103256、EMA AP29.467864。训练更新前，各自复现源checkpoint的12项指标，允许绝对误差1e-8（0–1单位）。未通过则终止。
- 主学习率2.5e-4降至**2.5e-5**；骨干1.25e-5降至**1.25e-6**，本次16轮保持此值。
- data_epoch执行73…88，共16轮，最终completed_epochs89。续训第8轮对应总第81轮，第16轮对应总第89轮。
- C一次、300普通query、首层采样、原内容头＋新增pooled残差头、六层G5、DDF关闭保持；完整criterion/aux/DN及原采样头final-only定位梯度保持；沿用当前可训练参数范围、BN策略和弱增强640。
- 源checkpoint没有RNG快照，本次重新建立seed0数据流，不宣称与原训练逐批轨迹完全一致。
- 显式连续训练，无自动回载。逐轮保存完整`checkpoint_epochXXXX.pth`及last/best，best包含续训起点；记录raw和EMA、成功更新/跳步计数及RNG信息。

## 验证与执行

复用已通过3项局部测试及真实CPU状态恢复检查的续训入口；Python实现不变，仅Slurm参数由8改为16。提交前确认执行范围和脚本语法。原120轮与ON/OFF均已结束，新任务最多占一个完整8GPU节点，不指定/排除节点。

- 入口：`tools/continue_pooled_content_low_lr.py`
- Slurm：`slurm_files/continue_pooled_content_low_lr.slurm`
- 实验目录：`output/g5_pooled_content_from73_lr01_16ep_20261208/`，指向共享盘同名目录。
- 冻结源码以已核验的 `output/g5_pooled_content_low_lr8_20261208/source/` 为基础，只更新作业脚本和本说明。

首次恢复及正式更新确认后，在第8/16轮记录并分析结果。比较源raw/EMA、原高学习率相同总轮次和各自峰值；原数据流并非严格配对，因此趋势比较与独立结构净收益分开解释。本次不修改结构，不commit。

## 实际启动

作业 **23810** 已在一个完整8GPU节点上运行。`results/initial_validation.json`确认raw与EMA各自12项指标全部精确复现，最大误差均为0；raw/EMA/优化器/scaler/双scheduler完整恢复核验通过，实际学习率为`[1.25e-6, 2.5e-5, 2.5e-5]`。

`results/startup_updates.json`已确认至少3次成功更新，首层采样梯度替换3次，DN保持、内容与边界证据梯度保持，两个内容头启用。后续监测已安排，在续训第8及16轮保存分析记录；不会自行改变设置或延长。
