# pooled内容残差ON/OFF与降低学习率短续训

日期：2026-12-08。用户授权两项工作：验证本次最佳权重的新增头ON/OFF；降低学习率，对本次第80轮模型继续训练一小段。

## 已确认的限制

作业23768仍在运行，读取时已完成114轮。现有唯一三个checkpoint为`best_raw.pth`（第73轮）、`best_ema.pth`（第88轮）和`last.pth`（最新轮次）。上一轮入口只保留最佳和最新状态，未执行周期性checkpoint保存，导致第80轮没有保留。

已向用户说明保存策略遗漏并询问续训起点：建议第73轮完整状态，或第88轮完整状态，或用户提供另存的第80轮路径。**未获答复前不替换用户指定起点、不提交续训。**

两个候选文件的CPU元数据核验均通过，raw/EMA各1292项，AdamW各参数步数一致，AMP scale均为512，没有RNG快照：

| 候选 | raw AP | EMA AP | optimizer更新 | EMA更新 |
|---|---:|---:|---:|---:|
| 第73轮best_raw | 29.103256 | 29.467864 | 29482 | 29492 |
| 第88轮best_ema | 26.530738 | 30.363436 | 35540 | 35552 |

## ON/OFF（已授权，独立推进）

- 输入：`output/g5_boundary_pooled_content_full120_20261206/results/best_ema.pth`的`ema.module`，第88轮、1292项状态。
- ON：原75,936参数首层内容头＋45,312参数pooled残差头均启用；应复现AP30.363436及原12项指标，允许绝对误差1e-8（0–1指标单位）。
- OFF：仅将`boundary_content.point_enabled=False`，保留原内容头、C筛选、首层采样、六层G5、300query及DDF关闭。
- 在完整548张验证集分别评估，FP32无autocast；无训练，记录ON、OFF及ON−OFF百分点。
- ON复现不通过时先排查，不将不匹配结果解释为结构消融。
- 工具：`tools/evaluate_pooled_content_onoff.py`；Slurm：`slurm_files/evaluate_pooled_content_onoff.slurm`。

入口两项局部测试通过。评估已提交为**23809**，依赖`afterany:23768`，不会额外并发占用8GPU节点；输出目录为`output/g5_pooled_content_onoff_20261208/`。另询问用户是否提前结束仍在运行的23768以立即执行评估；未获答复前不取消原任务。

## 短续训准备（起点待确认）

拟将主学习率2.5e-4降至2.5e-5，骨干1.25e-5降至1.25e-6，先续训8轮。保留对应完整raw、EMA、AdamW动量/步数、AMP scaler及scheduler历史，不将EMA当作raw初始化，不重启warmup。训练可学习范围、BN、弱增强640、原criterion/aux/DN及采样头final-only梯度保持。

开始更新前，raw/EMA各自复现源checkpoint的12项验证指标；随后逐轮记录两套指标、成功更新/跳步计数。显式连续训练、无自动回载。此次逐轮保存完整checkpoint，保留源状态与best/last，避免再次丢失指定轮次。

原checkpoint没有RNG状态，续训需明确记录重新建立seed0随机流；不能称为与原轨迹逐批完全一致。8轮内EMA仍受到历史状态较大影响，因此同时观察raw走势，不只用EMA是否超过历史峰值判断学习率效果。

入口为`tools/continue_pooled_content_low_lr.py`，Slurm为`slurm_files/continue_pooled_content_low_lr.slurm`；续训中两个内容头保持启用，不根据ON/OFF结果自动修改结构，以免与学习率变化混在一起。

续训入口3项局部测试通过。冻结源码位于`output/g5_pooled_content_low_lr8_20261208/source/`；已对第73和88轮两个候选完成实际CPU构建检查：raw/EMA分别精确恢复，AdamW动量与步数在缩小LR前后不变，调度器历史保持，raw/EMA均为pooled。检查不是训练，也没有选择执行起点。GPU上的AMP scaler恢复及两套12指标复现将作为实际启动闸门。

目前ON/OFF作业已排队并由监测任务接续检查；低学习率训练尚未提交，等待用户确认替代起点。

所有GPU工作顺序执行，最多一个完整8GPU节点，不指定/排除节点。新结果和说明均保存于本研究目录，不commit。
