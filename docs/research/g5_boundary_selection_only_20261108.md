# G5 边界证据仅筛选实验

用户于2026-11-08要求停止完整query方案训练，改为先验证筛选。
原作业20269已取消；原checkpoint与日志保留，尚未开始的串行G5对照随作业取消。

## 唯一结构变化

启用 `DFINEBoundaryQuery.query_selection_only=true`。
保留Top1200、C32边界证据、3×3采样、K8局部关系和
`max(class_logit) + 0.5 * representative_logit` 排序，最终选300个。

不创建、不计算、不优化内容及参考框残差头。选中后：

```
content = gather(original_pool_memory, selected).detach()
reference_unact = gather(original_coarse_unact, selected).detach()
```

所选候选的原类别/粗框仍进入300槽位encoder辅助监督，六层G5与DN保持原路径。
存在性、代表性、关系辅助损失及权重保持1、1、0.25。
辅助分支对原特征/类别/框头的梯度路径保持上一版；本轮不同时引入detach策略变化。
因此本轮首先隔离query构建的影响，而不是同时改变筛选的训练方式。

## 配对训练

`selection_only` 与 `g5_control` 各80轮、seed0、总batch32、8GPU。
仅加载同一HGNetv2-B4主干预训练，其余共有参数同初值；不恢复已取消模型的训练状态。
沿用上一轮scratch80的原优化器、500步预热、EMA、epoch72阶段切换及回载规则。
新增分支和原非骨干参数均使用2.5e-4主体学习率；DDF=0，FGL=0.15。
主要比较本轮同协议G5对照的AP、AP75、APs；取消的完整方案仅作为未完成实验参考。

两个组在一个Slurm allocation内顺序执行。合计最多8GPU，申请一个完整节点，
不指定nodelist、不排除节点、不加节点constraint。

## 必要验证与实施

- 验证非零代表评分真正改变选择后，query内容/参考框仍为所选原值。
- 确认不存在残差头参数，辅助监督仍能训练评分与边界投影。
- 保留默认完整模式兼容；检查300 query、enc_aux与DN接口。
- 冻结源下验证1263个共有初值及主干预训练一致。
- 作业内三步真实batch4 AMP/warmup预检，每步确认残差为0、初始化未被改写、未选候选仍获监督。

关键位置：`src/zoo/dfine/boundary_query_frontend.py`、`boundary_query.py`，
`configs/dfine/boundary_query_selection80/`，以及
`slurm_files/run_g5_boundary_selection80.slurm`。
默认训练入口复用 `tools/train_boundary_query_scratch.py`，本轮不改训练调度逻辑。

## 执行记录

运行目录：`output/g5_boundary_selection80_20261108/`；Slurm作业 **21261**。
原作业20269在完成72轮时按用户要求取消，原权重及日志保留。
新作业申请1节点8GPU，ReqNodeList/ExcNodeList为空，由调度器分配节点。

模型9项、预检7项CPU测试通过。冻结源初始化检查确认1263个共有张量一致，
前端仅保留26个状态张量，初始预测与原G5完全一致。
GPU真实batch4、500步warmup下的三步AMP预检通过，三次optimizer更新均成功；
每步确认残差头参数为0、两种残差精确为0、内容和参考框严格等于所选原值且detach。
存在性、代表性、关系头梯度非零，边界投影从第2步起收到非零梯度。

GPU预检后自动进入8卡正式训练。状态见 `jobs.json`、`results/selection_only/status.json`；
日志见 `logs/21261.out`、`logs/21261.err`；预检证据见 `preflight.json`。

正式训练已进入epoch0，首步optimizer更新成功：loss=50.7232、clip前grad norm=14.6947，
AMP scale=1024。当前正在训练selection_only，随后按计划执行G5对照。
