# 保持23404学习率，重新续训40轮

用户明确要求保持23404学习率。已停止低学习率续训23493，保留其目录与结果，但不继承它的任何参数或优化更新。

- 唯一起点：23404的 `output/g5_final_only_sampling_scratch80_20261130/results/best_stg2.pth`，已确认内部epoch79，即完成第80轮；完整optimizer更新32310次、EMA计数32320。
- 新增40轮，对应第81–120轮；backbone LR **1.25e-5**、其余参数（含We）LR **2.5e-4**，与23404第80轮一致。恢复后不缩放LR，逐轮断言LR不变。
- 恢复模型、EMA、optimizer、scaler、scheduler及warmup，保持warmup已完成、epoch72后的弱增强；RNG仍按seed0重建（源checkpoint未保存RNG）。保持先前续训入口不做stage2回载的规则，因此不声称与原进程无缝延长逐bit相同。
- 模型及梯度规则不变：C＋首层采样＋六层G5；检测器完整损失、We仅最终加权L1＋GIoU；无内容反馈头，300 query，DDF关闭。
- 每轮评估raw/EMA，保留初值、最佳raw、最佳EMA、完整末轮状态。raw与EMA为同次训练的两套参数，不是两个训练任务。
- 启动必须精确恢复第80轮raw/EMA并复现原末轮12项指标；前三次实际更新检验采样头梯度分配。新作业单节点8GPU，不指定或排除节点。

本轮最小修改仅在独立续训入口移除LR×0.1并增加原LR保持检查，新增局部回归测试。冻结新源码与独立结果目录，不改23404及23493的历史源码；不commit。确认启动及实际更新后停止盯守。

## 启动结果

- 新作业 **23526**，独立目录 `output/g5_final_only_sampling_same_lr_continue40_20261201/`；23493已停止，未继承其更新。
- 6项局部测试、Python编译和Slurm语法检查通过。
- GPU实际恢复第80轮完整状态，raw/EMA的12项初始指标复现检查通过。
- 实际记录的LR before/after均为 `[1.25e-5, 2.5e-4, 2.5e-4]`，factor=1.0。
- 正式训练第81轮已完成前三次成功更新，三次采样梯度分配检查通过。按约定停止盯守；每轮结果在 `results/metrics.jsonl`，运行状态在 `results/status.json`，起始协议在 `results/provenance.json`。
