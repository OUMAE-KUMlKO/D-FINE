# 采样头最终层匹配监督实验

## 依据与设计

用户要求继续推进。有限解冻首层G5 query门控没有明确额外收益；此前补pre监督或开放初始参考梯度均为负。本次检验此前final-only计划中保留的另一问题：最终框定位损失仍使用跨层union匹配，它是否把采样优化分散到最终层未采用的query或不同GT对应上。

`DFINECriterion`先执行最终层Hungarian，再匹配辅助层、pre、encoder；GO union对每个query选择出现次数最多的GT，因此最终层query的GT对应也可能被改变。该机制本身不是bug，本实验只检验冻结主体、仅优化采样We时的适用性。

候选方案：最终匹配＋GT分母会同时改变batch权重；仅优先最终GT而保留全部union query则不能检验额外query的影响。因此优先采用**最终匹配的pairs＋原union分母**，只改变监督对象与对应关系，不改变归一化。

```python
native_losses = criterion(outputs_fp32, targets, ...)  # 完整运行，不改原匹配
indices = captured_first_matcher_indices              # 普通final300，非DN/encoder
normalizer = captured_first_boxes_normalizer          # 原union跨卡mean，已clamp>=1
meta = criterion.get_loss_meta_info('boxes', outputs_fp32, targets, indices)
own = original_loss_boxes(outputs_fp32, targets, indices, normalizer, **meta)
loss = 5 * own['loss_bbox'] + 2 * own['loss_giou']
```

实际权重从criterion读取，不硬写；元数据必须按新pairs重新取得，不能复用union的boxes_weight。完整原criterion损失仍记录，只反传新的最终匹配bbox/GIoU。匹配不可导、输入框及原detach不变，梯度沿最终框可导路径回到We。没有新增模型参数、head、损失种类或推理开销。

仅训练原We18,432参数；首层G5门控恢复冻结。C筛选、300query、DDF关闭、六层G5和现有证据复用不变。源为source84 EMA，不从前一轮joint或negative权重开始。

## 小实验与判断

1. 8批同source权重/同RNG，比较原union目标与最终匹配目标。每臂完整criterion预测、native损失和匹配须一致；复用第一matcher结果，不增加Hungarian调用。
2. 统计final/union pair数、额外union query、共享query的GT冲突、唯一监督GT数和GT>300图数；这些是训练监督集合统计，不是候选框覆盖率或检测召回。明确报告final与GT分母的理论比例，但不试多个分母训练。
3. 两臂各做一次可丢弃AdamW/AMP真实更新：We梯度有限非零、冻结主体/BN不变、初始参考梯度仍阻断。更新后分别对同一份源final pairs及同一份源union pairs计算loss/IoU，分组依据对应源最终框IoU，不能重匹配后比较。
4. 集合确有差异且检查通过后，从source重新开始一轮；seed0/data epoch84、404步、train16/val32、640弱增强、LR1e-5、WD1.25e-4、clip0.1、AMP256/growth10000、We EMA0.99均同23180。比较AP/AP50/AP75/APs、raw/EMA，保留初始化和恢复source后的12指标核验。
5. 若无明确定位收益，不扩大该分支；若有一致改善，再考虑更长的同预算验证。保留23181第6轮最佳，不自动commit，短任务跟踪到完成；最多单节点8GPU，不指定节点。

## 实现计划

- [x] 新建`tools/final_matching_supervision.py`：`FinalMatchingCapture(criterion)`管理first matcher/first boxes缓存；`begin()`清空、`weighted_losses(outputs,targets)`返回`loss_bbox_final_match/loss_giou_final_match`、`assignment_stats(targets)`返回整数统计、`close()`恢复原方法/移除hook。缓存字段`final_indices/union_indices/union_normalizer`供probe使用。直接loss_boxes须显式有限值检查，原权重只乘一次。
- [x] 先写`tests/test_final_matching_supervision.py`检验首次调用、分母保留、新pairs元数据、batch reset/close及匹配冲突统计；再实现。
- [x] `tools/train_pre_reference_grad.py`仅新增`final_matched_boxes`目标和该分支capture/记录，旧目标与默认行为不变。匹配归一化策略写入provenance/status/checkpoint；每epoch汇总所有rank匹配统计。原完整criterion不改，src不改。对应局部测试覆盖目标选择/梯度及原detach限制。
- [x] 新建`tools/probe_final_matching_sampling.py`和必要局部测试，复用现有observer、RNG、固定pair IoU工具，8批×2臂16次更新全部丢弃。
- [x] 冻结source/config与Slurm入口，先probe后单轮，记录结果于本目录。没有新长训练的自动预设。

提交：23282，`output/g5_final_matching_sampling_20261129/`。

完成：23282正常结束，见`final_matching_sampling_results_23282_20261129.md`。
