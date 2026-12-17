# C合格漏选候选的排序约束短配对

## 依据与边界

24963几何头把小目标初始粗框覆盖净提高664，但24965确认最终GT类Top300、每类100预算下IoU≥0.5覆盖净增为零；停止该几何头，不继续适配。利用24960原始C缓存及24965原始最终预测，548图中有2399个未入选pool-Hungarian小目标正候选对应最终漏检GT，其中587个同时满足粗框IoU≥0.5、C主类正确，中位C排名约404。统计详见`c_unselected_positive_gap_stats_20261217.py/json`。

该观察仅说明存在合格却未入选的候选，不证明替换后能新增独立检出。此次保持模型结构及推理方式不变，测试训练期排序信号；不重复此前针对已选300个query的最终质量VFL监督。

## 配对规则与损失

每次训练前向，按当前原C pool1200 Hungarian匹配定义正候选。新增约束的正例需同时满足：未入选300、粗框与匹配GT IoU≥0.5、C argmax类别正确、GT在当前最终预测中未被正确类别且IoU≥0.5的结果覆盖。最终结果按原sigmoid展开class-query Top300，再按每类最多100项计算覆盖。

负例限于当前入选300、不是任一pool-Hungarian正例、且其最终query没有贡献上述正确覆盖的候选；每张图选择其中C最大类别logit最低的一个，与该图全部合格正例配对。无合法负例则跳过。所有选择规则detach且仅训练时使用GT，推理不使用GT门控。

排序损失为`softplus(negative_max_logit - positive_GT_logit)`求和，除以各rank平均pair数（至少1）；空pair返回可反传零值。两组保留原完整pool VFL，实验组增加固定0.1权重排序损失。该规则避免直接把当前有用query当负例，但共享参数更新仍可能扰动它们，不声称绝对保护。

## 执行协议

两组均从第86轮`ema.module`（AP30.354534/APs20.965211）重新构建，仅训练原C的boundary_encoder、fusion、delta_projection，共20832参数；C投影、共享分类头、Q、六层共享宽带G5及所有BN冻结。该来源不是归档30.5270 raw。

实际检测器以FP32 eval/no_grad前向；捕获原384维证据、base_logits及共享分类权重，外置DDP包装原三个MLP模块重算live C logits，与实际选择logits核对。没有新参数、图像采样或模型state字段；原detach、Q、参考框及300query/DDF关闭保持。训练改变原C评分权重，不能通过关闭损失恢复原模型，不做虚假的同权重OFF对照。

control为原VFL；ranking为原VFL+0.1排序。AdamW LR1e-4、weight_decay0、clip1；seed0、data epoch85、固定640、global batch16，两组同数据/RNG。原VFL按all-rank平均GT数归一化。两步真实8GPU DDP预检丢弃，再新进程200步，100/200步各完整548图评估。保存C评分模块及optimizer/source引用。

验证初始两组预测、12指标精确复现；C logits重算一致；预检排序logit梯度及全局pair数、DDP梯度有限同步；其余参数/BN不变。使用一个完整8GPU节点，15分钟上限，不指定或排除节点，不commit。短任务由Luna每10分钟查一次状态，间隔休眠。

进一步确认条件沿用：100/200两个时点AP/APs方向一致，末点相对源模型约+0.15 AP/+0.10 APs，且相对control确有收益；随后才在保留归档上确认长训价值。只胜过下降的control不足以启动长训。若失败，不扫描该损失权重或扩大头。

已提交作业24966，目录`/cluster/home/zzy/D-FINE/output/c_qualified_missed_ranking_pair_20261217/`。冻结源码以24965retry/source为底，仅追加本实验模块、入口、Slurm、测试及计划。冻结目录7项CPU测试、真实来源checkpoint构建/参数范围/原状态1284项检查通过；初始完整评估和两步DDP检查由作业内执行。正式结果为`results/final_comparison.json`。
