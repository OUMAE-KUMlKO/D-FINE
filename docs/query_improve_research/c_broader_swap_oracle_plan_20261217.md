# 放开初始质量资格的候选恢复诊断

24968的合格GT辅助交换仅带来+0.133137 AP/+0.137139 APs，并非理论上界。它要求粗框IoU≥.5且C预测类已正确，可能遗漏Q/G5能够恢复的初始较差query。已有548图缓存严格复现原696/all、587/small后，去掉上述两个条件得到2,660/all、2,399/small个未选且最终漏覆盖的pool匹配GT；额外1,812个small中63.41%已IoU≥.3，只有10.65%低于.1。3图换出预算不足，实际最多2,566个全部GT交换。见c_broader_oracle_candidate_stats_20261217.py/.json。

本次仅零训练oracle，不更换池、不改变C评分或模型权重。先按原24968规则保留全部qualified候选及原对应slot，再将其他pool Hungarian匹配、未入选且原final正确覆盖缺失的候选按原Cscore降序补入。合法换出仍为原selected中未获pool匹配且非原正确覆盖贡献者，按Cscore升序选取，不能挤掉原qualified成员。每图300query，完整content/ref/Q证据同步gather；原Q、六层共享宽带G5、DDF关闭保持。

完整548图原始/广资格两次前向，原预测、pool/GT匹配与缓存精确；原qualified四项身份及slot严格复现24968。4个padding排除、全部原参数/BN冻结。记录qualified/extra粗IoU和类别分桶、最终自身GT类预算覆盖与其他GT损失，整体覆盖统计不是独立召回。新加入候选会影响原query，不能把联合结果归因为单候选。

同时保存GPU原生后处理的原图boxes/scores/labels，后续CPU执行相同COCO评估；不因缓存重建重复跑模型。完整AP检验是否有实际空间，但GT辅助构造依然不能直接部署、不是选择的理论上界。只有出现值得学习的额外恢复空间，才设计下一步训练目标；本次不训练。

仅新增helper/runner/tests/Slurm，冻结24984源码。单完整8GPU节点，不指定/排除节点，Luna十分钟监控、间隔休眠。无commit，归档不变。

已提交24987：`/cluster/home/zzy/D-FINE/output/c_broader_swap_oracle_20261217/`；本地3项测试通过，节点执行前再检查冻结副本。
