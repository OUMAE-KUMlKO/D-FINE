# 训练期单候选试放入确认：漏选排序短配对

24969独立评分头虽能学习、OFF精确恢复，但新增漏选排序约束200步AP30.350429/APs20.956268低于原VFL对照30.369542/20.976452，未超过源模型，不延长该设置。24968的587个小目标候选同时换入后，只有207个由换入query自身形成预算内正确覆盖；这不能证明其余候选本身不可用，因为query交互及输出预算也影响结果。

据此将确认过程缩为每图一个候选，检验更明确的训练目标；不改变推理框架，不扩头或扫参数。

## 两组相同的试放入

源仍为原第86轮EMA（AP30.354534/APs20.965211），原C/Q/六层共享宽带G5和BN完全冻结，只训练已有joint_mlp独立选择头9281参数，两组同零初始化末层。不加载24969训练后的头。

第一次正常前向后，按原C pool Hungarian匹配寻找：未入选、原C主类正确、粗IoU≥0.5、且当前最终GT类Top300/每类100、IoU≥0.5没有覆盖的正候选。每图只取实际selection_score最高的一个。负例取当前selected中非pool-Hungarian正例、最终query未贡献任何上述覆盖、实际selection_score最低者。任一侧为空则不交换。

第二次no_grad前向在原负例slot放入该正候选，重新gather其原memory、参考框和C边界证据，Q读取正确对应，其他slot不动。第二次前向前后不更新头；原pool、原评分、原证据精确保持。两组都执行试放入，随后解除覆盖索引，再按正常选择评估或进入下一batch。

## 监督差别

两组均保留完整pool代理logits的原VFL与0.1排序损失。blind使用全部上述单pair；confirmed仅保留同时满足下列条件者：换入slot自身对指定GT的IoU≥0.5；该slot的GT类结果在native class-query Top300及每类100预算内；该图原先已正确覆盖的所有GT仍被覆盖。不能用其他query新增覆盖替代换入slot自身的确认。

GT仅在训练中构造detach标签，实际推理仍由原C加独立scalar评分。匹配、类别资格判断基于原C logits；代理logits仅训练新头，最大值对应实际选择分数。确认改变了pair数量及其归一化效果，不能宣称只有梯度方向改变。相对24969也改为每图一对，是新协议，不能直接跨试验归因。

两组相同seed0、data epoch85、固定640、global batch16、FP32。AdamW LR1e-3、weight_decay0、clip1；GT和pair按all-rank平均计数归一化、至少1。4步/64图真实DDP预检丢弃更新，先核对确认样本及其有效梯度，有信号再从原始状态新进程200步。100/200各完整548图正常选择评估，末轮两组OFF须恢复原12指标。

原模型冻结、Q/300query/DDF关闭/六层G5不变，保存head/optimizer/source。**训练额外一次完整前向，推理没有新增采样或结构。** 验证两次前向后shadow学习使用第一次的原pool与输入，更新只作用新头，GT确认无梯度；原state/BN与DDP同步、初始12指标及OFF检查保留。

一个完整8GPU节点、15分钟上限，无指定或排除节点；Luna每10分钟查看、间隔休眠，不commit。不达标则不延长或扫参数；长训前仍需100/200方向一致、末点约+0.15 AP/+0.10 APs相对源且超出blind对照，再在归档模型确认。

已提交24970，目录`/cluster/home/zzy/D-FINE/output/c_confirmed_missed_ranking_pair_20261217/`。以24969/source为底，仅追加本实验模块、入口、Slurm和测试，不加载24969训练后头。冻结目录7项CPU测试及真实checkpoint构建/原1284项冻结状态/两头9281参数检查通过，另1项CUDA回归在节点执行。报告为`results/final_comparison.json`；若预检无确认信号，写`results/preflight_no_signal.json`及`results/training_skipped.json`，正常退出且不改变数据/seed。
