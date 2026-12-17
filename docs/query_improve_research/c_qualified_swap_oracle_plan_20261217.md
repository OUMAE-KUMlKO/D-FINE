# 合格漏选候选进入decoder的只读诊断

24966中，新增排序约束在189/200步有全局合格pair，梯度与冻结检查通过，但200步AP30.325859/APs20.944406低于原始30.354534/20.965211，也略低于同范围原VFL对照。停止该损失设置，不调权重或延长。

下一步先验证其目标本身：**原C没有选中的几何合格、类别正确候选，真的进入decoder后能否带来新增检出？** 这与24685随机候选探索不同，候选严格来自24966所针对的最终漏检GT。

## 单次干预

使用原第86轮EMA，完整548张验证图、零更新。按原模型真实前向建立pool1200 Hungarian对应，正例同时满足未入选、粗IoU≥0.5、C主类正确、最终GT类Top300/每类100预算下IoU≥0.5未覆盖。负例限原入选300、不是任何pool Hungarian正例、且自身最终query没有贡献该预算下任何GT的正确覆盖。

每图正例按C最大logit降序、合法负例按同分数升序，以较少一侧的数量一对一替换。保留原300个slot，换出的负例slot接收新候选，其余slot不改；不重复使用负例，不改变原C分数。所有GT选择只用于本诊断，不作为推理方法。

第二次前向用新候选身份重新gather原memory、原参考框和原C边界证据；在Q读取证据前更新接口。Q采样与内容重构、六层共享宽带G5按原逻辑运行。不增加图像采样，模型参数及BN完全冻结。后续所有变化来自候选交换及decoder内相互作用。

## 结果及检查

保存原/交换后的最终预测及候选对应，统计all/small的纯几何和正确类别预算覆盖（IoU0.5/0.75）：目标GT新增、其他GT损失、进入候选自身的定位/类别/排序，以及共同保留query的变化。每GT独立覆盖可重复使用预测，不是COCO一对一召回率；不计算或宣称可部署模型AP。

真实548图原预测、pool及GT应精确对应24960缓存。沿用batch4/rank及DistributedSampler协议，4项padding单列，不把不同batch形态的重复样本与原缓存比较。交换前后原pool、粗框、分数及全池边界证据精确；300身份唯一，content/ref保持detach；共同slot的初始内容和证据保持。零交换时预测精确、Q缓存对应、无新增采样，原权重/BN不变。

一个完整8GPU节点、10分钟上限、不指定或排除节点。短任务每10分钟查状态，间隔休眠。若定向oracle也没有可观净新增，不继续训练这一排序目标；若有，仅说明存在可用的选择空间，还需解释为何当前C评分学习没有实现，不能直接启动长训。

已提交24967，目录`/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_20261217/`。以24966/source为底追加诊断入口、Slurm及测试，仍使用原始EMA，未加载24966更新后的C权重。冻结目录3项测试、真实checkpoint CPU构建及前置hook/Q接口/零trainable/state字段保持检查通过。报告为`results/report.json`，逐图结果为`results/records.pt`。

24967在30秒后FAILED：Hungarian返回CPU索引，诊断脚本未将destination移至CUDA，导致`gt_map[source]=destination`设备不匹配；无报告，不得据此判断模型。失败源码/日志保留。仅增加source/destination设备转换与CUDA回归测试，新目录`/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/`，重试24968；本地3项通过、CUDA项明确skip，Slurm在正式诊断前执行含CUDA项的4项测试。干预规则和统计不变。
