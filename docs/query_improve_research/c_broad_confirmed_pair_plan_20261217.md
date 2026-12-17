# 广资格候选的固定decoder确认监督

24987广资格GT oracle相对源提高0.244723 AP/0.294559 APs，包含1,721个额外小目标候选，其中134个自身通过最终正确类别预算及IoU.5；这提示低粗IoU或初始错类不等于最终不可用。不能把联合oracle的成功当作单交换因果或直接训练收益。

本次采用同一冻结teacher的原C Top300前向及广资格GT交换第二前向，为新增评分头提供确认信号。teacher的新增head始终关闭，GT仅在训练构造teacher探针。候选自己的换入slot须IoU≥.5且GT类通过原GPU Top300及每类100预算；该图任何原正确覆盖GT在IoU.5/.75丢失时，整图的正反馈均不采纳。确认门槛保持，不根据结果降低或更换seed。

两臂为原完整pool proxy VFL-only与该监督加0.1×确认pair排序。复用9,281参数joint_mlp独立标量头，零输出初始化；原C/Q/六层G5/所有原参数与BN冻结，300query、DDF关闭，无新增推理图像采样。排序必须比较实际scalar selection score，不能比较原C的GT类别logit：extra可初始错类，二者并不相等。rank采用softplus(s_negative−s_positive)，按全rank平均确认数归一化；原VFL仍用原pool Hungarian。teacher保护仅定义训练标签，不保证学习后headON推理保护原目标。

先固定seed0/data epoch85的前16个globalbatch16，共256训练图做零更新信号检查；按(image_id,candidate_id,GT index)去重的extra确认至少5项才进入两步真实DDP梯度预检及fresh200步，否则记录无信号并跳过训练。不挑图或改变阈值。记录保护拒绝比例，并分别记录确认extra候选处原poolVFL与加权rank的scalar-score梯度方向和幅度，核实可能的目标冲突；非零或达到数量门槛不等于有效模型。

训练FP32、AdamW1e-3、wd0、clip1、相同数据；两步预检更新丢弃。100/200步完整548图、末点关闭头精确复现原12指标。确认分支需在两点相对源/对照均呈AP/APs正向且达到约+0.15/+0.10量级，才考虑进一步验证与长训。该标准不是统计显著性判断。不扩头、不扫描loss权重，失败则结束当前设置。

区别24970在于广资格候选、联合探针、固定原C teacher及较充分的256图信号检查；不是重试原来五个严格资格候选，也不声称联合探针识别了单候选的因果效应。所有原检测监督/接口保持，新增支路仅产生C选择残差。

新增独立helper/runner/tests/Slurm，冻结24987源码；一个完整8GPU节点，不指定或排除节点，Luna每十分钟查看一次、间隔休眠。无commit，归档模型不变。

已提交24989：`/cluster/home/zzy/D-FINE/output/c_broad_confirmed_pair_20261217/`，冻结副本6项测试通过。信号阶段按(image_id,GT index)去重门槛，同时报告候选身份去重；固定pool一对一对应下为相同目标集合。

24989在构造阶段28秒失败：冻结head不接受无关normal参数，无训练更新。保留原source；只删除该无关传参并增加实际构造检查，冻结副本7项测试通过。重试24990：`/cluster/home/zzy/D-FINE/output/c_broad_confirmed_pair_retry_20261217/`，实验规则与数据不变。
