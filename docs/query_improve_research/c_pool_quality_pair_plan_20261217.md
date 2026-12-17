# 独立标量选择头：多类别代理VFL与类别无关质量VFL

CPU缓存诊断`c_scalar_vfl_class_conflict_stats_20261217.py/json`显示，GT类应升而共享scalar合成梯度压低的匹配候选有4187个，其中已选4115、未选72；高质量未选1309个中冲突为0。该结论针对近期新增的独立scalar头以同一残差平移所有类别logits的训练方式，不表示原C独立的十类输出存在相同缺陷，也不能解释主要高质量漏选问题。

本次仅检验：为scalar头设置与其输出对应的类别无关质量监督，是否减少对已选好query的扰动并产生实际精度收益。

## 唯一实验比较

两组仍使用既有joint_mlp9281参数头：原C fusion32加归一化memory256，288→32→1，末层零初始化；预测scalar加入原C最大类别logit进行选择。原C池logits、分类参数、框、memory及Q边界证据均不改，原模型/BN冻结，不增加采样。这里是C的额外选择评分支路，原分类监督保持为监督来源。

- `class_vfl`：对训练代理`原C各类logit + 同一scalar`使用原完整pool1200多类VFL。
- `quality_vfl`：对实际单scalar选择分数使用类别无关VFL；原pool Hungarian匹配candidate为正，target为该粗框与GT的IoU；未匹配candidate为负，不再附加该candidate其他类别的负项。匹配本身仍根据原C logits/boxes，保持不变。

两种损失均alpha0.75、gamma2，focal权重detach，按all-rank平均GT数归一化（至少1），权重1。q=0的匹配正项仍为正mask、权重0，不误作强负例。类别维数、负项数量和总梯度幅度随监督定义变化，不声称只是梯度方向单变量。无额外排序pair损失、GT推理门控或候选试放入。

## 固定短试协议

两组从原第86轮EMA（AP30.354534/APs20.965211）加同seed0零末层头开始，不加载旧实验训练头。FP32、原模型eval、仅新头DDP；AdamW LR1e-3、weight_decay0、clip1，seed0、data epoch85、固定640、global batch16。两步真实8卡预检更新丢弃，新进程200步，100/200完整548图评估；原VFL对照与24969的control相同定义，但本轮以自身配对为准。

检查初始两组预测及12指标精确复现；actual选择分数/代理最大值与shadow重算一致；原pool/框/证据逐位保持，头梯度有限同步且两层确实参与；原权重/BN保持。末点两组OFF须恢复原12指标。保存head/optimizer/source引用，保留Q、300query、DDF关闭及六层共享宽带G5。

一个完整8GPU节点、15分钟上限、不指定或排除节点；Luna每10分钟检查，间隔休眠。不commit。继续条件仍为100/200方向一致，末点相对原始约+0.15 AP/+0.10 APs且超出class_vfl对照，再确认归档权重；未达标则停止该设置，不扩头、扫LR或延长。

作业：24973。目录：`/cluster/home/zzy/D-FINE/output/c_pool_quality_pair_20261217/`。已完成冻结副本局部测试和实际源权重CPU构建检查：两臂各9281可训练参数，原冻结状态保持。
