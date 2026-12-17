# 漏选候选进入decoder后的最终分数拆分

24970的64图仅5个单候选probe，全部最终IoU≥0.5、无原覆盖损失，但GT类都未进入输出预算，故按预设规则跳过正式训练。该样本量不能否定全数据的确认信号。

现有548图缓存的互斥分解见`c_oracle_entrant_score_limits_stats_20261217.py/json`：小目标587个进入候选中，105个自身IoU不足、218个GT类未进全局Top300、57个被每类100截断、207个自身有效。218项全局预算失败者中178项最终主类仍正确，GT概率均值0.21047、排名中位378.5。只由此不能区分类别表征与质量估计问题。

已精确读取实际冻结源`dfine_decoder.py`：最终logits为`score_head(output) + LQE(pred_corners)`，LQE对同一query的各类别加同一scalar。正常情况下它改变query间排序，不改变该query类别相对次序。现有缓存只有合成logits，不能归因具体分支。

本次零更新，复用24968全部548图原选择/GT辅助多候选交换的驱动及校验，用hook观察最后有效LQE输入、reg_conf输出及最终输出，不重算网络分支。验证两者相加等于原最终logits，保存raw类别logits、quality scalar及GPU上raw Top300索引。原预测/候选/GT须重现24960和24968，padding4仍单列，原模型/BN冻结，无新增网络采样。

对all/small进入候选的几何/全局预算/每类预算/有效组，记录raw GT logit、quality与合成GT logit，以及raw/final排序。再在框固定时，对原选择与oracle选择分别比较final评分和raw评分的全部GT覆盖增损（IoU0.5/0.75、Top300及每类100），避免只报告换入候选改善。保存逐图结果供后续CPU分析；不算AP，不把移除质量项的反事实当作已验证模型，不预设LQE有问题。

一个完整8GPU节点、10分钟上限，不指定/排除节点，不训练、不commit；监控每10分钟检查一次，间隔休眠。只有分数来源证据明确后再判断下一步，保留归档不改。

已提交24971，目录`/cluster/home/zzy/D-FINE/output/c_oracle_score_split_20261217/`。冻结源码基于24970/source，追加观测模块、薄驱动、Slurm和测试，原模型/旧诊断驱动不改。冻结目录4项测试及真实checkpoint CPU绑定检查通过，目标为`decoder.decoder.lqe_layers.5`，原state仍1284项、训练参数0。报告`results/report.json`，逐图拆分值`results/records.pt`，驱动会严格核对24968全部旧记录字段。
