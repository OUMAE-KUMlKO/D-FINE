# C解耦监督全量训练：短确认未达标，不启动

24705中断后的同设置重跑24709已完成400步、零跳步。末点raw实验组比control高0.613554 AP/0.173021 APs，但两组均低于初始raw；EMA差值仅+0.004218 AP/−0.012301 APs，200步EMA的AP差也略负。未满足预先约定的一致收益条件，**本计划停止推进，不启动长训练**。详见[24709结果](c_midstage_decoupled_confirm_results_24709_20261215.md)。备用入口、脚本及以下原计划保留，不能将代码已准备好视为训练已获通过。

## 模型与唯一改动

训练完整新G5+C+Q模型；最终300query、DDF关闭、六层共享宽带G5以及Q的采样和内容重构均保留。C仍只在encoder结束执行一次，Top1200候选池经原边界残差评分选300。

仅训练期的encoder候选池VFL变化：原分类分支使用native VFL；C校正分数使用原匹配、框与归一化的VFL，其中base logits和分类头权重detach，C边界证据保持梯度。其余检测、aux、DN、Q采样梯度规则均沿用。全检测器按原协议共同学习；不是只训练C。

没有新增模型参数、推理层或图像采样，推理计算图保持原样。不能将本方向描述为新Q内容结构或已证实的梯度冲突解决方案。

## 原备用训练协议（仅归档）

- VisDrone，HGNetv2-L/B4，120轮，全局batch16，seed0。
- 初始化：`/cluster/home/zzy/D-FINE/output/g5_shared_evidence_full120_20261208/initialization.pth`，原backbone预训练加其余零更新初始化；不使用中期、后期或归档检测器权重。
- 原配置：`configs/query_research/g5_c_wide_evidence_full120.yml`，完整继承原AdamW、增强、SyncBN、EMA、后期学习率与不回滚协议。
- 新入口薄包装原全训runner；训练epoch结束即移除C监督上下文，raw/EMA评估及模型保存不携带临时hook。
- 先执行三步真实AMP/DDP预检：原初始预测一致检查、Q/G5梯度检查及新C监督的调用/梯度路径检查；预检更新丢弃，正式训练重新初始化。
- 单个完整8GPU节点，不指定或排除节点。确认正式训练成功更新后结束本轮跟进，不持续盯长任务。

入口`tools/train_c_decoupled_wide_full120.py`；脚本`slurm_files/run_c_decoupled_wide_full120.slurm`。正式结果保留原`metrics.jsonl`和raw/EMA检查点，另存`c_training_stats.jsonl`；本计划没有自动提交行为。
