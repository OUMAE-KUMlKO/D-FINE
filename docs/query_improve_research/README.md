# Query 优化研究导航

当前保留[分层 C 竞争选择](c_level_selection_20261218.md#25055-结果与入口)和[六项可靠性排序](c_query_prior_20261218.md)。[25077 结果和使用方法](c_level_prior_stage2_20261218.md#25077-完成结果)记录了续训和直接启用的对照。[组合入口](../../tools/c_level_query_prior.py)使用随仓库保存的系数，默认模型保持原行为。

[迭代索引](c_optimization_iteration_log_20261215.md)按作业汇总实验设置、负面结果和后续判断。先查这里，再按问题打开相应记录。各实验保留原有脚本路径，便于按冻结源码复现。

## 模型与评估口径

| 目标 | 入口 |
|---|---|
| 复现原 C、完整 Q 和六层共享宽带 G5 | [训练配置](../../configs/query_research/g5_c_wide_evidence_full120.yml) · [训练记录](g5_wide_evidence_full120_plan_20261209.md) |
| 辨认归档权重和部署融合测速口径 | [归档记录](g5_wide_39ms_archive_20261209.md) |
| 对照 Q 的首层空间采样与显式内容重构 | [Q 消融](query_content_ablation_final_20261215.md) |
| 解释 C 的候选变化对最终检测的影响 | [选入与挤出候选贡献](c_query_contribution_results_24669_20261215.md) |

近期 C 短实验以第 86 轮 EMA 的 30.354534 AP 为基准。使用验证真值的候选替换和参考框选择只用于判断潜力，实际方案须按完整 548 图的真实前向比较。

## C 研究路径

| 问题 | 记录与代码 |
|---|---|
| 评分头与监督的已有结论 | [迭代索引](c_optimization_iteration_log_20261215.md) · [扩大资格反馈对照](c_broad_confirmed_pair_results_24989_24990_20261217.md) |
| 候选的内容、框和边界证据分别起什么作用 | [候选拆分](c_precision_challenge_20261217.md) · [单点与同伴偏置](c_peer_prior_20261217.md) |
| 初始参考框变化如何传到末层 | [参考框响应](c_reference_response_20261217.md) · [精确定位误差](c_terminal_residual_20261217.md) |
| 如何确定哪些重复候选可以让出名额 | [static 竞争选择及用法](c_redundant_slots_20261217.md) · [推理入口](../../tools/c_static_selection.py) |
| static 换出者的定位损失来自哪里 | [逐边替换对照](c_static_precision_20261217.md) |

模型权重和训练缓存保留在各实验目录。查找具体作业时，以对应结果文档中的冻结目录、训练分量和评估方式为准。
