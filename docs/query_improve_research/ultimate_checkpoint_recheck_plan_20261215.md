# 统一分支历史检查点完整复评（2026-12-15）

用户要求在新分支读取此前消融检查点，确认精度一致。本次使用`final/g5-cq-ablation`当前待提交代码的冻结副本，统一入口`tools/run_ultimate_ablation.py`，只评估、不训练、不commit或push。

主复评为5组已找到的同协议检查点：新G5、C+Q、Q、新G5+Q、新G5+C+Q。全部读取`best_ema.pth`的`ema.module`；最佳文件epoch、12项metrics已经和对应历史日志逐项核对一致。没有找到可确认的同协议baseline、单独C、新G5+C权重，不以其他实验替代。

另复评保留的30.5270完整组合raw/model。它的原归档成绩来自Conv/BN融合和编译后的部署路径，本次统一入口为未部署融合的常规FP32路径；参考使用归档`evidence/23925/accuracy.json`的完整12指标，而非另一个早期编译试验记录。

每组均严格加载对应模型状态，完整548图、单节点8GPU、全局验证batch32、FP32，依次运行6组。五组同协议EMA逐项容差1e-8；附加raw组因比较未融合与部署融合路径，预先设逐项容差1e-6（0.0001指标点），同时报告全部实际差值和是否精确相等。容差不用于修改或舍弃评估指标。

新增`tools/verify_ultimate_checkpoints.py`仅组织顺序评估和比较，复用统一入口；任一组出错或偏差超界均记为未通过，其余组仍继续，最终汇总。不做RT-DETR复评，也不将Q内部的sampling-only/no-boundary实验混入本次三组件组合表。

## 提交记录

- 作业24662，实验目录`/cluster/home/zzy/D-FINE/output/ultimate_checkpoint_recheck_20261215/`；`manifest.json`保存6组实际checkpoint、组件、参考指标和容差，`source/`为本分支冻结副本。
- 历史简称g5q／g5cq在作业尚未执行时已映射为新配置名g5_q／g5_cq，全部配置和checkpoint存在性检查通过。
- 北京时间2026-12-15 15:16查询为`PENDING(Resources)`，调度器预计22:14启动；这是排队估计，不是保证时间。当前尚无新分支完整评估指标。
- 完成后各组结果位于`results/<case>/evaluation.json`，总体逐项对比位于`results/comparison.json`；脚本会区分精确相等与容差内通过。

## 已完成

实际于15:42:13—15:45:32执行，6组均完成评估。5组历史EMA精确复现；附加raw部署对照未过阈值，脚本因此退出1。结果见`ultimate_checkpoint_recheck_results_24662_20261215.md`，原始排队记录保留作过程记录。
