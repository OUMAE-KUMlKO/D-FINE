# 最终框定位监督40轮实验

## 依据

23180一轮试验：raw AP30.236084/AP75 30.274734/APs20.830496；EMA对应30.232285/30.276977/20.821755。相对source及同预算原全loss对照，AP/AP75/APs方向均为正，尤其避免了原全loss续训的AP75下降。增益仍微小，因此本次是验证持续优化潜力，不预设成功。

本轮不继续改模型，沿用23180的最终框定位目标。长训练若后期退化，保留逐轮最佳权重，不用末轮覆盖最佳模型。

## 协议

- 从source84 `output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth` 的`ema.module`重新初始化，而非从23180末轮续接；optimizer/scaler/EMA全新建立。
- 只训练已有We18,432参数；C、G5、其他参数和BN固定；300query、DDF关、原参考detach；没有新采样、模块或推理开销。
- 完整原criterion及union匹配照常计算，反传目标仅为原已加权最终 `loss_bbox + loss_giou`。
- 40轮、data epoch84..123、seed0、640弱增强，train16/val32，404步/轮，共16160次计划更新。
- LR按epoch余弦从1e-5降至1e-6（第1/40轮为精确端点），WD1.25e-4、clip0.1、AMP256/growth10000、仅We EMA0.99。
- 初始与每轮恢复源We的全12指标复现source；所有非We/BN逐tensor核验；逐轮评估raw/EMA并独立保存best_raw/best_ema/last。
- 首轮对照23180相同协议下的raw/EMA全12指标和更新次数；差异超出既有指标复现容差应停止检查，不静默继续。
- 独立入口`tools/train_final_sampling_long.py`，不改已完成的一轮实验冻结源码。

## 归因和执行约束

一轮已有同预算原全loss对照。40轮首先探索性能；未补40轮同预算对照前，不把长训全部增益归因于监督选择。若出现稳定且足够大的收益，再评估是否值得补相同预算对照。

最多一个8GPU节点，不指定或排除节点，不自动commit。按用户要求，确认初始化、实际更新及首轮复现正常后结束本次监控，让40轮自行运行。

## 执行记录

作业23181，目录`output/g5_final_sampling_long40_20261128/`。独立长训入口5项局部测试、真实23180协议元数据检查和独立入口审查通过。模型/配置/计划冻结于该目录。`results/best_raw.pth`读取`model`，`results/best_ema.pth`读取`ema.module`，分别对应`raw_metrics`与`metrics`。

启动检查已通过：初始12项指标精确复现source；首轮404次更新、0跳步，raw和EMA各12项指标均精确复现23180（全部偏差0），恢复source We后的12项指标也完全一致；非We/BN状态不变。已进入第2轮，Slurm状态RUNNING。按用户要求，到此结束监控，让剩余长训练自行运行。

2026-11-29结果更新：40轮已正常完成，16160次更新、0跳步。最佳raw/EMA均在第6轮，AP30.303356/30.301783；后期回落，保留第6轮候选。详见[完整结果分析](final_sampling_long_results_23181_20261129.md)。
