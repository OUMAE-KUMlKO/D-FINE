# 第80轮 raw 与 EMA ON/OFF 评估

日期：2026-11-26。承接[80轮结果](sampling_v256_full80_results_22951_20261126.md)，用户已批准执行。

目标是判断末轮检测性能是否受慢速 EMA 滞后影响，并检查新增路径的直接贡献是否随权重组件改变。本次不更新参数。

## 固定协议

- 模型：首层采样与原版 V256，两者均为作业22951的第80轮。
- 权重：`output/g5_sampling_v256_full80_20261125_r1/{sampling,v256}/results/evaluated/last.pth`。raw严格加载`model`；EMA严格加载`ema.module`。
- 使用原训练冻结源码与配置，只补充V256评估工具的raw入口。模型结构、300 query、C筛选与G5保持原样。
- 完整548张验证图、FP32、总batch32、8卡，与已有EMA评估一致。两个raw模型依次评估，仅占一个节点，不指定/排除节点。
- 复用原`{sampling,v256}/final_ablation.json`中的EMA ON/OFF。两份报告已经通过12指标复现与筛选不变审计，不重复计算。
- sampling OFF关闭首层新增采样位移；V256 OFF恢复原encoder query内容。每个组件内部检查ON/OFF的筛选、粗框、分数不变；不要求raw与EMA之间筛选相同。
- raw没有已保存验证指标，不能把checkpoint中的EMA指标当作raw复现目标。raw仍要求完整严格加载、12项有限指标和完整验证集审计。

## 执行步骤

- [x] `tools/evaluate_query_content_ablation.py`增加`--component ema|model`，默认EMA兼容原工具；局部测试检查权重来源、严格加载、EMA复现和raw不误用EMA指标。
- [x] 将原冻结`src/tools/configs`复制到本次输出目录，只覆盖新增raw支持的评估入口；核对两份源权重均为epoch79/完成80轮，并保存EMA参考报告。
- [x] `slurm_files/run_query_full80_raw_ema.slurm`顺序执行sampling raw ON/OFF与V256 raw ON/OFF，记录原有采样/注意力诊断。
- [x] 汇总8组指标及raw−EMA、各组件ON−OFF；完成后更新结果文档。

## 判断规则与边界

主要指标为AP/AP50/AP75/APs（百分数），差值为百分点。

1. raw ON稳定高于EMA ON，支持末轮EMA存在性能滞后；结合OFF对比，区分差距主要发生于整个模型还是新增路径贡献。
2. raw ON明显低于EMA ON，说明当前EMA平滑有实际收益，不能把末期EMA上升直接解释为“raw更好、EMA尚未追上”。这不排除时间上的平均滞后。
3. 两者接近，则EMA滞后不足以解释新增方法收益有限。
4. ON−OFF仅表示已训练模型当前对新增路径的依赖，不替代独立训练对照。

EMA末期衰减接近0.9999，存在较长历史记忆；但两个末轮状态的比较不能单独证明训练收敛、确定最优续训长度或给出跨seed显著性。raw与EMA包含各自的参数及浮点buffer，不额外重估BN。

结果目录：`output/g5_sampling_v256_raw_ema_20261126/`。本轮不commit。

## 提交记录

作业 **23080**，单节点8GPU、两组顺序评估，未指定或排除节点。6项局部测试通过，作业脚本通过`bash -n`。日志位于本次结果目录的`slurm-23080.out/.err`。

作业已完成：`COMPLETED / 0:0`，耗时1分44秒，两组raw ON/OFF均通过。详见[结果分析](sampling_v256_raw_ema_results_23080_20261126.md)。
