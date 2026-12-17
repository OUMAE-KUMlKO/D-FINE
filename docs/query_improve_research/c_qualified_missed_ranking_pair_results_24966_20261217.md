# 合格漏选候选排序约束：24966完成，停止当前损失设置

24966正常完成，Slurm用时3分38秒，退出码0。control/ranking两组各200次成功更新、零跳步，8个rank均通过检查。排序信号确实进入训练，但100/200步的AP、APs均未超过control或源模型。200步ranking相对control为 **−0.002261 AP、−0.012967 APs**，相对源模型为 **−0.028675 AP、−0.020804 APs**。停止当前损失设置，不扫描权重、不延长、不长训。

## 实验范围与对照

两组从同一第86轮`best_ema.pth`中的`ema.module`出发，epoch=85，源AP30.354534/APs20.965211；不是归档30.5270 raw。只训练原C的`boundary_encoder`、`fusion`、`delta_projection`，共20,832参数。其余原参数及全部BN buffer冻结，保留完整新G5+C+Q、300query、六层共享宽带G5、DDF关闭。没有新增参数、图像采样或推理结构。

control只用原完整pool1200 VFL（alpha0.75、gamma2、权重1）；ranking额外加0.1倍排序损失。正例来自各组当前pool Hungarian对应，要求未入选、粗框IoU≥0.5、C主类正确，且其GT在当前最终正确类别Top300、每类最多100项的IoU≥0.5覆盖中缺失。负例从入选但既非pool匹配正例、最终query也未贡献上述GT覆盖的候选中选取，每图取C最大类logit最低者。目标选择detach，仅训练时使用GT；共享C参数更新仍可能影响其他query，不声称绝对保护。

实际检测器FP32 eval/no_grad，外置DDP引用原三个MLP模块重算live logits；VFL按全rank平均GT数归一化，排序项按全rank平均pair数归一化，两者下限均为1。AdamW LR1e-4、weight decay0、clip1；seed0、data epoch85、固定640、global batch16，两组同batch及Torch RNG。两步预检更新丢弃，正式训练以新进程重新从源权重开始，没有新EMA。

**原C评分权重已更新，关闭训练损失不能恢复原模型。** 本次有效对照是独立control及固定源模型，不做所谓同权重OFF精确恢复检查；“冻结状态精确”仅指未训练的原参数和全部buffer。

## 完整548图检测结果

各指标为百分数，差值为百分点。保留两个预定评估点，不挑选其他峰值。

| 模型 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|
| 源模型 | 30.354534 | 50.904837 | 30.475263 | 20.965211 |
| control，100步 | 30.337781 | 50.904325 | 30.371248 | 20.939418 |
| ranking，100步 | 30.326049 | 50.926161 | 30.335947 | 20.929766 |
| control，200步 | 30.328119 | 50.923791 | 30.359800 | 20.957373 |
| ranking，200步 | 30.325859 | 50.914830 | 30.337240 | 20.944406 |

| 评估点 | ranking−control AP | ranking−control APs | ranking−源 AP | ranking−源 APs |
|---|---:|---:|---:|---:|
| 100步 | −0.011732 | −0.009653 | −0.028485 | −0.035445 |
| 200步 | −0.002261 | −0.012967 | −0.028675 | −0.020804 |

200步ranking相对control的AP75也下降0.022560。差值较小，不能据此声称普遍有害，但本试验没有满足相对control和源模型的一致正收益条件，更未达到约+0.15 AP/+0.10 APs的进一步确认标准。

## 排序监督确实生效

| 正式训练统计 | control | ranking |
|---|---:|---:|
| 成功更新 / 跳步 | 200 / 0 | 200 / 0 |
| 存在全局pair的步数 | 189 / 200 | 189 / 200 |
| 全局pair累计次数 | 1,558 | 1,544 |
| 每步平均全局pair数 | 7.79 | 7.72 |
| 每步全局pair数范围 | 0—61 | 0—61 |
| C参数裁剪前梯度范数范围 | 0.062020—0.256621 | 0.106146—1.004156 |

control也计算同规则的pair统计，但排序项权重为0。累计次数不是独立GT数，也不是新增检出数。每组的Hungarian、入选集合及最终漏检条件随各自模型变化，因而pair集合并非固定或两组完全相同；不能把两组排序loss差值或不同时点loss差值当作同一目标上的学习改善。

两步8卡预检中，第一步全局pair数为0，排序loss及logit梯度为0，这是合法空集合情况，原VFL仍可更新。第二步全局有6对，只有rank2、6、7局部非空，分别为1、1、4对；其余rank局部为0并不表示监督失效。第二步各rank logit梯度拼接的L2范数为3.232861，乘0.1后为 **0.323286**。非空pair通过正例GT logit向上、负例当前最大类logit向下的梯度方向检查。

该logit检查使用`autograd.grad`停在live logits，没有额外对参数反传；每组C参数只接收一次VFL与加权排序项合并后的backward。预检C参数梯度跨rank同步最大绝对误差为7.450581×10⁻⁹。正式训练中梯度保持有限且非零，不存在“没有pair、没有梯度所以没有学习”的整体解释；这也不等于已经学到有效的检测改进。

## 一致性、决定与下一步边界

初始两组预测和完整548图12指标精确复现源模型。两步预检和正式训练均保持其余原参数及全部buffer精确一致；两组实际C logits与影子重算的最大绝对误差均为0，捕获的实际pool未被影子前向覆盖，同batch/Torch RNG检查通过。正式训练全部8个rank各完成200步、零跳步。

停止此0.1权重排序损失设置，不继续扫描权重、延长或长训练；不把结论推广为C没有优化余地。下一步计划仅做只读oracle诊断：把明确合格却漏选的候选实际送入decoder，检验它是否真能增加最终覆盖。这将是使用GT选择候选的信息验证，不是可部署的性能模型，也不把oracle结果当作AP提升。该下一步在本报告整理时尚未提交，不以当前负面结果自动启动其他训练。

实验目录：`/cluster/home/zzy/D-FINE/output/c_qualified_missed_ranking_pair_20261217/`。主要结果位于`results/final_comparison.json`，两点评估为`results/comparison_step_100.json`、`results/comparison_step_200.json`；初始复现、预检和训练轨迹分别为`results/initial_evaluation.json`、`results/preflight.json`、`results/train_metrics.jsonl`。每组每点评分模块及优化器保存为`results/{control,ranking}_step_{100,200}.pth`，载入时需配合源checkpoint，不是独立完整检测器权重。实际源码在`source/`。计划见[c_qualified_missed_ranking_pair_plan_20261217.md](c_qualified_missed_ranking_pair_plan_20261217.md)。
