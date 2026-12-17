# 最终decoder确认监督：24970预检无信号，正式训练跳过

24970正常结束，Slurm状态COMPLETED，用时1分37秒。节点内模块6项测试（含CUDA回归）全部通过；8个rank的数值、冻结、输入对应与执行检查通过。但固定四步预检没有得到任何confirmed排序信号，因而 **没有启动正式200步训练**，四步预检更新全部丢弃。

报告的`checks_passed=true`、`passed=false`、`status=no_confirmed_signal`并不矛盾：前者表示执行及一致性检查通过，后两者表示预先声明的有效确认信号门槛未通过。`proceed_to_train=false`，随后新进程写出`training_skipped.json`并正常退出；没有更换seed、跳换数据或放宽阈值。

## 实际完成的范围

源为第86轮`best_ema.pth`中的`ema.module`，epoch=85，原新G5+C+Q、300query、六层共享宽带G5、DDF关闭。原参数及BN全部冻结，两组新建同初始化的9,281参数joint_mlp独立选择头，未加载24969训练后的头。初始完整548图的12指标精确复现源模型；这只是加载和零头检查，不是新增模型的性能结果。

按seed0、data epoch85、固定640、global batch16执行四步，共64张训练图。两组每步都先正常前向，再每图至多试放入一对候选，做第二次无梯度完整前向；随后清除override。blind使用全部计划pair；confirmed还要求换入slot自身IoU≥0.5、GT类输出在原生Top300及每类100预算内，并且该图原有正确覆盖GT没有任何损失。二者均保留原pool代理VFL与0.1排序权重，AdamW LR1e-3、weight decay0、clip1。

两臂各完成4次预检更新、零优化器跳步，这些更新已丢弃。confirmed虽然没有排序项，原VFL仍可更新新头；不能把零排序梯度误解为整个反传路径失效。正式阶段更新数为0，与“预检优化器零跳步”是不同概念。

## 确认条件与有效梯度

以下计数为8卡全局合计，两组分别统计；计数相同不额外推断各步候选身份完全相同。

| 四步累计条件 | blind | confirmed |
|---|---:|---:|
| 计划pair数 | 5 | 5 |
| 换入slot自身几何IoU≥0.5 | 5 | 5 |
| 换入slot的GT类通过Top300及每类100预算 | 0 | 0 |
| 自身几何与预算同时通过 | 0 | 0 |
| 原正确覆盖GT出现损失的图数 | 0 | 0 |
| 原正确覆盖GT损失项数 | 0 | 0 |
| 自身通过但因原GT损失被拒绝 | 0 | 0 |
| 最终确认pair数 | 0 | 0 |

通过/失败条件可以重叠，不能将各行相加当独立样本数；GT损失项数也不等于图数。本次每组5项probe均已通过几何条件，未通过的是“换入slot的GT类输出位于受限结果中”这一合并条件，没有因丢失原GT而被额外拒绝。

| 预检步 | 每组计划pair数 | confirmed使用pair数 | blind加权全局logit梯度范数 | confirmed加权全局logit梯度范数 |
|---|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 |
| 2 | 2 | 0 | 0.125261450 | 0 |
| 3 | 1 | 0 | 0.087322468 | 0 |
| 4 | 2 | 0 | 0.110567307 | 0 |

blind在非空计划pair上得到非零排序梯度，confirmed空集合对应精确零梯度，符合设计；不能据此声称confirmed模型AP下降或blind更有效，因为没有完成正式训练或效果评估。

## 执行与输出检查

8个rank均完成4步预检，全部原参数/BN buffer精确保持。两臂同batch和Torch RNG检查通过；第二次前向的原pool、原始/融合边界证据与第一次精确一致。影子学习使用第一次缓存的输入和pool，actual selection score与重算误差为0，proxy最大值与实际选择分数误差也为0。probe结束后override清除，不泄漏到下一batch或普通评估。

训练预检每个batch、每组实际执行两次完整前向，因此训练增加了正常图像采样计算；推理没有新增probe或采样。不能把“推理无新增采样”写成训练也没有额外开销。

以下正式训练产物均不存在：`training_started.json`、`train_metrics.jsonl`、`comparison_step_100.json`、`comparison_step_200.json`、`final_comparison.json`。没有100/200步评估，没有新增模型AP结果，也没有可以作为有效新方案保留的训练头。末点OFF评估属于正式训练流程，本次未执行，不能沿用24969的OFF结果冒充24970检查。

## 解释与决定

当前证据仅是这64张训练图中每组5项probe没有形成预算内的GT类输出，不能否定全数据存在可用候选；24968完整验证集的oracle正向结果也不会被这五项观察推翻。

当前日志没有进一步区分GT类分数、全局Top300排名与每类100上限各自造成多少拒绝，也没有分离最终类别预测与质量调节的贡献。因此不能把合并预算条件失败直接归因为LQE，或断言候选最终类别都错误。

停止当前硬确认训练设置，不换seed、跳数据或降低阈值强行启动正式训练。下一步仅利用已有24968/24960缓存做CPU统计，区分候选几何、GT类排序和每类上限的限制；不为此再跑GPU，也不将这一分析提前写成有效改进方案。

实验目录：`/cluster/home/zzy/D-FINE/output/c_confirmed_missed_ranking_pair_20261217/`。有效报告为`results/preflight.json`、`results/preflight_metrics.jsonl`、`results/preflight_no_signal.json`、`results/training_skipped.json`，初始加载校验为`results/initial_evaluation.json`；实际源码在`source/`。计划见[c_confirmed_missed_ranking_pair_plan_20261217.md](c_confirmed_missed_ranking_pair_plan_20261217.md)。
