# Query条件化首层边界采样：实施与短训练方案

日期：2026-11-28。用户已批准实施和微调。保留C筛选＋复用边界证据的首层采样＋原G5，不延伸第二层，不改变统一位移范围。

## 单一研究假设

现有首层头只读取C边界证据，缺少选中query内容条件。统一放大位移只有+0.0205 AP，AP75未提高，且未发现明确的尺度门控规律。因此检验：query相关的证据通道调制能否改善各采样点位移的方向和相对大小，而不是再调一个全局系数。该假设尚未得到验证。

## 结构和兼容性

输入为C已缓存的`E[B,300,4,3,32]`和选中原encoder内容`q[B,300,256]`。q继续detach，原query内容、参考框和筛选不变。

```
z = 原首层head.norm(E.flatten(2)).reshape(E.shape)
g = 1 + tanh(Wq * LayerNorm(q.detach()))      # [B,300,32]
delta = 2 * tanh(原We * flatten(z * g[:, :, None, None, :]))
```

Wq为无bias的256→32线性层，零初始化，新增8,192参数；query LayerNorm不带可训练affine。g初始全1，完整保留原head归一化和We，起点应与第84轮模型逐项一致。每图新增线性乘加约2.46M MAC，继续复用同一E，不增加证据采样或原注意力点数。

仍仅改变首层stride8的8头×3点，单轴±2输入像素；DN位移为0，其他层/尺度不变，300 query、G5六层和DDF关闭不变。已有G5门控修正定位分布，新条件影响首层读取特征的位置；当前并未实现G5内部也免采样的最终目标。

模型入口：`DFINEBoundaryScore.first_sampling_query_conditioned=True`。新增状态仅`first_sampling_head.query_projection.weight`，形状(32,256)。默认False保持旧模型兼容。

## 干预和梯度

首层head的`condition_mode`：

- `normal`：使用对应query条件。
- `off`：仅去掉新条件调制，原首层采样头始终开启；应精确回到第84轮源模型。
- `shuffle`：仅在每张图内打乱新分支的query条件，保持主query内容、E、选择和框不变。固定seed0的无自配排列保证复现，不改变全局RNG。

梯度路径为Wq→g→调制后的证据→原非零We→位移→可微采样→原decoder损失。q/E作为固定输入不妨碍Wq得到梯度；硬TopK无需可导。不对新分支之后的decoder使用no_grad，不新增loss。GPU预检要求pre-box、首层G5后、最终框的L1/GIoU梯度到Wq均有限且非零。

正常条件有益、打乱后收益下降才支持“对应的query条件有用”；打乱是机制诊断，不能单独证明收益可以泛化。

## 初始化与四轮训练

唯一源：`output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth`，epoch83/累计84轮，读取`ema.module`，AP30.216062/AP75 30.239317/APs20.791150。

只允许缺少零初始化的Wq，全部旧状态严格加载；旧首层We也必须冻结。source84的参考为`output/g5_sampling_v256_best_onoff_20261128/sampling/ablation.json`的**enabled_metrics**，不是其中关闭首层的disabled_metrics。

仅Wq训练4轮，seed0，单节点8GPU，batch16/val32。数据绝对epoch84–87，沿用stop_epoch72后的640弱增强，不重启强增强。新建AdamW：lr1e-4、betas(.9,.999)、wd1.25e-4、clip0.1；AMP初始256、growth_interval10000；criterion输入FP32，保留原VFL/L1/GIoU/FGL与encoder池监督。

旧参数和BN运行统计固定；EMA decay0.99仅平均新Wq，真实optimizer更新成功后才更新EMA。训练前完整验证normal/off与源12指标一致；每轮raw normal/off和EMA normal，OFF与源指标核对，旧参数及BN逐项不变审计。保存last、best_raw、best_ema并区分raw_metrics与EMA metrics。

该阶段只回答固定有效模型上新增条件是否有用，不代表联合训练上限；没有充分收益前不启动长训练。

## 实施分工和完成条件

1. 模型：`src/zoo/dfine/boundary_sampling.py`、`boundary_score.py`；局部测试零初始化完整输出、q条件隔离、证据复用、实际梯度。
2. 训练：`tools/train_query_condition_sampling.py`；局部测试严格加载、冻结/EMA/AMP计数和验证模式恢复。
3. 诊断：`tools/probe_query_condition_sampling.py`、`tools/evaluate_query_condition_sampling.py`；单GPU3次真实AMP更新预检后全部丢弃。末轮raw/EMA分别做normal/off/shuffle，正常指标须复现保存值，OFF须复现源模型。
4. 完整548图、FP32、val batch32，保存pre-box/首层G5/最终框的共同C粗框Hungarian匹配几何；一组匹配供全部条件复用，不能对最终框重新匹配。关闭条件时首层位移非零，审计应比较实际两条件位移差，不能沿用“OFF位移为零”的旧断言。
5. 新条件参数/门控分布、ON/OFF及打乱结果分别报告。固定GT几何不是覆盖率，GT仅用于离线指标，不参与推理。

实验目录：`output/g5_query_condition_sampling_head4_20261128/`，保存冻结源码、配置、manifest、预检与最终报告。最多同时8GPU，不指定或排除节点。保留已有未提交内容，不自动commit。

## 实施与启动记录

作业**23167**已于2026-11-28提交并运行。新增模型、训练、诊断22项测试和原首/二层9项回归测试共31项通过；冻结源码路径下的权重路径校验已覆盖。真实CPU模型装配严格加载旧权重，总参数31,583,572，唯一可训练参数为Wq的8,192项。

GPU预检通过：normal/off/shuffle在零初始化时六层框、最终预测和前端内容/选择/证据逐项一致；3次AMP真实更新全部成功、无跳步，旧参数与BN统计逐项不变。首步pre-box/首层G5/最终定位梯度范数分别0.138627/0.009070/0.029458；第三次前向门控范围约[0.97510,1.02441]，表明新条件已实际改变证据。预检权重全部丢弃，正式训练重新加载源EMA。

正式训练前完整548图验证通过：normal和off全部12项指标与源权重相等，最大差0；AP/AP50/AP75/APs为30.216062/50.646424/30.239317/20.791150。正式第1轮首步loss25.843807、梯度范数0.084288、成功更新1次、跳步0、AMP scale256。以上为启动时记录，最终结果见下文。

任务结束会自动评估末轮raw与EMA，分别执行normal/off/shuffle三条件，并写入`final_model_ablation.json`、`final_ema_ablation.json`及固定GT配对文件。每轮指标在`results/metrics.jsonl`，运行状态在`results/status.json`，GPU预检记录在`preflight.json`。

## 完成记录

23167已完成4轮及全部三条件评估，退出0:0，耗时29分38秒。1616次更新全部成功、0跳步，旧参数和BN固定；所有OFF指标精确复现源模型。末轮EMA normal为AP30.231781/AP75 30.226974/APs20.840375，相对OFF分别+0.015720/−0.012342/+0.049225个百分点；shuffle的APs20.844484略高。正常query条件有微弱AP/平均几何优势，但没有形成足够的检测收益。保持原第84轮主模型，不原样续训该新头，详见[结果分析](query_condition_sampling_results_23167_20261128.md)。
