# 边界条件逐点内容残差：23760预检结果

日期：2026-12-06。作业23760正常完成，1分19秒，退出码0；一个8GPU节点。候选实现及接入/梯度预检通过，尚未做精度效果训练。

## 实际结构

保留AP30.458单层模型的已训练内容头，在首层Gate/FFN之后、第一层pre-box/G5之前，增加45,312参数的内容残差。只直接更新普通300个query。

复用首层cross-attention已经读取的8head×[3,6,3]点，每点32维。q和C的384维边界证据经小投影产生条件；各尺度/head独立执行32→8→32向量变换：

```text
h(v,c) = GELU(A * LN(v) + c) - GELU(c)
delta_q = concat_heads(sum_scales,points(original_attention_weight * B * h(v,c)))
q_new = q_old_content_head + delta_q
```

B零初始化。减去零内容响应保证v为零时新增残差为零。同query的E是共享条件，不包含显式边界与采样点的几何对齐，也不将粗框外侧等同背景。

这是逐点向量内容变换，不生成新的点权重。C仅执行一次，原采样位置/注意力权重/原生cross-attention输出保持原路径，六层G5保留、DDF关闭。首层cross-attention仍只调用3次grid_sample，没有新增图像采样。

## 恒等接入验证

固定权重：`/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth`的`ema.module`，epoch87。原1284项状态逐项恢复，新头增加8项状态，共1292项；原已训练头没有被零头替换。

- 548图FP32初始验证的12项指标与来源最大偏差0。
- AP30.4580086744，AP50 50.9297397391，AP75 30.5609390021，APs21.1847107361。
- 每卡首batch新增旁路ON/OFF的pred_boxes和pred_logits逐项一致。
- 独立EMA deepcopy的对象、参数和开关不共享，其预测逐项一致。
- 这些指标是零旁路下原模型的复现，不是新方法的精度提升结果。

## 两步真实AMP/DDP检查

沿用原训练集、完整criterion及aux/DN监督，data epoch88弱增强640输入，每GPU2张图。仅新增头使用AdamW、LR1e-4；原模型参数和BN冻结。本设置仅检查梯度链路，不作为效果训练协议。

8个rank均成功更新2次、零跳步，scaler保持256，新增头梯度同步。每次前向DN前缀逐项不变，首层原生grid_sample次数为3；旧模型参数没有梯度，BN状态不变。

| 梯度/状态 | 第1步 | 第2步 |
|---|---:|---:|
| 全损失对输出B的同步梯度范数 | 0.0343233 | 0.0260560 |
| 全损失对输入A的同步梯度范数 | 0 | 0.0000428540 |
| 全损失对条件路径的同步梯度范数 | 0 | 0.0000236804 |
| 最终L1+GIoU对B的各rank梯度范数范围 | 0.002391～0.009710 | 0.001823～0.008255 |

第一步A/条件路径梯度为零是B零初始化的预期行为；B更新后第二步已连通内部梯度。两步后B最大绝对变化0.000200133。临时更新权重没有保存，不继续用于训练或评估。

## 局部测试与文件

共7项局部测试通过：原核心输出/三尺度汇聚精确一致及采样次数；旧头非零时新增零旁路恒等（含CPU BF16 AMP）；DN和开关；零点内容零残差；同汇聚均值而点分布不同可产生不同残差；两步梯度及EMA/缓存独立；严格状态合并与旧状态冻结。

- 模块：`tools/query_boundary_point_content.py`。
- 真实预检：`tools/preflight_query_boundary_point_content.py`。
- 测试：`tests/test_query_boundary_point_content.py`、`tests/test_preflight_boundary_point_content.py`。
- Slurm：`slurm_files/run_boundary_point_content_preflight.slurm`，shell语法检查通过。
- 计划：`docs/query_improve_research/boundary_point_content_plan_20261206.md`。
- 完整结果：`output/g5_boundary_point_content_preflight_20261206/results/preflight.json`及`initial_validation.json`；运行源码在同目录的`source/`。

没有改动原检测器文件或训练入口，没有commit，没有长训练。

## 下一步意义

本轮证明新增结构能在不破坏起点的情况下接入，并接收真实最终定位监督。尚未证明它能提高AP、保护训练后的好query，或证明原汇聚存在信息瓶颈。

下一项效果实验应做参数量相同的处理顺序对照：两组都保留旧内容头和相同新增参数，分别“逐点非线性后汇聚”与“按原权重汇聚后非线性”。后者保留每尺度/head注意力总量，避免额外改变幅度。训练协议必须一致；不能仅将本候选与没有新增参数的30.458起点比较，就把差异归因于逐点变换。

本轮没有把已持续退化的后期续训协议再用于筛选新结构。效果训练的初始化、适配范围及轮次需要在下一阶段确定。
