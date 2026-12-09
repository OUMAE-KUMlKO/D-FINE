# 首层采样初始参考框梯度配对实验

日期：2026-11-28。沿用用户授权的轻量研究模式，不提交 commit。

## 依据与单一变量

保留 C 筛选＋复用 C 边界证据的首层空间采样＋原 G5。源为首层采样第84轮 EMA（内部 epoch83）：`output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth` 的 `ema.module`，AP30.216062/AP50 50.646424/AP75 30.239317/APs20.791150。

此前增加第二层采样、query 条件门控、点权重和切向细节均未获得可靠的高精度定位提升。切向差分减半虽恢复大部分 AP75，仍低于源模型，不继续搜索其幅度。

代码中首层 `pre_bboxes.detach()` 成为全部六层 `distance2bbox` 的初始参考框。最终定位损失能够经过 query 特征、累计分布训练原采样投影 We，但无法通过这个初始参考框直接回传。该 detach 是原设计，不称为已确认的 bug；打开它可能改善监督，也可能放大各层损失冲突。

本次仅增加默认关闭的 `pre_reference_grad`：训练时允许普通 query 的 pre 框通过初始参考框接受各层定位梯度。DN 参考框继续 detach；层间迭代参考、G5 采样几何、FGL target 继续 detach。评估前向不受该开关影响。不增加参数、采样、预测头或损失。

## 最小实现与验证

- [x] `src/zoo/dfine/dfine_decoder.py`：增加开关、保留 DN 隔离和 loss metadata detach；局部测试同值、梯度路径及参考框分支有限差分。
- [x] `tools/probe_pre_reference_grad.py`：8个真实训练 batch，以相同输入/RNG/权重比较 A/B 的全部预测、loss 和匹配；检查最终 bbox/GIoU 到 pre 框的新增梯度及 We 梯度，执行可丢弃小步更新。无需完整网络有限差分，因为其他 stop-gradient 仍保留。
- [x] `tools/train_pre_reference_grad.py`：只训练已有 `first_sampling_head.projection.weight`（18,432参数）；其他参数和 BN 缓冲区完全固定。
- [x] 在一个8GPU节点顺序运行 A原detach / B打开普通query参考梯度，每组1轮。前置诊断失败则不启动训练。
- [x] 收集 raw、EMA 和恢复源 We 的完整验证指标，比较 A/B 及源模型，写入同目录结果文档；短训练监控至结束。不由一次短训直接宣称论文级增益。

## 配对协议

两臂均严格加载同一 source84 EMA；重新建立 AdamW/scaler/仅We EMA，同 seed0、data epoch84、640弱增强、train batch16、val batch32、404次更新。LR1e-5，weight decay1.25e-4，clip0.1，AMP初始scale256/growth10000，EMA decay0.99。保留所有原 loss、Hungarian/union 匹配与归一化。

开始前全12指标应复现源权重；结束后临时恢复源 We 再评估，以确认变化仅来自 We。这里不能用“关闭首层采样”替代恢复源 We。新开关只影响训练，固定权重 ON/OFF 推理必然同值，因此不将其用作效果归因；效果由同预算 A/B 及冻结状态核验判断。

主要评价 AP/AP50/AP75/APs，raw 为主、EMA 为辅；梯度非零和训练 loss 下降只证明可优化，不证明检测收益。若一轮 B 优于 A 且 AP75/APs 不呈现此前持续退化，再决定是否扩大训练；若不支持则停止该假设并记录，不能盲目扩大长训。

最多8张GPU，不指定/排除节点。源代码、配置、计划和结果冻结到独立 output 子目录，保留工作区已有修改。

## 执行记录

作业23179，目录 `output/g5_pre_reference_grad_pair_20261128/`。模型/训练器/探针共10项局部测试通过。8个batch真实梯度检查通过：A/B所有预测、loss、matcher结果完全一致，pre loss梯度一致，DN参考梯度为零，其他状态未变化；丢弃16次优化器更新。

最终定位损失到 We 的梯度范数均值 A0.03100、B0.17950，梯度方向余弦约-0.158至0.178，表明新增分支提供了显著不同的方向。固定原union匹配的单步最终 bbox/GIoU 加权loss平均变化 A−0.0000270、B−0.0000478，均8/8 batch下降。这些仅为可优化性证据，等待完整验证指标判断实际价值。

已完成：B−A raw AP−0.021191/AP75−0.037562/APs−0.056096；EMA同样不优于对照，不扩大训练。完整记录见 [23179结果](pre_reference_grad_results_23179_20261128.md)。
