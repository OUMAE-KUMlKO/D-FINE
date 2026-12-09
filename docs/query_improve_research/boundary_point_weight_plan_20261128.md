# 边界证据引导的首层采样点权重重分配

日期：2026-11-28。用户授权自主改进并训练：短训练必须跟到完成、分析并继续推进；40轮及以上训练确认启动后停止跟踪。保留已有改动，不自动commit，最多同时单节点8GPU，不指定/排除节点。

## 与此前路线的区别

当前有效首层模块改变采样位置；原跨注意力权重仍由query预测。query内容重构、额外第二层位移、统一位移幅度和query通道门控尚未形成足够收益。本轮改为利用同一份C边界证据调整现有采样点的贡献，固定位置和stride8总权重，直接检验点间特征组合。

不是V256的额外内容注入，不改变C筛选、query内容/初始参考框，也不改变G5分布细化。原首层位移头、300 queries、6层G5和DDF关闭全部保留。

## 单一新增模块

同一缓存`E[B,300,4,3,32]` → 无affine LayerNorm384 → 无bias Linear384→24 → `2*tanh` → `delta[B,300,8,3]`。新增9216参数`first_weight_head.projection.weight`，全零初始化，不增加证据采样或采样点数，约2.76M MAC/图。

令a为首层每个head原stride8三个点的注意力权重，在FP32中计算：

```
weighted = a * exp(delta)
mass = sum(a)
den = sum(weighted)
scale = mass / where(den > 0, den, 1)
a_new = weighted * scale
```

随后转回原dtype，与其他尺度原权重拼接。各head的stride8总mass保留（非零干预后容许浮点精度误差），其他尺度权重及全部采样位置逐项不变。DN偏置补0。delta=0时比值先算为1，再乘，保证原权重精确复现；不能以零偏置early-return切断梯度，也不能先做0/0再where。

本模块只能在已有三点之间分配质量，无法激活原权重为0的点，也不能突破采样点特征相似或stride8质量过低的限制。delta共同平移无效，诊断应关注三点间中心化差异。

## 初始化、梯度与短实验

源权重：`output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth`，epoch83/累计84轮，EMA，AP30.216062。新query通道门控关闭、第二层采样关闭，统一位移alpha=1。

只允许新增零W缺失，其余状态严格加载。初始ON/OFF完整12指标必须复现源报告`output/g5_sampling_v256_best_onoff_20261128/sampling/ablation.json`的enabled_metrics。OFF仅关闭新重分配，保留原首层采样。

旧全部参数和BN固定，只训练新W4轮。seed0，8GPU，batch16/val32，数据绝对epoch84–87，stop_epoch72后的640弱增强。AdamW lr1e-4、wd1.25e-4、clip0.1，AMP初始256/growth10000，criterion FP32；EMA.99仅平均新W，按真实成功optimizer更新计数。不恢复旧optimizer/scaler，不增loss。

原pre-box/首层G5/最终定位损失通过加权求和直接给新W梯度，不依赖TopK或detached参考框可导。先单GPUbatch2/640预检3次真实AMP更新，确认梯度非零且有限、旧状态不变，更新全部丢弃后正式训练。

每轮raw ON/OFF和EMA ON，OFF须复现源指标；末轮raw/EMA分别做ON/OFF及三阶段固定GT几何，记录每head三点条件概率改变量、delta中心化幅度/接近限幅比例、stride8 mass、首层attention输出相对变化。固定GT使用共同C粗框的一次Hungarian匹配，不代表独立目标覆盖。

## 文件与执行顺序

- 模型：`boundary_sampling.py`、`boundary_score.py`、`dfine_decoder.py`的第一层权重路径；默认关闭兼容旧模型。
- 入口：`tools/train_boundary_point_weight.py`、`probe_boundary_point_weight.py`、`evaluate_boundary_point_weight.py`。
- 准备与调度：`tools/prepare_boundary_point_weight.py`、`slurm_files/run_boundary_point_weight.slurm`。
- 每组源码/配置/权重/报告分别冻结保存；本次短实验目录`output/g5_boundary_point_weight_head4_20261128/`。

## 根据结果继续推进

短训练不在提交后结束任务。跟踪到全部训练和消融完成，再依据实际结果选择下一步：

1. 检测和定位获得明确一致收益：保留作用点，设计联合适配的长训练，确认40轮或以上任务正常启动后停止跟踪。
2. 权重改变很大且AP下降：先核对中心化delta与饱和程度，可用固定权重减半强度检验过调，再调整偏置范围或学习率继续短实验。
3. 新W/权重几乎不变：区分梯度失效、原分布过尖和三点特征差异不足，依据诊断修正，不盲目延长。
4. 重分配充分但无净收益：受限的点内自由度可能不足；下一轮考虑边界证据控制跨尺度mass分配或必要的读取模块联合适配，保持单一可检验变化。

上述为决策规则，不是预先承诺新模块有效；不为了满足长训练长度而跳过短实验结果分析。

## 当前进度

模型、训练及诊断工具正在实施与局部验证；尚未提交GPU任务。

实际提交：作业 **23168**，结果目录 `output/g5_boundary_point_weight_head4_20261128/`。新增模块6项、原模块15项、训练入口8项、诊断6项局部测试通过；CPU严格组装确认仅新增9,216参数可训练。
