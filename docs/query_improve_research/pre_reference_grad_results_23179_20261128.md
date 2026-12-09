# 初始参考框梯度配对实验：23179

## 结论

打开普通 query 的初始参考框梯度没有带来收益，不扩大该设置的训练预算。继续保留 source84 的 **C筛选＋共享边界证据的首层空间采样＋原G5**。`pre_reference_grad` 默认关闭，不改变既有模型行为。

本轮证明了新增梯度真实存在、前向及初始化一致，但没有证明原 detach 是实际性能瓶颈。结论限定为：固定其他参数、仅更新采样投影、该学习率和一轮预算下，打开连接不优于原路径；不能外推为从头联合训练一定无效。

## 方法与协议

源：`output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth`，`ema.module`，内部epoch83/完成84轮。

A：原 `pre_bboxes.detach()`。B：训练时普通query的 `pre_bboxes` 直接进入六层定位解码的初始参考框，允许各层原L1/GIoU沿该分支反传。DN、逐层迭代参考、G5取样几何、FGL参考target均保持detach。固定权重的前向预测精确一致，开关只改变训练梯度，因此不能用固定权重推理ON/OFF来检验这个训练策略。

两臂只更新已有 `first_sampling_head.projection.weight` 的18,432参数；其余参数和BN固定。各自严格加载同一源EMA，重新建立optimizer/scaler/仅该投影的EMA。seed0、data epoch84、640弱增强、train16/val32、AdamW LR1e-5、weight decay1.25e-4、clip0.1、AMP scale256、EMA0.99，原全部loss及匹配规则不变。两组在同一8GPU节点顺序运行，各404次更新。

## 完整验证结果

单位为百分点；同一548张验证集，raw为主，EMA辅助。

| 模型 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|
| source84 EMA | 30.216062 | 50.646424 | 30.239317 | 20.791150 |
| A 原detach，raw | 30.216102 | 50.638692 | 30.183916 | 20.817393 |
| B 打开连接，raw | 30.194911 | 50.607019 | 30.146354 | 20.761298 |
| A 原detach，EMA | 30.223135 | 50.638817 | 30.227510 | 20.814902 |
| B 打开连接，EMA | 30.196085 | 50.636603 | 30.166091 | 20.803708 |

- B−A raw：AP−0.021191、AP50−0.031674、AP75−0.037562、APs−0.056096。
- B−A EMA：AP−0.027049、AP50−0.002215、AP75−0.061419、APs−0.011194。
- B raw相对源：AP−0.021151、AP75−0.092963、APs−0.029853。
- B EMA相对源：AP−0.019976、AP75−0.073225、APs+0.012558。

## 必要验证与解释

1. 模型、训练入口、探针共10项局部测试通过，包括独立 `distance2bbox` 参考梯度有限差分、DN隔离、eval同值、冻结状态及源权重恢复。
2. 8个真实batch在同输入/权重/RNG下，A/B全部输出、所有loss、matcher结果完全一致；pre loss对采样投影的梯度一致。最终定位loss对pre框的梯度A不存在、B普通query非零且DN为零。16次探针更新全部丢弃。
3. 探针最终定位loss到We的梯度范数均值由0.03100变为0.17950，方向余弦−0.158至0.178。新增分支显著改变优化方向，不是空接线。
4. 探针单步后，沿用原最终框union的固定query/GT匹配、归一化和权重，最终定位loss平均变化A−0.0000270、B−0.0000478，均8/8下降。该训练batch上的局部下降没有转化为验证收益。
5. 完整一轮中平均裁剪前总梯度范数A0.20050、B0.53655；平均训练总loss A30.313945、B30.312771，差异很小。没有充分证据将指标下降归因于梯度爆炸、匹配错误或EMA滞后；raw和EMA均不优于对照。
6. 两臂均404次实际更新、0跳步。初始化和末轮恢复源We的全部12验证指标与源完全相同（最大偏差0）；逐tensor确认其余参数和BN未变。这里恢复的是源We，始终保留首层采样。

此前增加切向信息、调整点权重/尺度质量，及本轮加强参考框梯度，均说明“模块有真实作用、局部定位loss改善”不足以保证高IoU检测收益。本轮负结果不否定原首层采样已验证的ON/OFF收益，也不能用来证明detach普遍有益。

## 后续固定GT诊断（作业23180）

结果：`output/g5_final_sampling_objective_20261128/geometry/report.json`，逐目标记录同目录`pairs.json.gz`。全548图，552次实际推理样本去除4个padding重复；原图GT38759、固定匹配38725，其中小目标26541。只对源C粗框做一次Hungarian，三份权重及pre/首层G5/final共享query–GT对应关系。所有非We权重及C输入完全相同。下表是小目标相对source的平均IoU变化：

| 路径 | pre框 | 首层G5 | 最终框 |
|---|---:|---:|---:|
| A原detach | +0.000702 | +0.000312 | +0.000215 |
| B打开参考梯度 | −0.000609 | −0.000537 | −0.000032 |

B先损伤pre框，后续G5缓解而非制造了这部分损伤。B相对A的最终小目标IoU−0.000246，四边平均绝对误差+0.000809原图像素，IoU≥0.75净跨越−28（76升/104降）。

按source**最终**IoU固定分层，B相对source的小目标最终IoU变化：<0.5组+0.000045，0.5–0.75组+0.000078，≥0.75组−0.000208。高质量组平均质量损失，与AP75退化方向一致。该组仍有52.84%样本改善，说明改善比例不能替代变化幅度。A三组均为正。这里的固定C粗框Hungarian对应与COCO按类别/分数匹配不同，几何改善不等同于AP提升。

## 后续边界

不基于本结果追加40轮、不替换source84、不继续盲目放大或缩小该梯度。已继续作业23180，恢复原detach，单独检验最终框L1/GIoU监督，保持C筛选、原G5和原union匹配不变。几何损益提示监督取舍，但尚不足以断言高低IoU分组的梯度必然相互冲突。

## 文件与作业

- 作业23179：COMPLETED，ExitCode0:0，用时14分48秒，单节点8GPU，无指定/排除节点。
- 冻结源码/配置：`output/g5_pre_reference_grad_pair_20261128/source/`，配置 `configs/paired.yml`。
- 真实梯度诊断：`output/g5_pre_reference_grad_pair_20261128/preflight.json`。
- 对照权重/指标：`output/g5_pre_reference_grad_pair_20261128/arm0/last.pth`、`metrics.jsonl`、`status.json`。
- 实验权重/指标：`output/g5_pre_reference_grad_pair_20261128/arm1/last.pth`、`metrics.jsonl`、`status.json`。
- 两份权重均含 `model` 和 `ema.module`；provenance记录完整初始化和训练约束。
- 入口：`tools/probe_pre_reference_grad.py`、`tools/train_pre_reference_grad.py`、`slurm_files/run_pre_reference_grad.slurm`。
- 模型修改仅增加 `src/zoo/dfine/dfine_decoder.py` 的可选训练梯度连接；已有未提交修改保留。本轮未commit。
