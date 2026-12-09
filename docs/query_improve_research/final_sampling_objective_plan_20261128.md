# 首层采样的最终框定位监督

## 本轮目标

用户要求负结果后继续推进。保留已有效的 C筛选＋共享边界证据首层采样＋G5。23179已验证打开初始参考梯度无收益，恢复默认detach；下一次只改变采样头采用的训练目标，检验原多层监督与最终定位目标的取舍。

不同时切换一对一匹配、添加teacher、新头或新损失。三个候选中优先采用“最终框定位监督”：它不改变前向与原匹配；“最终一对一监督”会额外改变正样本/归一化；“teacher保护准确框”会引入额外前向和损失，留待证据支持。

## 实施顺序

- [x] 固定23179两臂raw和source84，运行同GT配对几何诊断。仅替换We；C粗框只Hungarian匹配一次，复用至三个模型及pre/firstG5/final阶段。按GT原图面积和source最终IoU分组，检查最终IoU、四边像素误差、改善比例与0.75跨越数。全548图、8GPU、val32、去除DistributedSampler重复补齐；不重复计算已有AP。
- [x] `tools/train_pre_reference_grad.py` 增加 `--objective final_boxes`，默认 `all` 保持旧行为。完整原criterion仍运行，反传只使用已加权的 `loss_bbox + loss_giou`，不再次乘5/2。原union匹配、跨卡query数normalizer、pre/aux/encoder参与匹配均保留。
- [x] 8个真实训练batch，同源权重和RNG，对比全loss与最终框loss的We梯度及可丢弃单步更新；更新后沿用原union固定query/GT，按source最终IoU分组，避免重匹配/换组制造改善。
- [x] 梯度及数值检查通过后，进行1轮final_boxes训练，复用23179-A作为同初值同预算原全loss对照；训练期间跟踪至完成并分析。

以上步骤已由作业23180完成。raw AP/AP75/APs相对source分别+0.020022/+0.035417/+0.039346；继续单变量40轮低学习率验证。见[短实验结果](final_sampling_objective_results_23180_20261128.md)及[40轮计划](final_sampling_long_plan_20261128.md)。

## 不变条件

源 `output/g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth` 的epoch83 EMA。只更新已有We（18,432参数）；所有其他参数和BN固定，300query、DDF关、6层G5不变。seed0/data epoch84、640弱增强、train16/val32、404次更新、AdamW LR1e-5、WD1.25e-4、clip0.1、AMP256/growth10000、仅We EMA0.99。`pre_reference_grad=False`。

梯度由最终框经过query、累计边界分布和G5可导分支回到We；初始/迭代参考及取样几何沿用原detach。目标不直接反传pre/DN/辅助loss，但仍完整计算并记录它们，保持union匹配不变。

初始化和末轮临时恢复源We都应复现全部12项指标；raw为主要评价、EMA辅助。学习率/数据/损失权重/源权重不做并行搜索。最多一个8GPU节点，不指定节点，不自动commit。

## 后续判断

根据AP/AP75/APs与固定GT几何共同判断。若最终定位改善但AP不改善，优先检查分类与定位的目标取舍；若各项均无改善，再单独检验匹配/监督对象，避免继续放大梯度或堆模块。负结果写入本目录后继续形成下一项有针对性的实验，不把失败方案扩大长训。
