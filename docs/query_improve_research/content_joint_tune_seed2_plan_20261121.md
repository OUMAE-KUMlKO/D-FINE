# Seed2解冻G5后的短程成对微调

日期：2026-11-21。用户批准按上一轮建议推进。沿用stop-that-shit轻量模式；本计划补齐已批准方案的训练参数和验证细节，不改query结构。

## 问题与比较

固定seed2，用上一阶段各组第5轮EMA分别初始化：

- A：`output/g5_frozen_frontend_joint_seed2_20261120/results/c_frontend/last.pth`。
- B：`output/g5_frozen_frontend_joint_seed2_20261120/results/c_frontend_content/last.pth`。

两组G5参数及缓冲区初值必须逐位相同，评分前端保留各自已训练状态，B完整保留已训练内容头。严格加载完整`ema.module`，不重新初始化任何已有头、不混用原始`model`权重。

主要问题是：在相同追加预算的端到端适配后，B相对A的AP/AP75/APs收益能否保留。解冻前差值为+0.184353/+0.205740/+0.111790个百分点，完整初始指标由各自checkpoint读取并重新评估核对；不要求两个已训练模型初始指标相等，也不套用历史C的AP。

本轮两个模型均使用原α=1，不引入32像素条件增强。C筛选规则、1200候选池、300个decoder query、初始框及detach、六层G5、DDF关闭和已有损失保持不变。

## 固定追加训练协议

- 每组追加4轮，总batch16，seed=2，两组在单个8GPU节点上顺序训练。
- 恢复模型原配置允许训练的backbone、encoder、decoder、refiner及frontend参数；不沿用上一阶段的整体G5冻结开关。HGNet原配置的stem冻结与FrozenBatchNorm限制保留，两组一致。不是把原有固定缓冲区强行变成可训练参数。
- 沿用已有成对续训学习率：backbone 1e-5，encoder/decoder/refiner 2.5e-5，评分前端与内容头1e-3；AdamW，betas=(0.9,0.999)，非norm权重衰减1.25e-4，norm权重衰减0，梯度裁剪0.1，固定学习率。
- 重新建立optimizer、AMP scaler（init_scale=1024）和全模型EMA（decay=0.999，warmups=0）；不恢复前一阶段优化器状态。两组使用同样的增强重启、数据顺序种子和多尺度设置。
- 使用训练时AMP、FP32损失与原验证流程。验证总batch32、548张图。主比较使用追加第4轮EMA；best作为补充，不重选预算。

两组已训练评分前端不相同，因此这是一项“在既有成对训练基础上继续适配”的方法对照，不是声称除内容头外所有前端参数初值相同。

## 最小实现

- `tools/train_query_content.py`增加`joint_tune`与`joint_capacity`，原实验模式保留。
- 新模式完整加载各自训练EMA，校验各自全部12项初始COCO指标；使用原生可训练范围和全模型EMA。
- `joint_capacity`对每组在最大800输入尺度、每GPU batch2上进行两次真实AMP/Adam更新，覆盖优化器状态分配与第二步峰值；检查backbone/encoder/decoder/refiner/frontend，以及B的content_head确有有限非零梯度与参数更新。预检权重不写回训练初值，正式训练从原checkpoint重新加载。
- 新的打包/比较工具记录共同G5初值、每组来源和预设预算，输出各组相对自身初值的变化、最终B-A差值及该差值相对微调前的变化。

## 必要验证与执行门槛

- [x] CPU测试覆盖完整训练EMA恢复、漏载/错载拒绝、各自12指标验证、四轮/batch16/all协议，以及同预算比较拒绝不完整/跳步/不等预算结果。
- [x] 冻结本轮源码、配置、来源与计划，核实两组共同G5初值。
- [x] 两组最大尺度分布式容量/梯度预检均通过后，才进入正式训练。
- [x] 正式训练分别复现各自初始12指标，确认有效更新。
- [x] 完成后检查两组追加轮数、有效更新数、AMP跳步、末轮指标及收益变化（本次严格零跳步协议未通过）。

任何一组预检失败都停止正式训练；先修复实际问题，不能单独降低某组batch或预算。容量诊断按rank分别记录梯度数值，只要求计数与有效性一致，不要求不同数据的梯度数值相同。

## 结果解释

重点同时看最终B-A与追加前B-A，不能把两组继续训练带来的共同提升归因于内容头或解冻。没有加入同预算继续冻结的第三组，因此本轮也不单独证明解冻策略优于继续冻结。

若内容收益仍保留且训练稳定，再考虑其他seed；若明显缩小、消失或定位退化，先分析适配过程，不追加模块或损失补救。

产物目录：`output/g5_query_content_joint_tune_seed2_20261121/`，含`source/`、`manifest.json`、`capacity/`、`results/`和`joint_tune_comparison.json`。所有研究文档继续放在`docs/query_improve_research/`。不自动commit，最多同时8GPU，不指定或排除节点。

## 执行记录

新增训练模式8项CPU测试、同预算比较3项测试及受影响旧模式30项测试通过；CLI加载和Slurm语法检查通过。准备时实际读取两组seed2末轮EMA，确认非frontend的共同G5状态逐位相同；各自初始AP为29.170746、29.355099。

作业 **22370** 已提交，脚本先顺序执行A/B两组`joint_capacity`，全部通过后再顺序执行A/B两组`joint_tune`。预检细节按rank保存在`capacity/<group>/status.json`，正式训练和最终同预算比较留存在上述产物目录。

两组GPU预检均完成：每组2次有效Adam/EMA更新、0跳步，8个rank的backbone/encoder/decoder/refiner/frontend均有有限非零梯度和实际参数及EMA变化；B组content_head同样通过。峰值显存分别5199.22/5204.99 MiB。预检结果没有写回初值。

正式A组启动时：初始AP29.170746，全部12指标与自己的来源checkpoint偏差为0；epoch0、step0完成有效更新，AMP scale=1024。B组随后从自身原checkpoint重新加载并执行初始12指标检查。

## 2026-11-22完成核对

两组均完成4轮，初始12指标与各自checkpoint均精确复现；各1616次尝试、1615次有效更新、1次AMP跳步。两组跳步均发生在第一轮，记录显示step50至100之间scale由1024降至512，之后没有新增跳步；日志未记录精确异常batch。由于未满足预设零跳步/1616有效更新要求，原比较保持`comparable=false`，作业最终FAILED、退出码4，用时1小时35分28秒；这不是训练中途崩溃。

末轮A/B的AP为29.448280/29.430067，B-A为−0.018213；AP75/APs差为−0.045646/−0.065515。冻结阶段的优势在本次解冻观察中未保留，两组各自绝对AP均提升。完整描述性分析见[22370结果及协议说明](content_joint_tune_results_22370_20261122.md)，机器汇总为`joint_tune_observational_analysis.json`。建议下一步先做现有权重的内容开/关推理诊断及短程AMP定位，不直接扩展训练。本轮未启动新实验、未修改原比较判定或commit。
