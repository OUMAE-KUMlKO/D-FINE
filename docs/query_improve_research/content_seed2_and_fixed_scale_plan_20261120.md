# 第三个训练seed与固定尺度规则验证

日期：2026-11-20。用户批准继续进行独立seed的同预算对照。

## 本轮问题

此前两个seed中，内容模型相对同预算评分前端对照有收益；固定32输入像素规则在两个seed的第4轮best和第5轮last上均小幅提高AP/AP75/APs。本轮固定第三个训练seed=2，检查这两部分收益能否在新的初始化和数据随机序列下重现。

seed2是新的训练重复；验证集仍沿用同一份VisDrone验证集，不能称为独立数据验证。本轮不再选择阈值或依据结果选择额外epoch。

## 训练协议

完整沿用22335/22354协议，只将随机seed改为2：

- G5初值为用户指定的`/cluster/home/zzy/D-FINE/desired_results/desired_results_12floor/visdrone_g5_no_distill_6gpu_20261019_232603/results/best_stg2.pth`，使用`ema.module`。评分前端和内容头重新初始化，不从seed0/1的训练权重续训。
- 冻结backbone、encoder、decoder及G5边界refiner，保持训练模型和EMA中的G5权重逐位不变；只训练frontend。
- A组`c_frontend`：只训练C边界评分前端。
- B组`c_frontend_content`：评分前端与query条件内容头联合训练，内容损失梯度可进入共用边界证据投影。
- 每组5轮，训练总batch16，frontend AdamW学习率1e-3，原有权重衰减、梯度裁剪及frontend EMA设置不变；重新建立optimizer/scaler/EMA。两组共用seed2和相同训练预算。
- C的1200候选池到Top300筛选规则、原query/参考框detach、DDF关闭、6层G5保持不变；C评分和内容头复用一次前端采样，后续G5采样仍按原实现。
- 先完成既有GPU预检：初始化一致、真实梯度路径、冻结权重、AMP更新及恢复等检查。两组初始12项指标须一致，不能直接套用历史C指标。
- 同一训练作业内顺序执行A/B两组，最多单节点8GPU，不指定或排除节点。

## 预先固定的评价

主要结果以最后第5轮EMA为准，训练记录的best仅作补充，不用于重新挑选门控或轮次：

1. **主收益**：B组原α=1相对A组的AP/AP50/AP75/APs/APm/APl。同预算比较必须通过两组均完成5轮、有效optimizer更新次数一致、无跳步、初始指标一致及G5权重不变检查。
2. **尺度规则附加收益**：在B组`last.pth`上，仅比较原α=1与固定`s<32输入像素时α=1.5，否则α=1`。以共同C粗框建立一次Hungarian对应，比较固定GT最终IoU、四边误差、改善/退化比例及增强query尺度构成。
3. 原α=1全部12项COCO指标必须复现B组last checkpoint记录；两次推理的C分数、Top300和初始参考框须一致。原评估使用548张图、总batch32、FP32。
4. 汇总seed0/1/2各自最后轮的主收益和附加收益；不把同一seed的不同epoch当作独立训练重复，不以第三个seed单次结果替换完整三seed结论。

若seed2不复现某项收益，如实记录该项不稳定，不追加阈值搜索、重选seed或延长训练补救。

## 执行安排与产物

训练产物：`output/g5_frozen_frontend_joint_seed2_20261120/`。其中`source/`冻结实际训练源码和配置，`manifest.json`记录seed及初值，`preflight.json`为GPU预检，`frontend_comparison.json`为同预算对照结果。

尺度复核产物：训练目录下的`scale_evaluation/`，独立冻结评估源码和配置，报告`seed2.json`及逐图固定匹配记录。推理作业依赖训练作业成功结束，因此不会与训练同时占用GPU。

- [x] 冻结seed2训练/推理源码与配置，核对同预算协议。
- [x] 完成必要验证，提交顺序训练和依赖推理作业。
- [x] 确认GPU预检通过并开始有效训练。
- [x] 训练及推理完成后分析三seed结果。

研究文档继续保存在`docs/query_improve_research/`，不自动commit。

## 执行记录

`boundary_score.py`、训练入口及GPU预检入口与seed1冻结源码逐字节一致。两组配置与seed1相比仅输出路径不同；实际模型初始化和数据seed由manifest及CLI统一指定为2。配置比对记录保存在`protocol_config_check.json`，两个Slurm脚本语法检查通过。没有修改模型代码或训练协议。

训练作业 **22368**，推理作业 **22369**。22369设置`afterok:22368`依赖，只评估seed2的第5轮`last.pth`及固定32像素规则，训练失败时不会继续推理。两作业分别单节点8GPU，时间上顺序运行。

GPU预检`passed=true`：两组初始化pred_boxes/pred_logits与原G5最大误差均为0，分类/定位损失能传到内容头和共用证据投影，encoder损失能传到评分前端；三次AMP更新正常，G5及EMA冻结检查通过。评分前端对照测得初始AP29.182908。启动阶段已确认epoch0、step50累计51次有效optimizer更新，AMP scale=1024。

2026-11-21核对：22368和22369均COMPLETED、退出码0，分别用时49分59秒及56秒。两组均5轮、2020次有效更新、0跳步，G5冻结检查通过，初始12指标一致。seed2主收益为ΔAP+0.184353、ΔAP75+0.205740、ΔAPs+0.111790；固定尺度规则额外为+0.022063/+0.064303/+0.018085。推理基线12项指标精确复现，固定筛选与匹配检查全部通过。

三seed统一末轮汇总已保存为产物目录下的`three_seed_summary.json`，完整分析见[22368/22369结果](content_seed2_results_22368_22369_20261121.md)。三个seed的主收益及尺度附加AP/AP75/APs增量方向一致，但尺度增强仍有中/大目标代价。本轮已完成，未追加训练或自动commit。
