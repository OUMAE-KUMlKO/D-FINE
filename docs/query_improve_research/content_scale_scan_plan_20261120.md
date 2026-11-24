# query内容残差强度扫描与seed1复核

日期：2026-11-20。用户批准按上一轮建议比较残差强度，沿用轻量工作方式。仅推理评估，不新增模型参数、损失或训练，不自动commit。

## 唯一变量

`q_init = detach(q_C) + alpha * delta_q`，比较alpha=0.5、1.0、1.5。alpha=0作为固定GT几何基准及关闭内容头的校验；alpha=1必须复现现有最佳EMA。缩放发生在内容头输出、加入原query之前，避免对已相加内容做减法造成额外数值变化。

两份checkpoint均完整加载`ema.module`：

- seed0：22335的`results/c_frontend_content/best.pth`，第4轮。
- seed1：22354的`results/c_frontend_content/best.pth`，第4轮。

每份权重独立扫描相同预设强度；各seed内部保持C评分、Top300、初始框、G5和全部参数不变。不会根据seed0结果新增扫描点。

## 评估和比较

- 完整548张验证图，8GPU、总batch32、FP32，同一Slurm作业顺序处理两个seed。
- 每个alpha同时获得原COCO AP/AP50/AP75/APs/APm/APl及固定GT几何统计。alpha0只匹配共同初始粗框一次；后续各强度复用同一query/GT索引，GT只参与离线测量。
- 逐批核对候选分数、Top300索引、初始参考框、图像顺序和匹配保持一致；分布式补齐图像去重。
- alpha1全部12指标复现对应checkpoint；seed0 alpha0复现22353关闭头指标。alpha0前向用于缓存几何基准并验证缩放实现，不增加训练预算。
- 主要比较相对alpha1的指标变化，并报告相对alpha0的小目标IoU及误差收益/退化。必要时从逐图固定记录计算相对alpha1的改善比例，不能仅因缩小残差使变化变小就认定更好。
- 优先看整体AP不下降时的AP75/APs增益及两seed方向一致性；报告所有预设点，不只选最优结果。若尺度偏好不同，再评估是否值得加入尺度条件幅度控制。

## 实现与执行

- [x] `tools/evaluate_query_content_scale.py`：临时内容头输出hook，不更改原模型state_dict；沿用原评估和几何函数。
- [x] `tests/test_query_content_scale.py`：验证alpha0/1、缩放位置、真实前端筛选与初始框不变、hook恢复及固定匹配复用。
- [x] `slurm_files/run_g5_content_scale_scan.slurm`：同一作业内顺序处理seed0、seed1，最多8GPU，不指定或排除节点。
- [x] 完成两个seed的扫描与结果分析。

产物目录：`output/g5_content_scale_scan_20261120/`；两组报告分别为`seed0.json`、`seed1.json`，实际源码/配置与来源记录冻结在`source/`和`manifest.json`。全部研究文档保存在当前目录。

## 执行记录

新增4项强度测试与既有6项几何测试共10项通过；CLI加载和Slurm语法检查通过。源码、两份配置和权重来源已冻结。作业 **22364** 已提交，两组在同一节点顺序执行；报告将记录每个alpha的指标、相对alpha0几何、相对alpha1的AP差值，以及逐图固定匹配数据。未自动commit。

22364中seed0的四组全部完成，基准指标复现和固定对应检查通过；seed1启动前，旧Bash在`set -u`下展开空可选参数数组报错，作业退出1。已用最小shell命令复现，改为始终非空的完整参数数组，验证两种seed参数展开均通过。仅补跑seed1，保留22364冻结源码和seed0结果。

补跑作业 **22365**，目录`output/g5_content_scale_scan_20261120_seed1/`，通过`RUN_SEEDS=1`只执行seed1。两份结果分别位于原目录`seed0.json`和补跑目录`seed1.json`；模型代码、评估流程和预设alpha均未改变。

22365正常完成，用时1分26秒。两个seed全部预设强度的指标和固定GT检查通过；alpha1精确复现原成绩，seed0 alpha0也精确复现关闭头成绩。alpha0.5的AP/AP75/APs均下降；alpha1.5的APs均升，但整体AP在seed0下降0.0290、seed1提高0.0202，APm均降。目前保留默认alpha1。完整分析见[强度扫描结果](content_scale_scan_results_22364_22365_20261120.md)。
