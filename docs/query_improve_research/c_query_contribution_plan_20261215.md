# C选入与挤出候选的最终检测贡献诊断

继续24653之后已提出的候选贡献诊断；原分数锚定和候选条件门控未获得净收益，本轮不延长或重新扫描它们。

## 固定条件

使用23934第86轮最佳EMA（AP30.354534），与24636/24641/24653保持研究口径；不替换30.5270保留raw，不改已发布final分支。保留完整Q、六层共享宽带G5、300 query、DDF关闭。只在单个完整8GPU节点补ON/OFF两次548图FP32前向，无训练、无参数更新、不指定或排除节点。现有24636未保存最终逐query预测，不能直接离线完成本项。

## 要回答的问题

1. C新选入候选带来的同类、一对一GT检出，与挤出的原候选失去的检出各有多少？分别看IoU0.5/0.75和小目标。
2. 新选入候选是否主要增加与已匹配同类GT重叠的重复FP？不能将粗框多次覆盖当作重复检测。
3. 共同保留候选的最终框、分类分数和匹配是否因query集合变化而改变？

候选按绝对encoder ID分为R=ON∩OFF、A=ON−OFF、D=OFF−ON。frontend的selected_local把最终query映射回池候选，后处理flatten(query,class) top300通过整除类别数映射回query，不能按输出行号推断。

## 实施与最小验证

- 新增tools/c_query_contribution_stats.py及定向小COCO测试：标准COCO一对一匹配，原maxDets口径，重复/分类/定位FP以及独立GT增减；同一次最终输出删除A或D后重新匹配，明确这仅是输出层边际贡献，不是删query后的因果前向。
- 新增tools/diagnose_c_query_contribution.py和对应slurm脚本：复用既有构模/权重/宽带上下文，保存逐query记录以便后续离线分析；只跑alpha1/0，不重跑0.5。
- 首批核对观察hook与原预测逐项一致；逐图确认ON/OFF池ID和粗框相同、每组300 query；按image_id去除DDP补齐，保留548张唯一图。
- ON/OFF完整12指标分别核对24636原结果。小目标按原标注面积<1024，GT匹配沿用类别及ignore规则；所有“收益”统计限定到本权重、该集合及阈值，不冒充独立全训练对照。
- 冻结24636实际源码，只加入本次新增诊断文件；实验目录output/c_query_contribution_diagnostic_20261215/。完成短任务后解释结果，再判断是否值得改筛选目标/竞争方式；不据此自动启动长训练，不commit。

## 执行记录

6项定向测试在冻结源码中通过（含原生postprocessor多类别query映射、COCO贡献匹配和float32坐标转换顺序）。已提交短诊断24669，实验根为`/cluster/home/zzy/D-FINE/output/c_query_contribution_diagnostic_20261215/`；仅评估，无训练。
