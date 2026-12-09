# 小目标 query 邻近实例信息干预计划

## 问题与固定条件

检验：初始对应不完整的小目标 query 是否受邻近实例读取干扰；同等剂量的背景读取衰减作为对照。沿用 AP30.3033556 的 `output/g5_final_sampling_long40_20261128/results/best_raw.pth` 中 `model` 及原冻结源码/config。C、首层采样、六层G5、300 query、DDF关闭均不变；不训练、不commit。

这是使用GT建立区域与query对应的离线干预，不是可部署模型，不得将干预AP作为方法提升。GT不改变C排序、粗框、采样坐标、G5或模型参数。

## 预先固定协议

三臂：baseline原始预测；neighbor衰减其他实例区域贡献；background衰减等量背景贡献。仅第一层cross-attention，三个尺度原有3/6/3点，不新增采样。

每批先运行baseline，并用C粗框与全GT的一次最大总IoU Hungarian匹配固定对应。仅对匹配到原面积<1024且粗框IoU≥0.3的普通query允许干预；其他query直接入口不变。这个GT筛选只用于清楚定义诊断对象，不是推理门控建议。

区域：自身GT框内优先保护；图内其他任意GT框内且自身框外为neighbor；图内所有GT框外为background；图外不动。重叠GT不能导致自身框内被删。

对每query/head/level，令两区域原注意力质量为 Mn/Mb，固定移除质量 `d = 0.5 * min(Mn, Mb)`。neighbor臂在neighbor内部按原权重比例移除d；background臂同理。自身贡献不变，两臂各尺度/各头总衰减相等，不重归一化。任一区域质量为0则该头该尺度不干预。

## 观测与判定

- 首先复现baseline原12项COCO指标；C候选、内容、粗框、原采样位置与权重三臂一致。
- 记录实际干预覆盖率和剂量，区分eligible与实际暴露query。主比较neighbor减background，辅以两者各减baseline。
- 固定对应下比较首层pre-box、首层G5后、最终IoU；pre/final的GT类margin、分数和top1正确率。重点分层：粗框IoU[0.3,0.5)、[0.5,0.75)、≥0.75；另看baseline最终IoU≥0.5且类别正确的query保护。
- 图像为聚类单位，固定seed0 bootstrap给最终IoU配对差的95%区间；改善/恶化率用1e-6阈值。不把query当独立样本计算显著性。
- 原生postprocessor及COCO指标只作为整体副作用诊断，显式标记GT辅助结果。三臂按相同rank首次出现规则移除padding重复图。
- 若neighbor优于等量background且改善困难query而不明显破坏好query，则支持进一步研究选择目标证据；若没有优势或变差，不直接开发邻近抑制模块。

限制：GT矩形是区域代理，不是真实语义掩码；注意力质量配平不等于特征向量能量配平。一次联合干预会通过后续self-attention影响其他query；不证明某种可学习门控可实现相同效果。单一温和剂量的阴性结果不排除所有机制，但不足以支持继续该具体假设。

## 执行

- 新增独立干预函数、运行脚本、局部测试与Slurm脚本；不编辑现有模型。
- 一个完整8GPU节点，不指定或排除节点，548图FP32，仅诊断推理。
- 数据目录 `output/g5_query_neighbor_intervention_20261130/`；结果文档仍在本目录。
