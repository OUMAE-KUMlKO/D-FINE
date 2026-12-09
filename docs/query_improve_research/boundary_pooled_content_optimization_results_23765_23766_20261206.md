# pooled内容残差：短续训及新增边界条件诊断

日期：2026-12-06。接续23761/23764的两轮配对和顺序互换结果。23765完成，12分37秒；23766完成，1分16秒；退出码均0，作业顺序执行。

## 当前保留结果

| pooled新头训练轮数 | AP | AP75 | APs |
|---|---:|---:|---:|
| 0，原模型 | 30.458009 | 30.560939 | 21.184711 |
| 1 | 30.570554 | 30.731916 | 21.226343 |
| 2，保留 | **30.575847** | **30.747835** | **21.251750** |
| 3 | 30.538126 | 30.673998 | 21.220626 |
| 4 | 30.511549 | 30.625475 | 21.196656 |

新增头共45,312参数，原已训练内容头保留；两轮最优相对原模型为+0.117839 AP、+0.186896 AP75、+0.067039 APs。没有获得+1 AP，也没有独立训练重复来证明稳定收益。

23765恢复第二轮新头及AdamW/scaler，从808次更新继续至1616次，新增808次成功更新、零跳步。学习率维持1e-4、只训练新头；原模型全部参数和BN状态精确未变。来源12项指标复现偏差0。因而这次后续回落不能归因于旧模型参数或BN漂移；但单次轨迹仍不足以确定回落的唯一原因。

训练期新增残差相对q的平均幅度从第二轮约0.093继续增至第三/四轮0.128/0.150，而验证AP没有随之增长。不同数据epoch的训练均值不能直接作为幅度过大的因果证明。本轮没有继续延长。

## 23766：只改变新增头收到的E

固定保留的pooled第二轮权重，只置换新增头第四个实参E。真实共享证据缓存未改；旧内容头、C和首层采样始终使用原E。三臂各548图FP32，correct精确复现保留权重全部12项指标。

| 新增头的E | AP | AP75 | APs |
|---|---:|---:|---:|
| 正确E | 30.575847 | 30.747835 | 21.251750 |
| 同图/同类/近尺度和置信度置换0 | 30.575433 | 30.746894 | 21.253503 |
| 同图/同类/近尺度和置信度置换1 | 30.575146 | 30.746406 | 21.253494 |

正确E仅领先0.000414/0.000701 AP；APs反而略低约0.00175。这不足以支持新增残差的收益来自实例边界对应。

- 覆盖138,948/164,400个query，即84.518%；这些E均实际改变，平均相对L2变化约74.17%。供体粗框与自身平均IoU约0.059，约6%重叠IoU>=0.5。
- 首batch32图中的8182个置换query，新delta平均变化约为自身的2.20%，相对完整更新后query约0.20%；delta余弦约0.99968。
- 首batch旧内容头输出、新头的q/points/a逐项一致，确认只干预新增条件输入。
- 固定匹配中弱/较好粗框小目标的最终IoU变化均仅约百万分之几。

结论限于这种匹配干预：当前新头对实例特定E的依赖很弱，不能据此断言E的一切作用为零，也不能将correct−permuted换算成新增约0.118 AP收益的组成比例。

## 新增残差实际影响了哪些query

复用23757原模型correct与23766新模型correct记录，548图的C匹配query/GT索引、类别、面积和粗框IoU逐项相同，无额外GPU评估。下表是“新模型−原模型”，GT类排序数值越低越好。

| 固定对应分组 | 对数 | 最终平均IoU变化 | GT类分数变化 | GT类排序变化 |
|---|---:|---:|---:|---:|
| 全部小目标 | 26,541 | −0.0000422 | +0.002100 | +0.196677 |
| 小目标，粗框IoU<0.5 | 7,267 | +0.002115 | +0.002105 | −0.130866 |
| 小目标，粗框IoU>=0.5 | 19,274 | −0.000855 | +0.002098 | +0.320172 |

这些固定对应不是独立目标覆盖率，也不等同于AP的实际匹配。新增内容对部分较差粗框有帮助，但较好粗框组的平均定位和排序有损失；整体分数上升不能代表表征更具区分性。

进一步按C置信度分析，较好粗框小目标在0.1～0.5区间的平均IoU变化多为负；在0.6/0.7/0.8三个箱中分别为+0.000368/+0.001306/+0.002937。这排除了直接假定“高置信query最该压低新增残差”的理由。C置信度不是粗框IoU的替代真值，不能据分组相关性直接宣称门控有效。

基于这一结果，另做两次纯推理对照：delta乘C置信度，与每图统一缩放且匹配总残差能量。计划见`new_content_confidence_gate_plan_20261206.md`；其结果独立记录，不混入上面的训练成绩。

后续23767已完成：置信度缩放AP30.532000，同能量统一缩放AP30.528891，均低于未缩放模型，因此不保留。完整结果及本轮结论见`new_content_confidence_gate_results_23767_20261206.md`。

## 完整推理权重

已导出：`output/g5_boundary_point_content_pair2_20261206/results/pooled_content_ap305758_model.pth`。

- 使用其中的`model`，共1292项状态；没有新增头EMA。
- 原1284项来自30.458基础EMA，新增8项来自pooled第二轮头；该组合在23766再次精确复现12项指标。
- 导出文件全部张量回读逐项一致，128 MB左右；这是推理权重，不包含完整检测器续训所需的优化器状态。
- `aggregation_order='pooled'`、`residual_gate='none'`保存在元数据，模式不是state_dict张量，恢复时必须设置。

在该实验冻结source内构建模型时：

```python
from src.core import YAMLConfig
from tools.query_boundary_point_content import install_boundary_point_content
import torch

cfg = YAMLConfig('configs/query_research/g5_c_single_content_ap3046.yml')
cfg.yaml_cfg['HGNetv2']['pretrained'] = False
model = cfg.model
install_boundary_point_content(model)
checkpoint = torch.load(
    '/cluster/home/zzy/D-FINE/output/g5_boundary_point_content_pair2_20261206/'
    'results/pooled_content_ap305758_model.pth', map_location='cpu')
model.boundary_content.point_head.aggregation_order = checkpoint['aggregation_order']
model.load_state_dict(checkpoint['model'], strict=True)
model.eval()
```

## 关键文件及验证

- 短续训：`tools/continue_boundary_point_content_head.py`和对应测试，实际AdamW/scaler状态恢复测试通过。
- 新增头E隔离诊断：`tools/diagnose_new_content_evidence.py`和对应测试，新增实参改变而旧E/storage/旧头不变的测试通过。
- 输出：`output/g5_boundary_pooled_content_continue2_20261206/results/`、`output/g5_new_content_evidence_diagnostic_20261206/results/`。
- 全部短任务已跟踪到结果；原工作区其他修改保留，没有commit，没有启动长训练。
