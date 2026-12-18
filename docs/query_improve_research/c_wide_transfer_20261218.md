# 无 GT 分层 C 在独立宽带权重上的迁移

目标为单模型普通 FP32 入口完整验证 AP 约 30.6。E86 仍是新方法开发的统一起点，原始 AP 30.35453，使用已提交策略 30.47821。本次单列迁移测试，检验相同的 C 改造能否在已有更强的模型上产生真实增量。使用 `output/g5_wide_band_pair2_calibrated_20261209/results/wide/` 的 epoch_01 和 epoch_02 的 model，记为 W1 和 W2。W1 是归档权重的原始来源，W2 是同一训练下一轮，二者都与 E86、25077 的 L85 不同。只读历史输出，不改变归档模型或终极消融。权重对应的部署融合 AP 和本次普通入口单独记录。

- 主比较为同一权重、同一代码中的 original 与 fixed。original 走原 C，level 仅用分层选择，prior 仅用六项排序，fixed 使用提交 15aa772 的两者组合。补充用 25103 在入选前后均读取可靠性，及 25114 的网格校正判断竞争，检验能否在新起点提供额外增益。若主方案达标且小目标、精确定位未受损，优先使用已有实现。
- 所有系数在先前 E86 的训练图上确定，迁移时不拟合，不读取验证真值进行选择、打分或坐标修正。每组完整 548 图、640×640、单次前向，保持原候选池、300 个 query、完整 Q、六层共享宽带 G5 和关闭 DDF。AP 增量仅用同权重 ordinary 对照计算。另验证模型冻结和复现性。

## 25121 实际迁移

冻结目录 `/cluster/home/zzy/D-FINE/output/c_wide_transfer_20261218/`。两项权重选择测试通过，原参数与 BN 不变。所有组都完整评估 548 张图。同批首批检查中，prior 与 original 的框完全一致，fixed 与 level 的框也完全一致。

| 权重与 C 方案 | AP | AP50 | AP75 | APs | 相对同权原模型 ΔAP |
|---|---:|---:|---:|---:|---:|
| W1 original |30.53223|51.05609|30.54712|21.13398|+0.00000|
| W1 prior |30.54995|51.03233|30.61925|21.19354|+0.01773|
| W1 level |30.51401|51.26417|30.44680|21.20494|-0.01822|
| W1 fixed |30.55560|51.21108|30.56195|21.24455|+0.02338|
| W1 admission |30.59643|51.30085|30.64550|21.24550|+0.06420|
| W1 phase |30.55146|51.19676|30.56165|21.24437|+0.01924|
| W2 original |30.41011|50.98728|30.37878|20.98693|+0.00000|
| W2 prior |30.48473|51.03413|30.54121|21.02760|+0.07462|
| W2 level |30.43882|51.21508|30.33608|21.05055|+0.02872|
| W2 fixed |30.51193|51.17852|30.49990|21.09371|+0.10182|
| W2 admission |30.54174|51.25607|30.56537|21.10327|+0.13163|
| W2 phase |30.50488|51.18202|30.48037|21.09417|+0.09477|

W1 的 admission 相对同一权重的 original 分别 +0.06420 AP、+0.24476 AP50、+0.09838 AP75、+0.11152 APs。与 fixed 相比，加入入选前的六项校正后，再提高约 0.04082 AP、0.08355 AP75 和 0.00095 APs。小目标 AP 收益主要在原有分层加排序阶段获得。W2 的 admission 相对同权 original 分别 +0.13163 AP、+0.26879 AP50、+0.18659 AP75、+0.11634 APs。两个权重来自同一轮次序列，共用验证集，不是独立随机种子。

W1 admission 的 30.59643 按两位小数为 30.60，原始数值低于 30.60000。不要将其减去 E86 原始 30.35453 当成 C 的因果增量。作为参照，E86 上同一个策略在 [25103](c_prior_admission_20261218.md) 得到 30.49053 AP。普通 FP32 入口尚未复测延迟，历史约 39 ms 仅适用于原部署配置。

## 独立入口及系数迁移检查

把 admission 封装为可撤销的 `level_c_with_admission(model)`，去掉研究时并行计算的旧选集，并在计算第 300 名分值时只取 topk。按调整后的实际 FP32 分数做稳定排序，分层后从原池取回内容、参考框及 Q 证据。原 `level_c_with_prior` 行为不变。用 25121 的 W1、W2 输出作独立复核，要求两个原入口与两个 admission 入口各复现 12 项，同时检查推理只接收图像、每图入选的 300 个全局 ID 互异。

额外检查系数是否需要与新权重配套。25075 的六项读出是原 E86 的训练图拟合。本次只在 W1 上按相同规则、相同训练图和相同分层选集流程重估一次，W2 拟合不参与。按 2×2 比较 C 竞争和最终排序两处都用 E86 系数、仅前者改用 W1、仅后者改用 W1、两处都用 W1。所有验证在开始评估前固定系数。推理框架和冻结检测器保持不变。

## 25122 两阶段读出系数对照

冻结目录 `/cluster/home/zzy/D-FINE/output/c_wide_check_20261218/`。W1 上复用 25075 的训练划分，2,048 张训练图共 614,400 个成员拟合，512 张训练图共 153,600 个成员留出。E86 与 W1 是系数的拟合来源，下表首列才是实际使用的检测器权重。原模型和 E86 双阶段组合在两个权重上分别精确复现 25121 的 12 项指标。每图 300 个身份互异，实际模型 forward 的唯一参数为输入图像。未改动模型状态。

| 权重 | 入选读出 | 末端读出 | AP | AP50 | AP75 | APs | 相对原模型 ΔAP |
|---|---|---|---:|---:|---:|---:|---:|
|W1|原 C|无|30.532226|51.056091|30.547118|21.133981|+0.000000|
|W1|E86|E86|30.596426|51.300855|30.645495|21.245498|+0.064200|
|W1|W1|E86|30.607854|51.310153|30.625558|21.239321|+0.075628|
|W1|E86|W1|30.590844|51.211970|30.689467|21.246698|+0.058618|
|W1|W1|W1|30.604580|51.235281|30.652367|21.248043|+0.072354|
|W2|原 C|无|30.410107|50.987280|30.378778|20.986934|+0.000000|
|W2|E86|E86|30.541740|51.256073|30.565372|21.103274|+0.131633|
|W2|W1|E86|30.542053|51.251803|30.536427|21.086252|+0.131946|
|W2|E86|W1|30.538110|51.210325|30.617480|21.110765|+0.128003|
|W2|W1|W1|30.536477|51.183230|30.594396|21.088355|+0.126370|

W1 单次前向最高 AP 30.607854，使用 W1 入选、E86 末端排序。相比同权原 C，AP +0.075628、AP50 +0.254062、AP75 +0.078440、APs +0.105340。W2 上同一组系数提高 0.131946 AP，但绝对值 30.542053，未达 30.6。

论文主候选建议使用同一套 W1 系数，W1 为 30.604580 AP、30.652367 AP75、21.248043 APs。它与最高 AP 方案只差 0.003274 AP，两个时点的 AP75 和 APs 都较高，且只需一套系数。W1 上原始 26,575 个小目标的粗框几何覆盖在 IoU 0.3、0.5 下分别为 23,575、19,119，使用 W1 入选后为 24,039、19,239。相对只分层加末端排序的 24,031、19,274，后者的 0.5 覆盖略高。几何覆盖不计分类也不做一对一匹配。两组 W1 入选的末端排序差异不会改变框坐标，因此二者间 AP75 的差异不能作为预测框定位精度提升的依据。

## 复现入口

原始权重使用 `/cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth` 中的 `model`。无需重新训练，权重本身不包含选集与排序开关。仓库中的[入选与排序](../../tools/c_level_query_prior.py)依赖[分层选择](../../tools/c_level_selection.py)、[静态风险系数](../../configs/query_research/c_level_static_risk_25047.json)、[W1 六项系数](../../configs/query_research/c_query_prior_25122.json)和可选的 [E86 六项系数](../../configs/query_research/c_query_prior_25075.json)。在普通 FP32 入口中，输入 images 为按原验证配置预处理的 CUDA 640×640 图像批次。

```python
import torch
from src.core import YAMLConfig
from tools.c_level_query_prior import level_c_with_admission
from tools.query_boundary_content_live import install_boundary_content
from tools.train_g5_wide_evidence_full120 import wide_training_context

cfg = YAMLConfig('configs/query_research/g5_c_wide_evidence_full120.yml')
cfg.yaml_cfg['HGNetv2']['pretrained'] = False
model = cfg.model
install_boundary_content(model)
path = '/cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth'
state = torch.load(path, map_location='cpu', weights_only=False)['model']
model.load_state_dict(state, strict=True)
model.float().cuda().eval().requires_grad_(False)
model.checkpoint_strips = False

# 30.604580 AP. For 30.607854 AP set ranking_prior='E86'.
with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False), level_c_with_admission(
    model, admission_prior='W1', ranking_prior='W1'
):
    outputs = model(images)
```

原有 `level_c_with_prior(model)` 和不安装辅助入口的默认模型都不受影响。未测本次改造的推理延迟。

## 25123 不拟合的独立复核

冻结目录 `/cluster/home/zzy/D-FINE/output/c_wide_replay_20261218/`，入口 `source/tools/evaluate_c_wide_replay.py`，结果 `results/report.json`。只读取两份原始 model 和已保存的系数，不运行训练集。W1、W2 的 original、local_pre 和 local_both 共六个端点，各 548 张图，12 项均逐项精确复现 25122。模型只接收图像，权重与 BN 不变，每图 300 个全局 ID 互异。两种 W1 入选方案的成员及顺序逐图完全相同。

W1 对比原模型，548 张图的选集发生变化，共换入 20,706 个成员。

W2 对比原模型，548 张图的选集发生变化，共换入 20,706 个成员。
