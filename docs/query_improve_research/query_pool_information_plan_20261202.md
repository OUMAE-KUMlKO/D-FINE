# 未入选C候选的信息诊断

日期：2026-12-02。用户仅授权短信息诊断和验证，不认可长实验；本轮不实现query重构模块、不训练、不提交commit。

## 问题与固定条件

检验未入选候选是否主要为低质量或重复信息，以及是否存在能补充较弱query的可用信息。候选分数低不自动等于所有内容无用，但本轮不预设存在可利用的补充。

只使用 `output/g5_final_sampling_long40_20261128/results/best_raw.pth` 的 `model`，全部1272张量严格加载，模型定义与配置来自其原 `source/`。C、300 query、首层采样、六层G5、DDF关闭保持原状。单次完整548图FP32前向，原12项指标须复现。无额外图像采样、无预测干预；整个过程最多一个exclusive 8GPU节点，不指定或排除节点。Slurm 20分钟为安全时限，不是训练预算。

## 预设分析

1. 对比选中300与其余最多900候选的C分数、最大GT IoU、IoU≥0.5且top1类别正确的比例。
2. 全GT单独统计selected/unselected/final的最大IoU和可靠候选数，包括无固定query对应的GT。这是候选可用性，不等于一对一覆盖或AP。
3. 用选中C粗框与GT做最大总IoU Hungarian固定对应，报告全部、小目标及粗框IoU四档（<0.3、0.3–0.5、0.5–0.75、≥0.75）。每个候选只归属其最大IoU的GT；可靠支持另要求IoU≥0.5且top1类别正确。
4. 不读取GT的支持规则：排除全部入选候选；候选粗框中心满足 `abs(dx) <= max(query_w,8/input_w)`、`abs(dy) <= max(query_h,8/input_h)`，按该尺度归一化中心距离平方稳定排序，取最多8个。对比全部未选、局部全部和实际top8三个层次。记录正确支持、其他实例混入、相对原粗框IoU至少改善0.05的可靠支持，以及同GT/其他GT支持与query的特征余弦。特征不同不等于信息互补。
5. 零训练可读性探针：固定alpha=0.25，将query与top8特征均值混合；原encoder分类头为线性，因此直接混合对应base_logits即可精确计算分类结果。统计GT类别间隔与top1变化，空支持保持原值。另计算仅混合同GT可靠支持的GT-oracle诊断，明确分母与不可部署属性。混合特征不送入实际decoder，不能把这些统计称为AP变化或内容重构效果。

保留原encoder内容/参考框detach接口。所有GT仅用于离线分组、诊断和明确标识的oracle，不影响实际前向或实际top8选择。首选只看信息是否存在、是否可获取以及是否主要伤害好query，不依据少量好例子启动长训练。

## 实现与验证范围

- `tools/query_pool_information.py`：纯CPU统计及汇总；测试边界、支持排除、GT归属/分母和线性探针。
- `tools/diagnose_query_pool_information.py`：只读hook捕获原候选池、原生评估、逐rank紧凑统计缓存及首次出现图像去重。
- `slurm_files/run_query_pool_information.slurm`：一次8GPU验证前向。
- 输出根目录 `output/g5_query_pool_information_20261202/`；保留冻结诊断脚本、manifest、capture_report、summary及逐图统计，不保存模型权重或冗余全量特征。

实施步骤：局部统计测试 → 冻结诊断脚本 → 提交单次前向 → 检查原12指标、548独立图与38759 GT → 汇报结果及局限。本轮在短诊断结果后停止，不自动追加训练或结构实现。

执行记录：8项局部统计测试通过，Slurm及脚本语法通过；作业23630已提交，仅一次冻结验证前向。

作业23630已完成：548图、38759GT，原12项指标精确复现，最大偏差0。结果见 query_pool_information_results_23630_20261202.md。本轮止于信息诊断，不推进重构模块或训练。
