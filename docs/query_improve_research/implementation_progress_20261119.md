# C Query 内容优化实施与进度

依据：[已批准的研究方案](g5_c_query_content_and_shared_evidence_plan_20261119.md)。日期：2026-11-19。

## 目标和边界

在当前 `research/g5-c-query-refinement` 分支实施；保留已暂存的方案文档及其他已有文件，不创建新 worktree，不提交 commit。模型从作业 21385 第37轮 C EMA 初始化。只增加内容头，保持筛选、框、G5、criterion 和损失；一次完整边界采样复用留待后续。

执行顺序为局部测试 → GPU 预检 → 冻结 C 的300次有效更新 → 根据完整验证趋势决定是否运行两个4 epoch对照。单节点最多8 GPU，不指定或排除节点。所有新文档保存在本目录，实验源码快照和结果保存在独立 output 子目录。

## 任务与接口

### 1. 内容头（独立模型任务）

- 修改 `src/zoo/dfine/boundary_score.py`，新增 `use_query_content=False` 配置，默认保持原模型行为。
- 新头固定名称 `frontend.content_head`，结构 `LayerNorm(4*normal*evidence_dim) → Linear(...,32) → GELU → Linear(32,hidden_dim)`，末层零初始化。
- 新内容为 `selected_memory.detach() + content_head(selected_structured_evidence.detach().flatten(2))`；保留 `_boundary_evidence` 旧调用接口，新增路径复用同次采样。
- `frontend.content_enabled` 运行时开关默认跟随配置，用于关闭残差复现原C；不影响 state_dict。
- 输出 `pool` 在启用内容头时提供 `content_delta` 和 `selected_evidence`（后者已detach），供局部审计；保留已有字段。
- 在 `tests/test_query_content_model.py` 先验证缺失功能失败，再覆盖非零C评分下的零初始化等价、非零内容不改排序/框、梯度隔离及单次前端采样。

### 2. 训练入口（独立训练任务）

- 新增 `tools/train_query_content.py` 与 `tests/test_query_content_training.py`，复用已有 loss/AMP/EMA 工具，不改旧训练入口。
- 提供 `load_c_checkpoint(model,path)`：完整加载C `ema.module`，仅允许 `frontend.content_head.*` 新增键；控制模型无新增键时严格加载。
- 提供 `freeze_c_model(model)`：仅内容头可训练；`set_training_mode(model,frozen)` 保留训练输出，冻结试验中BN使用eval。
- 提供 `query_optimizer_groups(model)`，旧参数LR完全沿用既有协议，新头明确单独分组1e-3。
- CLI：`--config --checkpoint --output-dir --seed 0 --mode frozen|paired --max-updates 300`；frozen仅新头，paired按配置4 epoch。
- frozen初始/最终完整验证使用普通模型，300次有效更新后停止，检查关闭内容残差的预测恢复；paired使用新EMA，记录每轮指标及同预算更新数。
- 固定训练集6471、验证集548、总batch32、8GPU；初始AP须与C归档数值一致到合理数值精度，否则不训练。
- 必须写 `initial_metrics.json`、`metrics.jsonl`、`status.json`、`provenance.json`、`last.pth`；paired另存按AP最佳的 `best.pth`。

### 3. 集成预检与作业（主任务）

- 新增 `tools/preflight_query_content.py`，用真实batch检查完整C加载、最终预测/选中索引/内容/框初始化一致，分别检查分类/定位/encoder池梯度，以及2–3次优化更新。
- 新增 `tools/prepare_query_content_run.py`、`slurm_files/run_g5_query_content.slurm`，从C冻结source建立实验源码，覆盖必要改动，保存展开配置。
- 一个8GPU作业依次运行预检和冻结短实验；结果达到预设趋势条件才在同分配内继续两个4 epoch对照，未达到则保存原因并结束。
- 趋势条件：相对冻结C，AP不下降且AP75或APs至少一项提高；该条件仅决定是否值得开展短续训，不代表稳定增益。
- 配置只有内容头开关和输出路径不同；两个paired组都重新从C EMA开始，不接着冻结实验训练。

## 最小验证与当前状态

- [x] 模型行为局部测试通过。
- [x] C加载、冻结、参数组局部测试通过。
- [x] 集成代码的单次定向审查及必要修正完成。
- [x] GPU初始化/真实梯度预检通过（修复后作业22293）。
- [x] 冻结短实验完成并记录结论（作业22293，batch16，300次有效更新，0次跳步）。
- [x] 未达到继续条件：AP基本持平、AP75/APs略降，未开展配对4 epoch，原因与指标已记录。

训练与测试结果在下方追加，避免重复已完成工作。

## 实施记录

- 已实现模型内容头、独立训练入口、GPU预检、源码冻结准备及单作业顺序执行脚本。decoder、criterion和G5未修改。
- dfine环境未安装pytest，使用已有unittest运行，未安装新依赖。模型新增9例及原模型/query gate回归合计23例通过；训练helper5例通过；短实验门槛与loss分组3例通过。新增入口Python语法和Slurm脚本语法检查通过。
- 实验目录已准备为 `output/g5_c_query_content_20261119/`；源码基于C归档冻结source，覆盖本轮必要文件，配置仅内容头开关和输出路径不同。
- 定向审查发现paired组可能因AMP跳步而有效更新数不同，已补充两组完成后的预算一致性检查；不等则写不可配对报告并非零退出，不自动补训。新增回归通过，实验门槛/loss分组/预算检查共4例通过。
- 已提交作业 **22268**，申请单节点8GPU、无节点指定或排除。首次查询为PENDING（Priority）。作业先预检、再冻结300有效更新，验证趋势满足条件才继续两个4 epoch对照。提交记录见实验目录 `submission.json`。
- 2026-11-19 16:34 左右查询仍为PENDING；调度器当前预计启动时间为 `2026-11-20T05:29:00`，该估计会随队列变化。无需再次手动提交，现有作业会自动执行上述阶段。
- 作业22268于2026-11-19 21:54启动，24秒后因预检分项梯度检查CUDA OOM失败；初始化输出差异为0，但没有完成参数更新，正式训练未启动。
- 2026-11-20按用户授权修复并降低batch，另建重跑目录，保留22268失败快照。后续状态见[修复与重跑记录](oom_fix_and_rerun_20261120.md)。
