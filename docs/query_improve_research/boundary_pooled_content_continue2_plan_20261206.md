# 选定pooled内容残差的两轮短续训

日期：2026-12-06。用户要求短实验结束后继续分析并优化，短任务持续跟踪。

## 选择依据

23761两轮配对完成：point AP30.569736，pooled AP30.575847，两组相对原30.458009均有约0.11～0.12 AP收益，彼此差异仅0.006111。pooled的AP75为30.747835、APs为21.251750。

23764同权重顺序互换：point权重改pooled，AP+0.001632、AP75−0.049937；pooled权重改point，AP−0.020961、AP75−0.039049。两者对各自计算方式有少量适配，未显示逐点结构的明显优势。因此选择变换次数更少的pooled，保留其自己的权重，不迁移point权重。

## 固定短续训协议

- 基础模型继续使用原AP30.458最佳EMA，冻结全部旧参数和BN。
- 新头来源：`output/g5_boundary_point_content_pair2_20261206/results/pooled/epoch_02.pth`。
- 严格恢复pooled模式、45,312参数新头、AdamW动量/步计数和AMP scaler。来源已完成2轮、808次成功更新、零跳步。
- 学习率保持1e-4，不重建warmup、不新增EMA、不自动回载，不加入新结构或新监督。
- 再训练2轮，每轮404次尝试更新，640弱增强、global batch16；data epoch90、91。
- 新进程的随机数窗口重置seed0；明确区分优化器状态续接与不中断训练的随机轨迹重放。
- 启动时548图的12项指标必须复现来源新头；每轮完整验证并保存小head/optimizer/scaler。结束后核对原模型全部state未变。
- 一个完整8GPU节点，不指定/排除节点；持续跟踪到结果，分析两轮轨迹。

这是选定候选的性能优化。训练4轮的pooled不能与训练2轮的point据此比较结构优劣，也不能把单次小收益宣称为稳定+1 AP。

## 文件

- `tools/continue_boundary_point_content_head.py`。
- `tests/test_continue_boundary_point_content_head.py`：实际AdamW/scaler状态恢复及步数连续，旧参数/BN保持，已通过。
- `slurm_files/continue_boundary_pooled_content_head.slurm`。

不commit，不启动长训练。若收益不再增长，不机械延长轮次；根据结果保留已有较好权重并诊断影响来源。
