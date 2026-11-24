# 三seed、各追加三轮的C/B同预算对照

方案建立：2026-11-22；准备与提交跨至2026-11-23。用户批准补齐对照，并允许2—3轮。本轮预先固定为3轮，同时报告第1、2、3轮，第三轮为主终点；不根据结果选择最佳轮次。

## 范围和初值

C为边界评分模型，B为C加query内容头。seed0/1尚缺当前协议的续训对照，seed2已有1轮结果。为统一三seed预算，本次运行seed0/1/2各自C/B共6组，每组从冻结G5阶段第5轮完整`ema.module`重新开始，追加3轮。每组重新建立optimizer/scaler/EMA，不在旧一轮末尾EMA上另开一次优化过程。旧seed2一轮结果保留为先导实验，不混入本次三轮平均。

初值目录分别为：

- seed0：`output/g5_frozen_frontend_joint_20261120/results/`。
- seed1：`output/g5_frozen_frontend_joint_seed1_20261120/results/`。
- seed2：`output/g5_frozen_frontend_joint_seed2_20261120/results/`。

每个目录的C使用`c_frontend/last.pth`，B使用`c_frontend_content/last.pth`；均要求epoch=4、冻结G5检查通过，核对每对G5初始state逐位一致。评分前端分别已训，因此两组初始AP允许不同。

## 固定协议

延用22420/22424：G5更新，原生requires_grad；BN eval、训练输出和去噪路径保持，native参数全局clip=.1。batch16，8GPU，原多尺度和增强；每组model-init/data seed与其训练seed一致。backbone lr=1e-5，其余G5 lr=2.5e-5，C评分前端及B内容头lr=1e-3，AdamW及权重衰减不变。初始scale512，全模型EMA=.999、warmups=0，固定状态精确保留。

每轮404次尝试及有效更新、0跳步，每组3轮累计1212次有效更新。每轮验证保存12项COCO指标，保留既有last/best保存行为，但分析只使用预先固定的同轮指标，主终点为第3轮。内容alpha=1，不加尺度门控；1200候选、300 decoder query、六层G5及DDF=0保持。

C明确同时关闭`use_query_content`与`content_query_conditioned`，严格加载无内容头的完整C权重；B保留条件内容头。此次不重做内容开关或固定GT几何评估。

## 最小实施和验证

- [x] 在现有pair入口增加显式`--multi-seed-repeat`，仅用于trainable的pair/capacity，允许seed0/1/2并要求3轮。默认入口保持此前seed2一轮的限制；旧实验模式不变。
- [x] 修正pair跨轮累计预算核验为404×已完成轮数，保留每轮404及EMA实际更新检查，逐rank记录epoch/step/全局attempt。结果记录训练seed和预设轮数。
- [x] 局部测试覆盖seed/轮数边界、1212次尝试的整轮流程及旧入口回归；准备器测试覆盖无头真实模型构建、逐轮配对差和三seed汇总、跳步/不等预算/输入不一致拒绝。
- [x] 冻结6组实际源码、配置和manifest，核对初始G5状态；提交前用生成的C/B配置实际构建模型并严格加载来源EMA。
- [x] 每个seed先顺序做C/B最大800尺度两步GPU预检，均通过后再从原始EMA分别重新训练3轮；预检权重丢弃。所有seed、模型、阶段串行，最多单节点8GPU，不指定或排除节点。
- [x] 自动核对每组初始12指标、每轮/累计有效更新与EMA、固定状态及每对8 rank全部epoch的输入顺序/尺寸；逐轮报告B−C、各自增量和相对初始优势变化。
- [x] 最终汇总三seed逐轮B−C均值、样本标准差、每seed数值及正收益数量，重点AP/AP50/AP75/APs，同时保留APm/APl和全部12指标。不得用单seed最佳值或不同epoch混合平均。协议失败不补额外批次、不自动换设置重训，不把缺失seed当作有效三seed结果。

新增准备/比较入口为`tools/prepare_g5_multiseed.py`，调度脚本为`slurm_files/run_g5_multiseed.slurm`。当前实际产物目录：`output/g5_content_joint_three_seed_3ep_20261123_r1/`，每seed分别保存`capacity/seedN/<C|B>/`、`results/seedN/<C|B>/`及独立比较报告，最后生成总汇总。

单个Slurm作业顺序执行全部阶段。保留工作区既有修改，不重构，不自动commit。本轮目的是确认已有方法收益能否跨seed、跨短程轮次保留，不扩展新模型或损失。

## 实施记录

下列提交和启动状态为当时记录，最终完成状态见末尾。

新增训练入口6项局部测试先红后绿，覆盖C/B各3轮1212次真实CPU优化、初始及每轮评估、跨轮trace、跳步不补偿及capacity；受影响旧测试35项通过。逐轮/三seed比较器4项测试通过，累计45项测试；Slurm语法检查通过。仍需真实GPU预检与训练，已提交作业22429。

作业 **22429**（2026-11-23提交）：seed0→seed1→seed2，各seed先C/B两步预检，再C/B各3轮训练和配对比较，最后三seed汇总。六组实际生成配置已逐一CPU完整构建并严格加载自身EMA，内容头存在性与预设指标匹配；三对G5初始state逐位一致。源配置和代码冻结在`output/g5_content_joint_three_seed_3ep_20261123/source/`，尚待GPU运行结果。

22429在seed0 C两步预检通过后退出（1:0，用时41秒），尚未启动正式训练：B组无额外内容参数，空`EXTRA_ARGS`数组展开触发`set -u`。已把共同的`--content-supervision all`纳入数组，保证C/B数组始终非空，实际参数语义不变；两分支参数组装检查及`bash -n`通过。旧源码/日志保留，新实际运行目录为`output/g5_content_joint_three_seed_3ep_20261123_r1/`；仅修正Slurm脚本，不改模型、数据或训练协议。

修复后作业 **22430** 已提交（2026-11-23），使用`_r1`目录。核对确认训练入口与此前CPU验证的六组模型/训练配置完全相同，仅输出目录更新；保留原3轮、1212步预算及全部比较设置。

22430启动核验：seed0 C/B两组GPU预检均通过，各2次有效更新、0跳步，真实梯度/参数/EMA和固定状态检查正常。正式seed0 C初始12指标精确复现（AP29.156684），核验时已完成19次有效更新、0次跳步，scale512。后续seed及轮次由同一作业顺序执行，最终结果尚待生成。

## 完成与结果（2026-11-23）

作业22430已COMPLETED，退出码0:0，用时03:34:38。六组各完成3轮、1212次有效更新、0跳步；初始12指标精确复现、固定状态和每对8 rank三轮输入顺序/尺寸检查通过，三份单seed报告及总汇总均为`comparable=true`。

预设第三轮平均B−C：AP +0.047151、AP50 +0.084723、AP75 +0.081469、APs +0.010001。AP为3/3 seed正差，AP75和APs为2/3；总AP优势较冻结阶段显著收窄，小目标优势接近零。两组绝对AP均改善，当前不足以支持稳定小目标提升的结论。

完整指标、重复差异及后续建议见[结果分析](content_joint_three_seed_3ep_results_22430_20261123.md)。本次仅记录分析，未启动新实验或commit。
