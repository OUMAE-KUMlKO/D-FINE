# 训练期实例投影头：三轮配对验证

日期：2026-12-02。本文件记录已批准的实现方案及实验；作业23629已提交，不提交 commit，不延长训练。

## 目标与固定条件

比较直接在原256维query上施加实例监督（direct），与通过训练期小投影头后在64维空间施加相同监督（projected）。主对照为第三轮raw的 projected−direct；上一轮control只作辅助参照，不另训control。训练损失或投影空间相似度改善不能替代检测收益。

两组均从 `output/g5_final_sampling_long40_20261128/results/best_raw.pth` 的 `model` 重新开始，使用对应冻结模型定义。保留原C、300 query、首层采样、六层G5、DDF关闭及全部原detach；不修改检测器forward、原匹配、完整检测损失或推理计算。

结果根目录为 `output/g5_query_projection_pair_20261202/`，实际运行源码、配置和Slurm脚本在其 `source/` 下冻结。上一轮辅助control固定使用 `output/g5_query_instance_pair_20261202/control/epoch3.pth`，由每个阶段的 `--control-reference` 显式传入。

## 投影结构与梯度路径

两组receiver均仅训练首层 `gateway.*`、`linear1.*`、`linear2.*`、`norm3.*`，共789,248参数、10个张量；其他检测器参数及BN冻结，完整检测损失仍经后续冻结算子向receiver回传。

- direct：沿用原实例监督，输入为原生256维q1与detach后的q6。
- projected：共享投影头 `P = LayerNorm(256, elementwise_affine=False) → Linear(256,128,bias=True) → GELU → Linear(128,64,bias=True)`，共41,152个可训练参数，仅有 `instance_projection.fc1.weight/bias` 与 `instance_projection.fc2.weight/bias` 四个状态张量。
- P采用PyTorch标准初始化，在保存并恢复CPU RNG状态的上下文内固定seed0，不消耗外部数据或模型随机序列。
- 投影计算关闭autocast并将输入转为FP32。q1分支计算 `P(q1)`，梯度进入receiver及P；q6分支在整个 `P(q6.detach())` 外使用 `no_grad`，不会通过参考路径更新q6或P。
- P仅由训练损失显式调用，不安装前向hook、不改变模型forward；原始q1/q6张量不原地修改。训练checkpoint可保留P用于续训和诊断；最终检测器导出去掉且只去掉 `instance_projection.` 前缀，保留原1,272个状态张量并严格加载原模型。

## 实例目标保持一致

捕获首层G5之前的q1及末层q6，只取最后300个普通query，DN继续由原检测损失监督。复用原criterion实际matcher结果，以同GT连接pre匹配和最终匹配，不要求query slot一致。

- 可靠参考：最终框IoU≥0.5且类别top1正确。
- 有效anchor：pre框IoU≥0.3、有同GT可靠参考，且最终IoU不低于pre IoU。
- 正对为同GT；负对仅为同图、同类、不同GT的可靠末层参考。
- 对direct的256维输出或projected的64维输出使用相同的无参数LayerNorm与L2归一化，损失为 `1-cos` 加温度0.1的同类实例softmax交叉熵；无同类负例时交叉熵为0。
- 按8卡有效anchor总数归一化；空集保留可微零。匹配、框、可靠性筛选和参考分支不接收附加损失梯度。

原 `tools/query_instance_features.py` 的损失及筛选逻辑保持不变。该目标仍不覆盖pre IoU<0.3或缺少可靠末层参考的query，必须记录有效anchor及带负例数量。

## 独立校准与三轮训练

两组均使用完整原检测损失加本组 `lambda * L_instance`。各自从同一raw初值、seed0/data epoch90的前4个训练batch独立校准；不更新参数、不依据验证指标挑权重。只对共同receiver集合比较梯度，P梯度不计入校准分母：跨rank平均FP32反缩放梯度后，固定 `lambda_arm = 0.1 * sum(norm(g_det_receiver)) / sum(norm(g_inst_receiver))`。记录各batch范数、梯度夹角与有效anchor；无有效anchor、实例梯度全零或非有限则停止。

校准和每组两步真实AMP/DDP预检都丢弃，正式训练重新加载原始权重并重置随机状态。预检确认同初值的检测预测、原检测损失及原检测梯度一致，附加梯度有限非零，冻结状态不变；projected额外确认P有梯度而参考分支无梯度。

- direct与projected各3轮，seed0，数据epoch90–92，640弱增强；train总batch16、val总batch32，每组1,212次成功更新。
- AdamW：receiver LR1e-5；projected额外P组LR1e-4。沿用WD1.25e-4，receiver与P分别按norm0.1裁剪，不把P混入receiver裁剪范数。
- 保留完整criterion及aux/DN监督；AMP scale256/growth10000；重建optimizer/scaler/EMA，EMA仅平均可训练参数，decay0.99。
- 同一个exclusive完整8GPU节点串行执行两组，不指定或排除节点。

## 诊断、导出与判定

每轮记录raw/EMA检测指标；末轮记录固定C对应的pre、首层G5及final几何/分类统计，以及弱query、已有好query的变化。特征关系同时保留原生256维诊断和共同固定P下的64维诊断；两组使用同一P、同一C对应、同一参考q6与可靠性筛选集合，避免把坐标系或筛选变化解释为q1改善。initial使用共同seed0初始P；final、source与control三个比较统一使用projected第三轮raw P的CPU冻结副本。64维指标仅解释训练目标，不单独支持检测收益结论。

主要结论使用固定第三轮raw的 projected−direct，并辅助报告与原始保留模型、上一轮control的差异。重点看AP/APs/AP75及已有好query退化；EMA作为辅助，不择优替代固定端点。若仅投影空间目标改善而检测没有改善，不直接延长训练。

训练checkpoint保留P状态，最终推理导出 `projected/detector_epoch3.pth` 仅包含原检测器1,272个状态张量；验证去P导出后原模型严格恢复且12项检测指标复现；局部测试另确认P不参与检测前向。P不在推理路径中，不做或宣称同权重ON/OFF检测增益。

## 执行状态与结束检查

当前状态：**作业23629已提交**，初始化、校准及预检已通过，已进入direct组正式短训练；不创建commit。

`slurm_files/run_query_projection_pair.slurm` 按 `initial → calibrate → preflight → train direct → train projected → final` 执行，所有阶段传入固定辅助control路径。结束时检查初始比较和预检通过，两个arm均完成1,212次optimizer/EMA更新且零跳步；检查 `final_comparison.json`、`source_comparison.json`、`control_comparison.json`，再逐rank核对完整输入轨迹相同。全部通过后将 `manifest.json` 标记为completed，并记录 `paired_input_traces_equal=true`。比较文件的passed表示流程与一致性检查通过，不表示projected的AP必然提升。

必要验证范围限于投影结构/梯度/导出、配对流程局部测试及Slurm语法检查；随后执行已批准的三轮配对训练，不延长训练或追加benchmark。实际提交信息和指标待作业执行后补录。

本地准备验证：15项针对性测试通过；冻结源码严格恢复原raw全部1,272张量，新增仅4个P张量；两组receiver参数集合一致，去P后原模型严格加载通过。

作业23629启动验证：548张验证图两组预测逐项一致，12项指标精确复现；8个rank的两步AMP/DDP预检全部通过，初始预测、原检测损失和原检测梯度差值均为0，P及receiver均实际更新，冻结参数/BN不变。四batch训练梯度校准得到direct λ=0.24669940124277376（与23608相同）、projected λ=0.12608684726275923。direct首个正式更新已确认，零跳步。尚无训练效果结论。
