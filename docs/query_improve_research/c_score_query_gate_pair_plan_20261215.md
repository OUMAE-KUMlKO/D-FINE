# C候选条件评分门控短配对（2026-12-15）

## 改动

现有C的边界评分残差仅由边界证据产生，再通过原分类头添加到原分数。本次让同一个候选的encoder内容参与判断哪些边界评分通道更有用：

`gate = 2 * sigmoid(Linear(LayerNorm(pool_memory.detach())))`

`delta = delta_projection(fusion(encoded_boundary_evidence) * gate)`

LayerNorm无仿射参数，Linear为256→32，权重与偏置全零，共8224个新参数。初始gate严格为1。门控只作用于C评分分支，不改变原始结构化边界证据，因此不改变Q的证据处理方式。候选选择改变后，Q仍读取实际选中候选对应的证据。无额外图像采样；不用未入选候选重构query。

这与前端旧`query_conditioned`开关不同：旧开关在结构化证据上施加门控，会同时影响Q的输入，本次保持旧开关关闭。

该结构是待检验假设，不能由原Top300覆盖率下降直接推断必然有效。

## 配对协议

沿用24641的初始化、200步、固定640后期数据轨迹、完整检测损失及100／200步全548图评估；取消原分数锚定，两组都使用原监督。

- 同一23934第86轮最佳`ema.module`（AP30.354534），原可训练检测器参数全部参与，BN统计冻结；不使用保留30.5270 raw替换初始化。
- control：原C评分，新门控冻结且旁路。
- gated：C评分启用门控，新头LR1e-4；共同参数LR1e-5、backbone5e-7，原AdamW分组与全局梯度裁剪0.1。
- 两组使用同一实际batch并复原Torch随机状态；原首层采样仅最终定位损失的梯度规则保留。C只筛一次，300query，完整Q、六层共享宽带G5、DDF关闭。
- 不建立新EMA，评估训练后的`model`。仅一节点8GPU，不指定或排除节点。
- 先CPU局部测试，再两步真实AMP/DDP预检；预检更新丢弃，训练重新加载初值。
- 200步后补充同一gated权重关闭门控的全验证，用于分离新增门控的实际作用与共同参数适配。

需同时查看AP/APs、候选覆盖及ON−OFF；覆盖增加本身不等于检测提升。短实验用于筛选，不据此宣称收敛精度或自动启动长训练。不commit。

## 已实施及提交状态

- `tools/c_score_query_gate.py`：注册独立评分头，通过临时context只门控`delta_projection`的输入；运行时可ON/OFF。
- `tools/train_c_score_gate_pair.py`：复用24641配对训练实现，两组锚定权重均为0；历史字段`anchored`在本实验代表门控组，具体含义写入metadata。
- `tests/test_c_score_query_gate.py`：4项CPU测试通过，验证恒等初始化、C评分可变化而同候选Q证据不变、无新增采样、条件detach与新头梯度、关闭及退出恢复。
- 从冻结源码构建完整检测器，以1×3×640×640输入完成CPU集成验证：初始分类与框预测逐项一致、control头冻结、优化器参数覆盖正确、候选组新头LR1e-4。原1284项严格加载后追加2项门控state。
- 已提交作业**24653**，提交时间2026-12-15 12:42（北京时间）。初次确认状态为`PENDING(Resources)`，尚未取得真实AMP/DDP预检或训练结果。
- 实验目录：`/cluster/home/zzy/D-FINE/output/c_score_query_gate_pair_20261215/`。`source/`基于24641冻结源码，只覆盖上述门控、训练入口、测试、Slurm与本文；`manifest.json`和`cpu_validation.json`记录来源及验证。
- 调度限制为一节点8GPU、20分钟，无指定／排除节点。作业自动执行两步预检→重新加载→200步配对→同权重ON/OFF，任一步出错即停止。

复现新检查点时先安装`install_score_query_gate(model)`再严格加载`model`，推理期间进入`CScoreQueryGateContext(model, enabled=True)`；只加载参数而未启用context会旁路门控。现有保留模型和归档均不变。
