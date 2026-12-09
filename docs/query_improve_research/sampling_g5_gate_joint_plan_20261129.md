# 首层采样与G5通道门控有限联合适配

## 问题与单变量设计

用户已授权检验有限联合适配。此前仅优化We的final-only有小幅收益，补pre监督和打开初始参考梯度均为负。本次保留有效目标与原detach，只改变训练参数范围。

首选第一层G5的query通道门控：它直接接收首层采样后的query，是采样与既有边界证据融合的接口。解冻完整G5会同时改变边界特征提取、融合及残差预测，变量过多；解冻末层门控主要检验末端校准。因此先只解冻第一层已有`query_projection`，不增加模型结构。

```python
sampler = ('first_sampling_head.projection.weight',)  # 48×384 = 18432
gate = ('refiner.heads.0.query_projection.weight',    # 64×256
        'refiner.heads.0.query_projection.bias')      # 64，共16448
joint = sampler + gate                               # 共34880
loss = losses['loss_bbox'] + losses['loss_giou']       # 原criterion已加权5/2
```

原G5门控为`candidate_features * (1 + tanh(query_projection(query)))`；其余边界特征投影、条带编码、score_head和后五层G5均冻结。第一层校准corners经`pred_corners_undetach`累计到末层，最终框损失可回传到门控；We仍沿query路径获得梯度。DN不进入G5门控。初始参考、迭代参考、G5采样几何及FGL目标保持原detach。

所有参数均读取source84的`ema.module`，不重新初始化门控。C筛选、300query、DDF关闭、原G5六层5×7/33候选、首层±2像素采样、已有证据复用保持不变，无新增推理参数、采样或算子。尚未实现全前向一次采样。

## 最小实验

1. 8批真实数据的sampler_only/gate_only/joint探针，逐臂恢复同一源权重和RNG。同权重前向/loss/匹配须相同；联合时三个tensor均有有限非零final梯度，非训练参数无梯度且不变；真实AMP更新成功，分别记录We、gate及总梯度范数/global clip情况。固定原final union配对，记录单步最终loss/IoU；24次探针更新全部丢弃。
2. 从source84重新开始joint一轮，复用23180作为sampler_only对照。所有数据/优化条件相同：seed0、data epoch84、640弱增强、404步、train16/val32、AdamW LR1e-5、WD1.25e-4、global clip0.1、AMP256/growth10000、EMA0.99只平均训练参数。加入gate可能改变global clip强度，须记录，暂不另改学习率或clip规则。
3. 检查raw/EMA的AP/AP50/AP75/APs，初始评估和恢复全部训练tensor后的12指标复现source，所有其他参数及BN精确不变。若joint改善，再补同协议gate_only一轮，以区分联合适配与单独门控调优。joint优于sampler_only本身不证明协同收益。
4. 若joint为负，结束本次有限解冻试验，不追加负结果长训练；若有一致定位收益且gate_only对照支持，再决定是否值得扩大预算。保留23181第6轮最佳。

## 实现计划（writing-plans）

- [x] 新建`tools/train_sampling_g5_gate.py`，复用严格source加载、criterion、数据协议；不修改旧trainer或src。只增加本实验的显式训练参数集合管理、EMA、冻结快照、全部训练参数source恢复和一轮训练入口。
- [x] 公共接口：`configure_trainable(model, mode)`返回按sampler/gate顺序的`dict[str, Parameter]`；支持sampler_only/gate_only/joint；`snapshot_frozen(model, keys)`、`assert_frozen_unchanged(model, reference, keys)`；`TrainableEMA(model, keys, decay=.99)`；`evaluate_model(..., source_state=None)`按named tensor恢复源权重并在finally恢复训练值/flags。CLI训练仅需`--mode joint|gate_only`。
- [x] 先在`tests/test_train_sampling_g5_gate.py`验证白名单/形状、冻结范围、EMA及恢复多tensor行为，再实现。不能原样复用仅处理We的旧EMA或source恢复。
- [x] 新建`tools/probe_sampling_g5_gate.py`，复用已有observer、RNG恢复、固定union IoU工具；按上面的三个模式核验真实梯度和更新，不更改匹配。必要局部测试放`tests/test_probe_sampling_g5_gate.py`。
- [x] 新建`slurm_files/run_sampling_g5_gate.slurm`，冻结本轮src/tools/config，先探针通过再训练joint。最多一节点8GPU、不指定节点、不排除节点。
- [x] 跟踪短实验到完成，读取准确指标并写结果文档至本目录；有收益时执行gate_only对照。已有修改保留，不自动commit。

使用Python/PyTorch、原D-FINE训练与Slurm工具；不添加依赖。原工作分支继续使用，每个实验冻结源码与配置隔离运行。

提交记录：作业23272，`output/g5_sampling_g5_gate_joint_20261129/`，先GPU探针再joint一轮。

完成：23272联合与23274门控单独均正常结束；联合相对采样单独无明确增益，不扩大预算。结果见`sampling_g5_gate_joint_results_23272_23274_20261129.md`。
