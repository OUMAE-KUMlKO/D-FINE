# 最终定位监督采样头：仅backbone预训练的80轮联合训练

用户已要求启动从头训练。本轮继承23181的采样头监督选择，模型结构保持 C＋原首层空间采样＋六层G5。没有新的内容反馈头，也不加载30.3034或其他已训练检测模型。

采用 stop-that-shit / brainstorming / writing-plans / test-driven-development 的聚焦流程，按用户授权直接实现与启动，不提交commit。

## 协议

- 仅加载 `weight/hgnetv2/PPHGNetV2_B4_stage1.pth`；encoder/decoder/G5/C重新初始化，首层采样投影We零初始化。seed0，与原22951_0初始状态作逐tensor一致性检查。
- 80轮、单节点8GPU、train16/val32；保留原强增强、多尺度及epoch72切换，原生backbone冻结策略、SyncBN和EMA；骨干LR1.25e-5，其余2.5e-4，AdamW WD1.25e-4，warmup500，AMP256，梯度裁剪0.1，EMA.9999/warmup1000。
- 检测器全部原可训练参数正常联合学习，接收原完整加权损失（分类、定位、FGL、aux、DN、候选池）；DDF=0。
- **只有We的参数梯度改为最终原加权loss_bbox＋loss_giou的梯度**。Hungarian匹配和归一化沿用原criterion，不新增损失、不改变detach、不改变前向。
- 通过一次额外的局部autograd.grad取得AMP缩放后的We定位梯度，并在正常完整损失backward时仅替换We的叶子梯度；其余参数仍接收完整损失梯度，DDP照常同步，随后执行原全局裁剪及optimizer更新。
- 与23181不同：这里其他模块从随机初始化联合学习，而非冻结成熟模型。故本次验证的是该监督选择的从头训练版本，不保证重现30.3034。

## 实现与检查顺序

1. 新增 `tools/final_only_sampling_gradient.py` 和局部测试：验证We等于最终定位梯度、共享上游及其他参数等于完整损失梯度，覆盖缩放及零定位梯度；先失败再实现。
2. 新增 `tools/train_final_only_sampling_full80.py`，复用原Full80Solver/native_adapters，限在训练epoch期间启用梯度替换，原入口及模型代码不改。
3. 新生成零更新初始化文件，逐项核对backbone预训练和原22951_0零更新初始化；冻结当前必要源码及有效配置。
4. 同一8GPU作业先执行三步真实AMP/DDP预检（每卡2张，800分辨率），检查We同步梯度等于定位梯度、原模块有梯度、实际更新与内存容量。随机回归头会使第一步We定位梯度为零；要求后续建立非零梯度和权重变化。预检状态丢弃。
5. 启动80轮正式训练，确认成功更新后停止盯守。主要报告第80轮EMA、辅助最佳权重；结束后自动评估末轮raw/EMA及各自采样ON/OFF，避免只看EMA峰值。

本次与历史22951_0的完整损失首层采样训练可作同初值/同协议参考，但跨运行实际AMP跳步数须记录，不能预先声称完全一致；30.3034仅作已训练性能参考。

## 启动记录

- 作业 **23404**，目录 `output/g5_final_only_sampling_scratch80_20261130/`；单节点8GPU，无节点指定/排除。
- 新生成1272个零更新初始化张量，与22951_0零更新初始化逐项相同；backbone逐项匹配指定预训练文件，没有加载训练好的检测器。配置/源码冻结于 `source/`。
- 6项局部及原训练入口回归测试通过，Python编译与Slurm语法检查通过。
- 三步真实8卡AMP/DDP预检全部通过：每卡2张800分辨率，峰值allocated显存18.6395 GiB；原检测器五个参数族均有有限非零梯度，We同步后梯度与最终定位梯度一致。第一步定位梯度为零，第二步起非零；三步内每个rank的We实际变化均大于零。预检状态已丢弃。
- 正式训练已完成前三次成功更新，We范数从0变为1.79195e-8，梯度替换次数与更新一致。共31,550,450个原可训练参数参与联合学习。
- 已停止盯守。主结果读 `results/metrics.jsonl`、`results/evaluated/{best,last}.pth`（EMA主指标）；训练策略在 `results/gradient_protocol.json`，末轮raw/EMA的ON/OFF在 `final_ablation_model.json` 与 `final_ablation_ema.json`。
