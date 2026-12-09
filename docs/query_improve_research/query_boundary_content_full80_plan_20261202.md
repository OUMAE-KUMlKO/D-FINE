# 边界条件内容重构：80轮从头联合训练

用户在短验证23631后明确要求对此方法进行一次80epoch训练；该授权取代此前仅做短诊断的限制。本次只训练正确边界证据这一组。

## 模型与初始化

- 模型：C筛选＋原首层采样＋边界条件多尺度内容重构＋原六层G5，300普通query，DDF关闭。
- 复用首层cross-attention原本已经采样的stride8/16/32加权内容，不改变原聚合顺序或直接重设采样位置、注意力权重，不增加图像采样。
- 原首层Gate/FFN后、pre-box及第一次G5前，显式写入 `q_new=q+sum_l B_l[g_l(E,q)*GELU(A_l LN(u_l))]`。E为C的四边×三法向×32维已选证据；32维瓶颈，共75,936参数，B_l零初始化。
- 直接更新最后300个普通query，DN前缀保持原输出。C证据与多尺度内容在新增支路保留梯度，使上游与下游共同适配；原encoder内容和参考框detach接口不变。
- 仅加载原始HGNetv2骨干预训练。复用已验证的零更新初始化 `output/g5_final_only_sampling_scratch80_20261130/initialization.pth`，其原1272个张量严格载入，随后独立seed0构造新增头。此文件是随机检测器初始状态，不是训练后的检测器权重。
- 不加载30.3034 raw模型或23631离线小头的训练结果。训练模型定义来自保留模型的冻结 `source/src`，新增内容支路由运行入口注册；不改动工作区已有模型源码。

## 训练协议

- 官方训练6471张、验证548张；80轮、seed0、总train batch16 / val batch32，单完整8GPU节点，不指定或排除节点。
- AdamW：backbone LR1.25e-5，其余原参数及新头2.5e-4；WD1.25e-4，warmup500，AMP初始scale256，全局梯度裁剪0.1。
- 原骨干stem/norm冻结规则、SyncBN、EMA(.9999/warmup1000)、增强/多尺度、epoch72切换及原生阶段加载策略保留。
- 原完整criterion（候选池、主输出、aux、DN等）监督检测器和新增内容头。**不使用短诊断的离线CE读出目标，不增加实例损失或训练专用投影头。**
- 延续现有final-only采样训练协议：仅原首层采样投影参数的梯度替换为最终加权L1＋GIoU梯度；其余模块均接收完整原检测损失。

## 实施与必要验证

1. `tools/query_boundary_content_live.py` 将已验证的小头接入真实前向；局部测试验证零初始化恒等、DN不变、实际内容与证据梯度、EMA deepcopy独立及state_dict恢复。
2. `tools/train_query_boundary_content_full80.py` 复用原Full80Solver与阶段训练协议。新增参数在优化器中恰好出现一次，学习率遵循原协议。
3. 冻结必要源码、配置和零更新初始化。唯一Slurm作业内先执行8卡真实AMP/DDP三步预检（每卡2张、800分辨率），检查原预测零初始化一致、新头和原模块梯度、采样梯度替换、实际更新及显存；预检状态丢弃。
4. 预检全部通过后，从原初始化独立启动正式80轮。确认正式成功更新后停止盯守，不额外启动配对组。
5. 保存原生训练可恢复checkpoint及 `results/evaluated/{best,last}.pth`。后者保存回载前实际被评估的raw与EMA；以outer completed_epochs=80判定末轮。
6. 训练结束自动评估末轮raw/EMA各自内容重构ON/OFF。只关闭本次内容支路，C、首层采样与六层G5保持开启。该消融衡量同权重使用内容支路的作用，不当作独立训练control。

主要训练曲线是每轮EMA原生验证；同时保留末轮raw和ON/OFF结果。对比已完成的同协议无内容头80轮基线可判断联合训练效果，30.3034仅作为不同训练历史的性能参考。

本轮不自动commit。训练目录和作业号在提交并验证启动后补充。

## 提交记录

- 正式训练作业 **23634**；唯一一组正确证据内容重构80轮训练，预检在同一节点内先执行。
- 实际目录：`/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_full80_20261202/`；工作区 `output/g5_query_boundary_content_full80_20261202` 为其链接。工作区新文件写入曾报ENOSPC，故使用空间充足的集群共享盘。
- 冻结配置去掉了两个值为false、保留源码不支持的历史开关（second_sampling_stateful、g5_query_feedback）；对应模块仍关闭，结构未改变。
- 两项接入局部测试通过；冻结模型严格载入原1272张量，新增后1284张量；优化器完整性与新头学习率验证通过。

## 启动验证通过

- 三步8GPU AMP/DDP预检全部通过；640原生验证尺寸下零初始化预测逐项一致，800训练预检峰值allocated显存18.6439GiB。
- 新头、原检测器及采样头均有有限梯度并实际更新；新头从第二步起获得非零最终定位梯度。DN前缀逐项不变，EMA头独立，严格state_dict恢复通过。
- 正式训练重新载入零更新初始化，已确认前三次成功更新；31,626,386个可训练参数。按计划停止盯守。
- 两次仅预检的失败尝试23632/23633分别修正了验证尺寸和冗余诊断反向；均未开始正式训练，错误记录保存在实验目录preflight_attempt_*。正式训练梯度流程仍为原协议。
- 后续读取 `results/metrics.jsonl`、`results/evaluated/{best,last}.pth`；末轮内容ON/OFF为 `final_content_ablation_{model,ema}.json`。
