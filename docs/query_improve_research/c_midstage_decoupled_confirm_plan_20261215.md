# C中期解耦：独立轨迹确认计划

24701的200步配对差值为+0.611032 AP、+0.428731 APs，但100步AP为负，实验组末点AP也略低于原raw。当前只支持一次确认，不支持直接启动长训练。

## 固定设置

- 完整新G5+C+Q；300query、DDF关闭，六层共享宽带G5不变。
- 两组重新从`g5_wide_evidence_full120_20261209/results/epoch_059.pth`的raw出发，恢复原AdamW、AMP、SyncBN及多尺度增强；data_epoch59。
- seed1，400步，200/400步均评估548张验证图；不读取24701的训练后权重，不挑选其中较佳的100或200步起点。
- control原监督；实验组native VFL＋独立C VFL，base logits与分类头权重detach，边界证据保持梯度；匹配及其他损失保持原样。
- 除raw外，恢复checkpoint已有EMA及更新计数，按原训练规则更新，独立报告EMA。不把raw与EMA交叉比较，也不在两个分量中事后只挑正结果。
- 真实两步AMP/DDP预检后丢弃预检状态，重新加载；最多一个8GPU节点，无节点指定或排除。

## 预先判断

需要200/400两个后期评估点的AP、APs方向一致，末点raw差值达到约+0.15 AP/+0.10 APs，且原EMA不出现反向退化，才考虑全量训练。继续报告相对各自起点的变化；仅某个点少掉一点、仅AP50改善、或raw/EMA矛盾，都不作为达标。

即使确认通过，也只能称为中期配对训练的积极信号，不能宣称超过归档30.5270。后续长训练应从原backbone预训练开始，沿用120轮协议检验最终收益；新监督没有推理增量。

入口：`tools/train_c_midstage_decoupled_confirm.py`；提交脚本：`slurm_files/train_c_midstage_decoupled_confirm.slurm`。训练后保存两臂raw、EMA、optimizer与scaler，保留全套结果而非仅峰值。

作业24705，实验目录`/cluster/home/zzy/D-FINE/output/c_midstage_decoupled_confirm_20261215/`。初始EMA AP28.487730/APs18.744358，恢复EMA更新计数23836（原AdamW成功更新23829，两者相差历史7次跳步）；EMA按原规则每个attempt更新。

2026-12-15北京时间19:01左右，用户要求暂时停止跟进，等待其在作业结束后通知继续。此时24705仍在等待资源；保留该作业排队并自动执行既定预检/400步实验，停止主动监控，不提交长训练。备用全训入口及切向污染诊断尚未运行。
