# 单层30.458模型：最佳EMA权重初始化后的32轮微调

日期：2026-12-06。用户授权先整理并提交单层最佳版本，再自主推进性能改进，直至长任务启动。

## 依据与方案

单层最佳checkpoint出现在第88轮：EMA AP30.4580，raw AP26.3730。此前完整resume恢复的是较差的raw和对应旧动量；双层低学习率续训也未超过其起点。因此本次直接检验从真正的单层30.458权重开始，能否通过稳定联合微调获得提升。

- 使用`g5_query_boundary_content_extend120_20261203/results/best_ema.pth`的`ema.module`严格初始化新model，1284个张量；不加载该文件中的raw模型和旧优化器状态。
- 新建AdamW、scaler和scheduler；新EMA从相同model复制，updates=0。明确标记为新微调阶段，而非完整resume。
- 单层模型结构完全保持：一次C、300query、首层空间采样、首层边界条件内容重构、六层G5、DDF关闭，沿用原detach/DN接口。
- 保持原可训练范围及stem/norm冻结约定，完整检测器和内容头联合优化；原完整criterion以及首层采样最终定位梯度规则不变。
- 微调32轮，本地轮次0至31，数据/增强epoch使用88至119，固定在后期弱增强阶段。train16/val32，单个8GPU节点，不指定或排除节点。
- backbone最高LR1.25e-6，其余2.5e-5；新优化器使用原500步warmup，此后保持低LR。保留原EMA(.9999，warmup1000)、AMP初始scale256及梯度裁剪0.1。
- 显式训练循环，无阶段内回载；分别验证raw/EMA，保存完整最新及各自最佳状态，最佳统计包含初始30.458。
- 源checkpoint未保存RNG，本地seed0重建；不是复刻原未中断训练轨迹。

这是一项训练起点和微调协议实验，不是新的结构创新，也不预先承诺提升1AP。未复用未入选C候选，不增加额外采样或第二层内容头。

## 实施与验证

- [x] 单层归档：独立分支`archive/g5-single-content-ap3046`，保留主工作区全部暂存内容；8项局部测试及完整验证复现后提交`b406455`（归档首层边界条件内容重构及AP30.458单层基线）。
- [x] 新入口`tools/finetune_query_boundary_content_ema.py`完成，源EMA选择、新优化器/EMA状态、LR/warmup和轮次计数4项测试通过。
- [x] 从已提交单层版本冻结新实验源码；548张验证图上初始raw/EMA各12项指标最大偏差均为0，通过后开始训练。
- [x] 作业23755运行中，首批3次真实AMP/DDP更新成功，首层采样梯度路由和内容重构均生效。

旧双层低LR作业23753已停止，最后完整验证到内部第96轮；全部结果保留。单层归档验证作业23754先占用节点，长训练在其退出且归档提交完成后启动。

新实验目录：`output/g5_single_content_ema_warmstart32_20261206/`，作业23755，提交脚本`slurm_files/run_single_content_ema_finetune32.slurm`。启动验证见`results/initial_validation.json`：raw/EMA均AP30.4580086744，optimizer状态为空，EMA更新计数0，目标三组LR为`[1.25e-6, 2.5e-5, 2.5e-5]`。原权重和归档commit保持，新实验代码未另行提交。
