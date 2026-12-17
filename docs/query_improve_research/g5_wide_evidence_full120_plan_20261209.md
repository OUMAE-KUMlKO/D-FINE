# 宽带共享G5从原始预训练完整训练120轮（2026-12-09）

用户已授权给39ms部署版本对应的宽带结构做完整训练。沿用23843共享G5的120轮协议，只训练宽带组；保留工作区修改，不提交。必要预检通过、正式训练确认成功更新后停止持续盯守。

## 模型和初始化

- 冻结模型源码以39ms归档`desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/source`为基础，添加独立wide full120训练入口、配置和Slurm脚本，不改归档。
- 从`output/g5_shared_evidence_full120_20261208/initialization.pth`的原始零更新状态开始：仅骨干预训练、检测器随机，原1272项参数状态；75936参数内容头以seed0零输出初始化，构模后1284项。严格检查optimization_steps=0、seed0、没有训练后optimizer/EMA状态。
- 不读取30.5270、30.46或其他训练后检测器权重。39ms归档只是模型定义与部署对照来源。
- C只筛选一次，1200候选池选300；保留首层采样和首层边界条件内容重构、六层G5、33候选/边、64维证据和DDF关闭。
- 首层G5使用2输入像素间距的宽带编码，buckets32/64/128，wide_chunk128、fallback_chunk32；后五层共享门控前证据，保留各自query门控/当前框offset/评分/分布修正。
- 共享证据不detach；后五层不用的projection/strip_encoder/edge_fusion共249920参数冻结并移出优化器，其余按原训练规则联合优化，保留原stem/norm冻结规则。
- 训练用普通可训练模块，不启用Conv/BN部署融合、torch.compile尾段、推理缓存、通道裁剪、切向前移或readout编译。训练结束后再对所选权重应用已验收部署路径。

## 同协议120轮

- seed0；6471训练图/548验证图；单个完整8GPU节点，不指定或排除节点；总train batch16、val batch32，每轮404次尝试。
- AdamW基础LR：backbone1.25e-5，其余2.5e-4；betas/WD与norm/bn零衰减保持，AMP初始scale256，全局clip0.1，500步原线性warmup。
- 前72轮保持基础LR及原增强/多尺度；data epoch72起固定640弱增强。之后按已完成epoch数进行余弦衰减，120轮结束到0.1×，无阶段回载或验证下降后临时重排计划。
- 原完整criterion、候选池/aux/DN监督；首层采样投影沿用最终加权L1+GIoU梯度替换，其余参数接收原完整损失。
- 原EMA decay0.9999/warmups1000和每次尝试更新语义。逐轮记录raw/EMA完整12指标、实际LR、成功/跳步次数及宽带/共享执行统计，保存完整epoch、last、best_raw和best_ema及各rank RNG。

## 必须处理的多尺度细节

历史宽带短适配固定640，而完整训练包含800等分辨率。独立训练context在每次forward开始读取实际H/W，令宽带间距始终为2输入像素。普通串行forward→backward期间保留该尺寸，以便checkpoint重算使用相同几何；不在forward返回时复位。

保持`WideBandEvidence → G5CacheDiagnostic(checkpoint_encoding=True)`安装顺序，context覆盖前向和反向。宽带统计中的encode_calls包含反向重算及预检autograd探针，不能要求恰好等于forward数或恰好两倍；各层实际采样与共享分别报告。

## 最小充分验证与启动

1. CPU局部测试动态尺寸、checkpoint梯度、上下文恢复、配置和元数据；冻结源码中严格构模，核对空优化器/初始化来源、参数范围及LR边界。
2. 同一8GPU作业先做3步真实AMP/DDP预检，尺寸800→640→800。检查零初始化恒等、C一次/DN保持、raw/EMA独立、后五层共享、末层到首层证据编码器活梯度、内容/首层采样实际更新、梯度同步与零跳步。
3. 预检状态丢弃，新进程重新读取零更新初始化，正式连续训练120轮。确认前3次成功更新后结束本轮监控，不持续盯长训练。

实验目录预定：`output/g5_wide_evidence_full120_20261209/`；实际作业号及验收结果在启动后补充。

## 启动记录

- 作业 **23934** 已在调度分配的gpu14上进入正式训练，单节点8GPU，没有指定或排除节点。实验目录为上述路径，训练输出在`results/`，冻结源码在`source/`。
- 冻结源码上的6项局部测试通过。CPU严格加载原1272项初始化，构模1284项；可训练参数31,376,466全部且仅一次进入优化器，未使用的后五层编码参数249,920冻结；优化器状态为空，零更新初始化来源核验通过。
- 八个rank全部通过三步AMP/DDP预检，分辨率800→640→800，实际宽带编码尺寸与输入逐步一致；native/wide、内容ON/OFF、raw/EMA初始预测逐项精确相同。保留末层到首层编码器活梯度、全部原梯度同步与实际更新、C一次和DN保持检查。预检峰值显存4.497 GiB/卡。
- 预检进程退出后，正式进程重新从原零更新初始化启动，已确认3次成功更新。`results/provenance.json`明确optimization_steps=0、detector_checkpoint=null、preflight_state_discarded=true；`results/startup_updates.json`记录宽带共享和动态尺寸路径已生效。
- 本轮只确认启动成功，没有完整epoch指标；长训练继续运行，不持续盯守，不commit。39ms归档、当前研究分支已有修改及暂存内容保持。
