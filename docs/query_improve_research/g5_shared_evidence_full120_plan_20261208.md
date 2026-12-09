# G5共享证据从头全量训练120轮计划

**目标：** 用户已明确批准从原始骨干预训练和随机检测器初始化开始，对共享G5证据结构完整联合训练120轮，检验精度与效率折中。

**执行边界：** 只启动共享组；单个完整8GPU节点，不指定/排除节点；必要预检通过、正式训练确认成功更新后停止持续盯守。保留工作区改动，不commit。新增文档位于本目录。

## 模型和初始化

- C只筛选一次，候选池1200→300；保留现有首层空间采样优化、75936参数首层边界条件内容重构、六层G5读出和原detach/DN接口，DDF关闭。
- G5首层生成候选网格及门控前64维证据；后五层复用，保留各自query门控、当前框offset、评分及分布残差。
- 共享证据保留梯度，六层监督共同训练首层证据编码器；后五层未使用的projection/strip_encoder/edge_fusion冻结，不进入优化器。
- 复用`output/g5_final_only_sampling_scratch80_20261130/initialization.pth`的1272项零更新初始化：仅骨干预训练，检测器随机，严格检查optimization_steps=0，无EMA/optimizer/scaler训练状态。原内容头以seed0零输出初始化，总1284项。
- 不加载30.46模型、30.347共享适配权重或任何训练后的检测器参数。
- 按原训练规则联合训练骨干、encoder、C、首层采样、内容头、共享G5和decoder；保留原骨干stem/norm冻结规则与SyncBN。

## 120轮固定协议

- seed0，6471训练图/548验证图；总train batch16、val batch32；每轮404次尝试，共48480次。
- AdamW基础LR：backbone1.25e-5，其余2.5e-4；原betas/WD与norm/bn零衰减，AMP scale256、全局clip0.1，500步原线性warmup。
- 前72轮保持基础LR（warmup除外）及原增强/多尺度；data epoch72起固定640弱增强。
- 后期LR倍率：`f(t)=1`（t≤72），否则`0.1+0.9*(1+cos(pi*(t-72)/48))/2`（72<t≤120），t为已完成epoch数。全部参数组同倍率，比例不变；第120轮结束到0.1×。不在验证下降后临时改计划。
- 原完整criterion，主输出/候选池/aux/DN监督保持；只对首层采样投影保留原最终加权L1+GIoU梯度替换策略，其余参数接收完整原损失。
- EMA沿用decay0.9999/warmups1000及原每次尝试更新语义；逐轮同时记录raw/EMA的12项指标、成功/跳步计数和实际LR。
- 连续120轮循环，不调用原生含阶段自动回载的fit分支，不回载best_stg1。
- 每轮保存完整`epoch_XXX.pth`及`last.pth`、最佳raw/EMA；包含model/EMA/optimizer/scaler/schedulers、epoch和cache_mode、初始化出处及各rank RNG/loader generator状态。worker内部状态不保证逐位恢复。

## 实现和必要验证

- [x] 新建`tools/train_g5_shared_evidence_full120.py`及局部测试，复用已有单层内容训练器和无回载循环；G5上下文按raw/EMA分别安装，构建EMA前不持有诊断hook，避免deepcopy泄漏。
- [x] 新建`configs/query_research/g5_c_shared_evidence_full120.yml`、Slurm入口，冻结来源为已验证的`output/g5_cache_adaptation_pair3_retry_20261208/source`。
- [x] CPU严格初始化/参数范围/优化器/计划LR边界及保存逻辑验证：1284项状态、31,376,466可训练参数全部且仅一次进入优化器，249,920未使用编码参数冻结，优化器为空；最终7项局部测试通过。
- [x] 同一8GPU作业先做3步真实AMP/DDP预检：800训练分辨率、共享初始化恒等、全模块活梯度及实际更新、后五层编码跳过、C一次/DN保持、采样梯度路由和EMA独立。
- [x] 预检状态丢弃，独立进程重建随机初始化正式训练120轮；已确认3次成功更新，停止持续监控。

## 启动记录

- 正式作业：**23843**，单节点8GPU；实验目录`output/g5_shared_evidence_full120_20261208/`，训练输出为其`results/`。源码、配置、入口均已冻结到`source/`。
- 实际初始化保存为实验根目录`initialization.pth`；来自`/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_full80_20261202/initialization.pth`所保留的原始零更新初始化。严格元数据验证为`backbone_only_random_detector_initialization`、optimization_steps=0、原1272项状态。
- 8个rank全部通过3步预检；640评估时baseline/shared、内容ON/OFF、raw/EMA的框与分类均逐项严格相同；800训练时后续层到首层证据编码器梯度有效，完整loss产生实际编码器更新；峰值显存5.624 GiB/卡。报告：`preflight.json`及`preflight_initial_predictions_rank*.json`。
- 独立正式进程确认零更新初始化、空优化器及独立EMA，随后已成功更新3次。共享缓存每次前向只由首层编码，后五层均命中缓存且各自query读出执行；见`results/startup_updates.json`、`results/provenance.json`。
- 首次预检23842在正式训练0更新时退出：raw与EMA的requires_grad状态不同，分类出现约9.54e-7的FP32数值差异。CPU因果对照证实，统一为正式评估的参数推理状态即可完全消除；预检临时冻结并恢复原梯度标志，仍保留全部严格恒等断言，未放宽容差、未改模型或训练协议。旧入口与失败报告保留在`attempts/23842/`及原Slurm日志。
- 当前仅确认启动成功，尚无完整epoch验证指标；本轮不commit，不持续监控长训练。

## 解释边界

本次共享结构、连续训练行为及后期LR与历史30.46训练不同；历史结果仅作性能参考，不能将差异全部归因于共享结构。目标为接近原精度并保留显著加速，不预设恢复剩余0.1 AP或获得+1 AP。
