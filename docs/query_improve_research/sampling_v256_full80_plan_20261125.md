# 首层采样与原版V256：各80轮从头全量训练

日期：2026-11-25。用户明确要求停止22891，并对两个模型各做80轮全量训练；进一步确认**仅加载backbone预训练，G5/C/新增模块重新初始化**，V256选原版自由学习注意力权重的版本。

## 模型与初始化

两组共同保留六层G5、C的1200→300筛选与池监督、原参考框/detach及DDF关闭。

- sampling：当前首层stride8采样调节，复用C的`4×3×32`证据，零初始化384→48投影，每轴位移上限2输入像素；没有内容头。
- v256：作业22839的模型结构，Q来自原query，K来自C边界证据，V来自相同位置的256维stride8特征；保留语义token、可学习log(99)偏置和初始1%边界质量。这里不固定1%权重，不启用首层采样调节。

唯一训练权重来源为`weight/hgnetv2/PPHGNetV2_B4_stage1.pth`的backbone预训练。两组分别以seed0构建，检查全部共享张量完全一致，再保存未更新的初始状态以隔离模型构建和训练数据的随机数消耗。不会载入已训练C、G5或query头的成品权重。保存的完整初始化文件仅打包backbone预训练与本次新建随机模块，`optimization_steps=0`。

## 训练协议

采用原生DetSolver的完整80轮日程，配置基于`configs/dfine/boundary_query_scratch80/common.yml`所引用的原G5全训配置，并以C结构替换模型。两组训练日程完全相同。

| 项目 | 设置 |
|---|---|
| 预算 | 每组80个外层epoch，404次尝试/轮，共32320次；实际更新与跳步单独记录 |
| GPU | 每组一个8卡节点，两组串行，不指定或排除节点 |
| batch | 训练16（每GPU2），验证32；采用已有显存可承受设置，区别于旧G5全训batch32 |
| seed | 初始化及训练均为0，共享参数一致、loader随机种子一致 |
| 优化器 | 原生AdamW，backbone规则组1.25e-5，其余参数2.5e-4，betas=(0.9,0.999)，WD1.25e-4，保留原配置norm例外 |
| 调度 | LinearWarmup 500步；原配置MultiStepLR milestones=[500]，80轮内没有按epoch降LR |
| AMP | 初始scale256；显式FP32损失输入，保留原生scaler调节 |
| EMA | decay0.9999、warmups1000；保留原生更新和stage2处理 |
| BN/冻结 | 原生训练行为及SyncBN；保留backbone原有stem/FrozenBN设置，不冻结整个G5 |
| 增强 | 原完整训练增强；外层epoch72开始停止强增强和多尺度 |

batch16使每轮尝试数与旧G5的batch32全训不同；本次两组之间可按同预算比较，不能把它说成复现旧G5全部训练条件。当前微调使用的分组LR、强制全部BN eval、固定EMA0.999均不沿用。

原生stage2在epoch72回载`best_stg1.pth`的模型、optimizer、scaler、EMA及scheduler状态，无提升时可能再次回载。保留这些算法行为，记录外层epoch、内部last_epoch及回载事件。原生EMA按训练尝试更新，包含AMP跳步；报告时区分累计实际更新和被回载的EMA计数。

## 必要验证与结果记录

1. CPU核对两组共享初始化、backbone权重来源和模型开关；不使用原C AP作为新随机模型的初始指标门槛。
2. 每组正式训练前做3步batch2×800的真实GPU预检，检查损失/新头梯度有限、实际参数更新及显存；更新丢弃。随机初始化的bbox头也为零，因此不套用“从已训练C出发时首步定位梯度非零”的判据。
3. 复用原生80轮训练循环，不另写微调循环。训练入口显式把AMP输出转FP32交给现有criterion，不新增损失；打开已有更新/回载记录。
4. 每轮评估完成后、任何stage2回载之前，额外保存`evaluated/last.pth`、`evaluated/best.pth`及完整12指标，明确绑定外层epoch。原生`last.pth`只在stage1更新，不能作为80轮末态。
5. 每组完成后，对`evaluated/last.pth`的EMA自动做固定权重ON/OFF和固定GT定位统计；第80轮为主终点，最佳轮作补充。采样模型继续报告pre-box/首层G5/最终框，V256报告最终框及真实注意力质量/query变化。

输出根目录：`output/g5_sampling_v256_full80_20261125_r1/`。配置、冻结源码、两组未更新初值、预检、每轮曲线、最佳与末轮权重分别保存。全部文档留在`docs/query_improve_research/`，不自动commit。

## 提交与验证

已提交Slurm数组 **22951**：`22951_0`为sampling，`22951_1`为原版V256，数组并发限制1。无节点指定/排除。首先在同一个节点依次完成两组3步预检；两个报告均通过后才进入80轮训练，后续任务复用这两份预检结果。

局部测试：训练入口4项、预检5项、实验配置/共享初值2项通过。实际CPU组装检查已通过两组strict初始化与完整optimizer参数分组；1271个共享张量逐位一致，backbone与本地预训练逐位一致。sampling总参数31,575,380，V256为31,632,021。

首次准备目录（不带`_r1`）在CPU组装时发现sampling配置误带了仅适用于V256的`content_attention_value_source=feature`；已改为sampling用evidence、V256用feature并加入回归测试。此问题发生于GPU提交之前，无训练更新；旧准备文件保留。

GPU启动验证：两组均通过3步原生warmup/AMP更新、新头总梯度/权重变化、1200池/300槽位映射和640无GT推理。batch2×800预检峰值分别为sampling 4938.14 MiB、V256 5038.54 MiB。预检更新已丢弃。`22951_0`已进入正式epoch0/80训练，`22951_1`等待`JobArrayTaskLimit`，没有同时占用两个GPU节点。

主要结果入口为各组的`results/metrics.jsonl`、`results/status.json`、`results/stage_reload_events.jsonl`、`results/evaluated/{last,best}.pth`，以及训练后`final_ablation.json`；V256另有`final_geometry.json`。原生训练日志和resume checkpoint也保留。此处记录的是启动验证，尚未产生完整轮次成绩。

2026-11-26完成更新：两组80轮及自动消融均正常结束，最佳均为第80轮；采样AP30.068040/AP75 30.034258/APs20.580995，V256 AP30.028700/AP75 30.190210/APs20.450059。采样ON−OFF的AP/AP75/APs为+0.200474/+0.246750/+0.252327个百分点，V256为+0.024337/+0.067511/+0.055909。详细分析见[80轮结果文档](sampling_v256_full80_results_22951_20261126.md)。

## 已停止任务

22891已按用户要求取消，运行1小时45分34秒。完整保存9轮、3636次更新，最佳AP29.755615；取消时轨迹到第10轮第12次更新，累计3648次、0跳步，末12次未形成完整轮checkpoint。旧目录`output/g5_boundary_first_sampling_24ep_20261125/`保留，不作为新80轮初始化。
