# C原分数锚定：200步短配对（2026-12-15）

用户已同意按24638报告中的方案推进。本轮使用stop-that-shit轻量模式：只新增实验适配器和入口，保留正式模型代码与工作区已有修改，不commit，不自动启动长训练。

## 唯一方法变量

- control：原`VFL(corrected_logits)`。
- anchored：`0.5*VFL(base_logits)+0.5*VFL(corrected_logits)`。
- 两项使用原C池同一次Hungarian对应、同一粗框IoU软标签和num_boxes；分类总权重1。不额外匹配，不改变encoder框、decoder/aux/DN/FGL监督，DDF继续0。
- 临时前端hook导出base_logits；criterion的encoder分类调用混合两项。其他VFL调用（decoder/aux/DN）保持原样，forward/state_dict不增加结构或参数。

## 配对协议

两组从23934第86轮最佳`ema.module`完全相同的1284项状态出发，初始AP30.354534/APs20.965211。这是从成熟EMA初始化的短适配；后续按`model`评估，不新建EMA，不称从头训练。

- 同一完整8GPU节点，global train batch16/val32，seed0。
- 每个batch只取一次数据，两组依次使用完全相同的图像/GT；在第二组前恢复torch CPU/CUDA RNG，检查两组随机数消费一致。两组完成反传后才同步决定是否共同更新/跳步。
- 各200次更新尝试，约0.5轮数据；预先固定第100/200步评估，最终200步作为主比较，不按验证峰值筛选结果。
- 原可训练检测器参数全部可适配，保留构模时冻结的stem等参数及原共享宽带路径下后五层闲置编码器冻结。BN统计固定，BN可训练仿射参数按原参数组处理。
- 新建AdamW，沿用原参数组、betas和weight decay；主LR1e-5、backbone LR5e-7，无额外warmup/调度，原global gradient clip0.1；AMP init_scale256。
- 输入采用原训练pipeline第85个data_epoch的后期设置：固定640，已结束强增强；保留该阶段原有其他变换。两组样本与增强共用同一实际batch。
- 原首层采样权重只接收最终L1/GIoU梯度的规则继续执行。完整Q、六层新G5、300query和C1200池均保留。

## 必要验收与执行

1. 定向单测：control精确恒等；锚定只改encoder VFL；复用匹配/软标签；base和校正支路梯度正确；退出恢复。
2. 冻结23934源码副本，仅覆盖新增适配器、训练/评估入口及测试文档。
3. 一次548图初始FP32复评精确复现12项指标，并检查两份模型初始预测一致。
4. 独立进程做两步真实AMP/DDP预检：初始非目标loss逐项一致，encoder项符合公式，C原分类头/边界头和Q/G5得到有限梯度，BN与冻结参数不变。丢弃这两步状态。
5. 新进程重新从同一EMA初始化做正式200步配对。同步跳步，记录数据ID、随机轨迹、实际更新数、分类两项数值。
6. 100/200步完整548图评估；同时统计pool1200、原Top300、C重排300的小目标覆盖及新增/丢失覆盖。确认只是恢复原排序还是也提高最终AP/APs。

200步用于检验该目标是否能产生正向响应；无收益不能排除完整训练潜力，有收益也不能代替从同一预训练初始化的全量训练证据。依据最终AP/APs和候选覆盖共同判断，不因某个中间高点就启动长任务。

文件：`tools/c_native_score_anchor.py`、`tests/test_c_native_score_anchor.py`、`tools/train_c_native_anchor_pair.py`、`tools/evaluate_c_native_anchor_pair.py`、`slurm_files/train_c_native_anchor_pair.slurm`。

## 执行结果

作业24641已完成，8个rank两组各200次成功更新、零跳步。最终锚定相对control为AP−0.046926/APs+0.035450，未升级全量训练。详见[完整结果](c_native_score_anchor_pair_results_24641_20261215.md)。
