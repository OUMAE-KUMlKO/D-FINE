# 首层采样与V256：各续训40轮

日期：2026-11-26。用户明确授权两组都续训，**先首层采样，后V256**。承接[80轮结果](sampling_v256_full80_results_22951_20261126.md)与[raw/EMA分析](sampling_v256_raw_ema_results_23080_20261126.md)。

## 目的与唯一训练调整

保持模型和损失不变，从各自第80轮完整状态再训练40轮，检验较小学习率收尾能否提高EMA成绩、缩小raw与EMA的性能差距，并保持新增模块的贡献。

两组统一将学习率降为原来的1/10：backbone由`1.25e-5`降为`1.25e-6`，其他参数由`2.5e-4`降为`2.5e-5`，新增40轮保持固定。AdamW动量、weight decay、AMP scaler、EMA及更新计数均继承；EMA维持0.9999/warmups1000，不重新初始化，不重新warmup。

## 恢复来源与核对

训练根目录：`output/g5_sampling_v256_full80_20261125_r1/`。

| 项目 | 首层采样 | V256 |
|---|---:|---:|
| 完整恢复文件 | `sampling/results/best_stg2.pth` | `v256/results/best_stg2.pth` |
| last_epoch | 79 | 79 |
| raw与EMA的状态张量数，各 | 1272 | 1278 |
| optimizer状态条数 | 668 | 674 |
| optimizer既有step | 32308 | 32309 |
| EMA既有updates | 32320 | 32320 |
| AMP scale | 512 | 512 |
| AMP growth tracker | 60 | 244 |

两组raw及EMA所有张量均与各自`results/evaluated/last.pth`严格相等。恢复文件还包括optimizer、scaler、lr_scheduler、lr_warmup_scheduler。scheduler已有`last_epoch=79`、milestones=[500]，warmup已有last_step32320/duration500。学习率必须在恢复后缩放，避免被旧状态覆盖，同时同步scheduler与warmup的LR元数据。

原checkpoint没有保存RNG，数据随机流以seed0重建；这是恢复完整优化状态后的续训，不声称逐位等价于不中断的120轮训练。

## 保留的协议

- G5六层、300 query、DDF关闭，C候选池1200及筛选方式不变。
- sampling仍只改变首层stride8采样位置，最大单轴2输入像素，无内容头。
- V256为原版自由注意力质量的256维V重构，不改成固定质量版本。
- 所有原可训练参数继续训练，保持原backbone冻结规则、SyncBN及训练时BN行为。
- 训练总batch16、验证32，单节点8GPU；相同训练/验证集。
- 从绝对epoch80训练到119，完成第81–120轮；stop_epoch72不变，继续640尺寸的后期增强，不重启强增强/多尺度。
- 沿用原train_one_epoch、AMP、FP32 criterion输入、梯度裁剪0.1，EMA按原生每次尝试更新。
- 取消stage2遇到非最佳就回载best_stg1的行为，防止追加轮数中训练状态倒退。没有其他模型或损失修改。

## 实施与验证

- [x] `tools/continue_query_full80.py`：严格恢复完整状态，恢复后降LR，明确40轮循环，逐轮raw/EMA评估与完整checkpoint保存。
- [x] `tests/test_continue_query_full80.py`：验证LR修改不重置优化状态、缺失恢复状态拒绝、40轮边界、双组件评估和保存、不发生回退。
- [x] 冻结原80轮`src/tools`与两个配置，只加入续训入口及已验证的V256 raw评估支持。
- [ ] GPU正式更新前，raw/EMA各评估完整验证集，复现作业23080的12项ON指标，容差1e-5；记录初始化检查与恢复计数。
- [x] 提交两个8卡作业，V256以`afterok`依赖采样，保证先后顺序与最大并发8卡，不指定或排除节点。
- [x] 确认首个任务初始指标复现通过并进入训练循环。

第一组若失败，第二组保持依赖等待；修复后再处理依赖，不静默转成并行训练。

## 记录与评价

每轮记录EMA及raw的AP/AP50/AP75/APs和全部12项指标、实际更新/AMP跳步、LR、EMA计数、追加轮数与累计轮数。每轮保存完整`results/last.pth`；`best.pth`按本次40轮中的EMA AP选择，同时保留第80轮参考指标用于判断是否真正提升。

第120轮后自动执行各自EMA和raw ON/OFF，继续检查筛选不变。sampling工具同时提供三阶段几何，V256保留注意力统计。本轮不增加C训练对照。

预定结果目录：`output/g5_sampling_v256_continue40_20261126/`。模型原权重和历史结果不覆盖，本轮不commit。

## 提交记录

| 模型 | 作业 | 顺序 |
|---|---:|---|
| 首层采样 | 23091 | 先运行 |
| V256 | 23092 | `afterok:23091`，采样成功结束后运行 |

4项续训局部测试、两份真实配置/恢复checkpoint/指标参照校验均通过，作业脚本通过`bash -n`。两组均为单节点8GPU，没有节点指定或排除。

## 2026-11-27 启动修复

原23091在首次更新前因raw评估参数标志与参考不一致而停止，23092失效依赖已取消。最小修复评估期间的requires_grad标志并恢复原训练标志，容差/模型/训练协议均不变。新作业：**23101采样→23102 V256**，`afterok:23101`。结果目录改为`output/g5_sampling_v256_continue40_20261127_r1/`，旧目录保留。详见[问题证据与修复](sampling_v256_continue40_startup_fix_20261127.md)。

23101重启检查通过：raw/EMA各12项最大差均0，已经进入第81轮训练；23102按依赖等待。

## 2026-11-28 阶段结果

采样23101由用户停止，保存25轮续训（累计105轮），最佳第84轮AP30.216062；V25623102本次分析读取到39轮续训（累计119轮），最佳第88轮AP30.265140，仍在执行末轮。两组后期均退化，本次没有重启采样或新增任务。详见[阶段结果与分析](sampling_v256_continue40_results_20261128.md)。
