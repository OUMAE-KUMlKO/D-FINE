# 两层query内容重构：关闭阶段内回载并续训

日期：2026-12-05。用户已授权修正反复回载问题并续训，不提交commit。

## 已确认的问题

23723在第87、102、117轮验证出现小幅回落时执行`stage2_ema_refresh`，完整恢复第72轮`best_stg1.pth`，随后AP分别降到29.2973、29.2816、29.2573。外层循环继续计数，因此完成120轮不代表模型连续保留了120轮更新。

最佳评估是外层第101轮：EMA AP30.3256969967、APs20.7876649365。对应`results/best_stg2.pth`与`results/evaluated/best.pth`的raw/EMA张量已逐项核对一致。完整checkpoint内部`last_epoch=85`，即保留到内部第86轮；EMA更新34744，优化器更新34731。

## 本次执行方案

- 从23723的`results/best_stg2.pth`恢复模型、EMA、优化器、AMP scaler和两个scheduler。训练仍使用raw模型，验证分别报告raw和EMA。
- 延续原120轮目标，内部第87至120轮连续训练，共34轮；同时记录源外层第101轮和续训轮数，不将此前已回载丢弃的计算算作连续模型进度。
- 使用显式续训循环，不调用含自动回载的原生`fit()`；AP下降只影响最佳checkpoint选择，不回载、不清空优化器、不刷新EMA。
- 数据采样及criterion的epoch使用内部连续索引86至119。源checkpoint没有RNG状态，seed0重建，不声称逐步复刻原作业未中断轨迹。
- 保持backbone LR1.25e-5、其余2.5e-4，以及原AdamW、warmup完成状态、EMA和第72轮后的弱增强。先只修正回载，不同时调整学习率或EMA公式。
- 保留C仅筛选一次、300个query、两层独立内容头、首层采样、六层G5、DDF关闭、原detach/DN接口和完整检测监督。首层采样投影仍只接收最终定位梯度。
- 每轮验证raw/EMA，保存可恢复的`last.pth`及改善时的`best_ema.pth`/`best_raw.pth`，最佳统计包含起点。

## 实施与最小验证

- [x] 新增`tools/continue_query_boundary_content_two_layer.py`及针对恢复计数、缺失状态、AP下降后继续训练的回归测试。
- [x] 4项局部测试、实际来源metadata检查及Slurm语法检查通过；冻结23723源码及新入口至独立实验目录。
- [x] 作业启动核验完整状态，并在548张验证图精确复现最佳EMA的12项指标，最大偏差0；随后开始续训。
- [x] 作业23752运行中，已观察到3次成功更新；首层采样梯度替换和两层内容重构均生效，DN直接前缀保持。

新目录：`output/g5_query_boundary_content_two_layer_norollback_continue120_20261205/`，链接至集群共享盘同名目录。最多一个完整8GPU节点，不指定或排除节点，不改历史冻结源码。

作业号：23752，提交脚本`slurm_files/run_query_boundary_content_two_layer_continue120.slurm`。单节点8卡续训已启动。恢复后optimizer更新计数34731、EMA更新34744、AMP scale512；三组学习率为`[1.25e-5, 2.5e-4, 2.5e-4]`。启动核验见新实验目录的`results/initial_validation.json`，实际更新见`results/second_startup_updates.json`及Slurm日志。
