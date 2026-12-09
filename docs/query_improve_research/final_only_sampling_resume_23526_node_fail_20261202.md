# 23526节点故障与恢复

2026-12-02，用户要求排查并重新开始任务。

## 已确认原因

Slurm记录：23526为 `NODE_FAIL`，运行48分50秒，分配节点gpu3；并非36小时超时。stderr没有Python traceback、CUDA OOM或训练数值错误，仅有原DDP find_unused_parameters提示。只能确定调度层记录节点故障，现有日志不足以进一步归因为具体硬件/网络问题。

状态文件和metrics.jsonl仅记录到第82轮，stdout末尾停留在第83轮raw评估。但进一步实际加载 `output/g5_final_only_sampling_same_lr_continue40_20261201/results/last.pth` 成功，元数据、raw/EMA指标及优化计数均对应**第83轮**：last_epoch82、continued_epochs3、续训1212次成功更新/0跳步、optimizer33522步、EMA33532次。保存顺序为last/best在前、日志/status在后，故恢复依据为完整检查点，不能仅按滞后的状态文件判断。

## 恢复范围

- 从第83轮完整模型、EMA、optimizer、scaler、scheduler和warmup状态恢复，从第84轮继续至第120轮；剩余37轮，不重新追加40轮。
- 保持backbone LR1.25e-5、其他参数2.5e-4；模型结构、采样梯度规则、batch及增强不变。不加载低学习率23493的更新。
- 不针对本次节点故障修改模型/数值实现或减小batch；不指定/排除节点。
- 原训练入口只能从80轮起跑，需要最小扩展以接受该续训任务的中间完整检查点，继承1212次已完成更新、0次续训跳步以及历史raw/EMA最佳权重。
- 重启前加载检查点验证完整性；启动时复现第83轮raw/EMA全部12项指标，再检查前三次实际更新。
- 原checkpoint没有保存RNG，仍按seed0重建数据随机流，不声称与不中断训练逐bit相同。原日志/权重保留，新目录记录恢复来源。
- 确认正常启动后停止盯守；未commit。

## 重提交记录

- 新作业 **23568**，目录 `output/g5_final_only_sampling_same_lr_resume_20261202/`；当前Slurm为 **PENDING / Resources**，等待空闲8GPU节点，尚未开始GPU恢复检查。
- 7项局部测试通过，Python编译和Slurm语法检查通过；按原入口构建后再加载状态的顺序完成CPU模型/optimizer/scheduler/warmup恢复，实际LR仍为 `[1.25e-5, 2.5e-4, 2.5e-4]`。
- 两个历史最佳文件均可加载，保存指标与last.pth中的历史最佳一致：EMA AP30.1778819，raw AP27.9407718。
- 启动后自动比较第83轮raw/EMA的全部12项指标，前三次更新验证梯度路由；未通过会停止并记录failure.json。本次不因等待资源长期盯守，不声明尚未执行的GPU验证已通过。
