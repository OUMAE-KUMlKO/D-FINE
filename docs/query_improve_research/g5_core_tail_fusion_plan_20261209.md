# 共享采样后G5完整计算段融合（2026-12-09）

用户要求换方法持续推进速度优化。此项与切向汇聚前移分别测试，不组合未经验证的结构变化，不启动训练。

## 范围与依据

此前只编译两个小helper没有稳定收益。本次覆盖每层共享证据取回后的完整计算段：query/box清理、256→64投影、通道门控、offset/edge拼接、73→64→1评分、logit残差、完整softmax/Integral、框解码、最终有效性和原框回退。

保留C一次、300query、全部六层G5、64维共享证据、原宽带采样与编码、DDF关闭和同一raw权重。不使用通道裁剪或切向前移。全部有效性语义保持；`input_valid.any()`及support/scale选择仍放在编译段之外，避免同时重写缓存接口。

基线同`g5_conv_deploy_validation_20261209`：现有缓存和encoder卷积部署融合开启，其他失败路线关闭。编译使用`torch.compile(fullgraph=True,dynamic=True)`默认模式；失败明确报错，不静默走eager再声称提速。编译一次不意味着只执行一个CUDA kernel。

## 接口及计数

可撤销runtime context先于fixed/shared/decode contexts安装，使既有外层head包装仍捕获正确结果字典。纯tensor段使用参数与F.linear，因此原query_projection/score_head module-forward和head distance2bbox包装确实不再调用。报告保留这些真实零计数，另列fused logical调用；每层每forward仍执行一次完整评分和解码，并复用其后解码结果。

训练、梯度、边界token请求等不支持条件走原实现并明确计入旁路；正式测速必须0旁路。原head及所有参数退出后恢复。

## 验证与判断

1. CPU eager公式对原head，覆盖正常、部分/全部无效、回退、六层共享和异常恢复。
2. 四张原生图对比原路径、eager段、compiled段的完整head返回及最终预测。共享采样证据必须精确相同，编译数值差异单列，不冒称bitexact。
3. 同一完整8GPU节点内单GPU顺序、独立进程基线→compiled→基线；同4图、640/batch1、FP32无TF32、30预热+3×50、前向+GPU后处理。编译准备不计入稳态延迟，首次编译成本另从作业时长说明。
4. 全548图评估AP/AP75/APs及完整12指标，再决定保留。只减少通用推理实现开销，不能据此新增论文模型创新点；正式跨模型速度对比仍需统一部署优化条件。
