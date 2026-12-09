# 首层边界条件内容重构＋汇聚后内容残差：从头训练120轮

用户在确认30.575847为两轮微调后，授权从头训练。本次只启动这一组120轮长训练。

## 结构与初始化

- C只在encoder结束后筛选一次，最多1200个候选选300个普通query；保留原encoder内容/参考框detach接口。
- 保留首层空间采样优化及六层G5，DDF关闭。
- 首层Gate/FFN后、本层G5前，保留原75,936参数的边界条件内容头，增加短实验保留的45,312参数汇聚后内容残差头；只更新普通query，不直接改变DN入口。
- 新残差按原cross-attention权重在每尺度、每注意力头内汇聚已有采样内容，再结合当前query与C边界证据作中心化非线性变换。没有新增图像采样、没有第二层内容头、没有置信度门控。
- 初始化来自 `/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_full80_20261202/initialization.pth`：仅骨干来源于 `PPHGNetV2_B4_stage1.pth`，检测器零更新，seed0，1272项模型状态，无EMA/优化器历史。
- 旧内容头seed0、新残差头seed1重新初始化，两个输出投影均为零；最终1292项状态。**不加载30.458或30.575847的已训练检测器/内容头。**

## 训练协议

全检测器按原可训练范围联合训练，保留骨干原有stem/norm冻结设置，encoder BN按原完整训练策略更新并使用SyncBN。seed0，120轮，训练/验证总batch16/32，AMP初始scale256，梯度裁剪0.1。

AdamW主学习率2.5e-4、骨干1.25e-5，weight decay1.25e-4；warmup500步；沿用原MultiStepLR milestone500，故120轮内没有额外学习率衰减。第72轮关闭原强增强/多尺度，此节点不改变学习率。EMA decay0.9999、warmup1000。

沿用完整检测criterion、aux及DN监督。原首层采样投影仍仅接收最终加权L1+GIoU梯度，两个内容头和其他参数接收原完整损失。

显式按epoch0至119连续执行，**不调用旧fit的后期最佳状态自动回载**；最佳raw/EMA只保存、不回载。逐轮保留两类指标、更新/跳步计数和最新完整训练状态。

## 启动验证与记录

先进行CPU初始化/参数检查及局部测试，再在同一完整8GPU节点执行3步真实AMP/DDP预检：零初始化恒等、原图像采样复用、C一次、DN保持、两内容头获得最终定位梯度、原采样梯度路由、各训练参数族与DDP同步、EMA独立。预检状态丢弃，训练进程重新从零更新初始化构建。

预检通过后启动120轮；确认正式训练开始后不持续盯长任务。不指定或排除节点，不提交Git commit。

- 配置：`configs/query_research/g5_c_pooled_content_full120.yml`
- 入口：`tools/train_boundary_pooled_content_full120.py`
- Slurm：`slurm_files/run_boundary_pooled_content_full120.slurm`
- 实验目录：`output/g5_boundary_pooled_content_full120_20261206/`（指向共享盘同名目录）。
- 冻结基础源码来自 `output/g5_boundary_point_content_pair2_20261206/source/`，叠加本次入口、配置、测试及作业脚本；不混入工作区无关修改。

30.575847是成熟单层模型冻结后、仅训练新增头两轮的筛查结果，不能视作本次从头训练的预期收益。此单组长训练用于判断联合训练潜力；与历史结果比较时，需注明训练协议和自动回载行为的差别。

## 启动结果

2026-12-06提交作业 **23768**，单节点8GPU，正式120轮训练已开始，并确认至少3次成功更新；之后不持续监控长任务。

- CPU构建通过：1272项原始初始化逐项相等，总状态1292项；两个内容头输出为零；31,671,698个可训练参数均进入优化器且没有重复，优化器状态为空。
- 3项局部测试通过：独立初始化seed、采样final-only与两个内容头完整损失梯度并存、AP持续下降且跨第72轮时仍连续训练至120轮。
- 8个rank的三步真实AMP/DDP预检全部通过，零输出时预测精确恒等、两个内容头均有最终定位梯度、新头输入保持活梯度；DN/C次数/采样复用/梯度同步/EMA独立检查通过。峰值显存18.651 GiB。
- 预检与正式训练为两个独立进程，预检更新不进入正式训练。实际启动记录：`results/startup_updates.json`；初始化来源：`results/provenance.json`。
- 指标将写入 `results/metrics.jsonl`；`best_raw.pth`的`model`和`best_ema.pth`的`ema.module`分别对应各自最佳结果；完整最新训练状态写入 `results/last.pth`。

未执行Git commit。
