# 单层边界条件query内容重构：AP30.458版本

整理日期：2026-12-06。此版本对应单层内容重构的最佳EMA，不包含第二层内容重构。

## 权重及结果

- 权重：`/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth`。
- 必须使用`checkpoint['ema']['module']`，共1284个状态张量。该checkpoint的`model`是同轮raw，AP26.3730，不是30.458版本。
- 最佳轮次：原80轮训练后续训8轮，即completed_epochs=88、last_epoch=87。
- EMA：AP30.4580086744，AP50 50.9297397391，AP75 30.5609390021，APs21.1847107361。
- 配置：`configs/query_research/g5_c_single_content_ap3046.yml`。保留原epochs=80，满足原构建入口校验；验证checkpoint时显式指定expected-epochs=88。
- 权重、数据和原零更新初始化文件保留在外部实验目录，不纳入源码commit。

## 模型结构

1. encoder结束后执行一次C：原分类分数建立最多1200候选池，用stride8粗框边界证据重评分，选择300个普通query。原内容和参考框保持detach接口。
2. 原首层空间采样优化复用已选C证据，调整第一层cross-attention的stride8采样位置；stride16/32保持原采样。三尺度点数为[3,6,3]。
3. 首层原self-attention、cross-attention和Gate/FFN之后、本层pre-box及G5之前，执行显式内容重构。复用该层已经读取的三尺度加权图像内容u，以及同一次C输出的384维边界证据E。
4. query与E分别归一化并投影至32维，拼接后生成3×32的sigmoid通道门控。每个尺度的256维内容归一化、降至32维，经GELU和门控后投影回256维；三个尺度残差相加写回query。内容头共75,936参数，无新增图像采样。
5. 只直接更新普通300个query；DN前缀保持。六层原G5均保留、各自采样边界带，DDF关闭。

## 训练来源

先从骨干预训练/检测器零更新初始化完成80轮全模型训练，随后完整恢复raw、EMA和优化器等状态继续训练，最佳出现在第88轮。内容头接收原完整检测监督；仅原首层采样投影使用最终L1+GIoU梯度。续训阶段使用显式循环，不执行阶段内自动回载。

该结果与原保留模型raw AP30.3034的训练协议、权重组件不同，不能把差值直接归因为内容头。原始匹配协议80轮时，单层内容头EMA AP30.0833；无内容头对照EMA AP30.0570。

## 版本边界及复现

模型/训练实现取自最佳实验的冻结source，与起始HEAD相比只有三个src文件需要更新：boundary_sampling.py、boundary_score.py、dfine_decoder.py。单层内容头、训练/续训入口及梯度路由随此版本保存。两个局部测试的utils路径改为仓库自身文件，避免依赖历史output源码。

在已安装dfine环境、具有数据访问权的一个8GPU节点内执行：

```bash
python -m torch.distributed.run --nproc_per_node=8 \
  tools/train_query_boundary_content_full80.py \
  --config configs/query_research/g5_c_single_content_ap3046.yml \
  --initialization /cluster/home/zzy/D-FINE/output/g5_query_boundary_content_full80_20261202/initialization.pth \
  --checkpoint /cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth \
  --phase evaluate --component ema --expected-epochs 88 \
  --output-dir output/single_content_ap30458_validation.json
```

该入口严格加载EMA，验证548张图，并执行内容头ON/OFF对照。ON须精确复现原12项指标；OFF仅是同权重消融，不是独立训练基线。

## 本次归档验证

- 8项局部测试通过，覆盖内容重构、真实采样内容、EMA复制及续训状态。
- 作业23754正常完成，归档源码严格加载最佳EMA并验证548张图；12项指标最大复现偏差为0。
- 内容头ON AP30.4580086744，OFF AP29.6666851473，ON−OFF为+0.7913235272 AP；这是同权重消融，不是独立训练的结构收益。
- 完整结果：`output/g5_single_content_ap30458_validation_20261206/ema_content_onoff.json`。
- 本版本在独立分支`archive/g5-single-content-ap3046`提交，主工作区已有暂存内容保持。
