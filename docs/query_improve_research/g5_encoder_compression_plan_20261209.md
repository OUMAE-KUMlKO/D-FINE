# 共享G5边界编码器内部通道压缩（2026-12-09）

用户已认可压缩编码实验。沿用Stop That Shit轻量范围：只改共享证据编码器内部宽度，先做零适配速度/AP验证，不启动长训练、不提交。

## 固定条件与方案

- 基线：`output/g5_conv_deploy_validation_20261209/validated_inference_variant.json`，同一wide epoch1 raw的`model`；encoder卷积重参数化开启，概率省略/compact geometry/local compile关闭。
- 当前基线AP30.527025214 / AP75 30.554615387 / APs21.136511737。既有四图独立进程46.870110ms仅作历史记录，本轮重新同机对照。
- 首层G5 projection、depthwise、pointwise内部通道从64改为48或32；edge_fusion输入从7×64改为7×d，输出仍64。后五层共享同一64维门控前证据；各层query_projection、score_head及核心softmax/Integral不变。
- C只筛选一次、300query、六层G5、33候选、5点切向、7点候选法向、2px宽带和DDF关闭保持。此次不是C投影重建，不重复其失败路线。
- 初始化只用原权重选择通道，不用验证集排序：输入分数=projection行L2×depthwise通道L2×pointwise输入列L2；输出分数=pointwise输出行L2×edge_fusion对应通道跨法向/输出L2。各自top-k后恢复原索引顺序。64宽度对照精确复制原模块。
- 三类候选的共同部署设置相同，压缩属于模型计算量变化；通用重参数化不额外算作压缩收益。

## 执行

- [x] 用局部测试验证输入/输出宽度分离、原宽度等价、实际fallback、共享64维证据、通道列顺序和恢复。
- [x] 冻结源码/通道索引，先比较64复制对照与原模型逐项精确；48/32检查有限输出与全部六层共享接口，不要求压缩后输出精确一致。
- [x] 在一个完整8GPU节点内单GPU顺序运行，不指定/排除节点。每个配置独立进程，同四张原生验证图、640、batch1、FP32无TF32、前向＋GPU后处理、每图30预热＋3×50计时，前后基线夹测。
- [x] 对两种压缩宽度各做548图AP复评，记录AP/AP75/APs和完整12指标，不用短样本误差替代检测精度。没有训练时明确标为零适配。
- [x] 根据净速度收益与精度损失判断是否值得下一步短适配；本轮不自动启动长训练、不把零适配损失当作最终训练上限。

## 必要改动

`pred_strip_head.encode_distribution_candidates`及`g5_wide_band._encode_chunk`只将内部采样/编码宽度从固定输出宽度解耦；原64路径保留原数学运算。新增可恢复`G5EncoderCompression`及短验收入口/局部测试。仅替换首层三个模块，原权重与此前归档不覆盖。

完成：23921完成，64控制精确一致，48/32均完成548图AP。48无提速；32仅约0.72ms收益而损失0.237AP/0.312AP75，不保留，暂不追加适配训练。详见同目录`g5_encoder_compression_results_20261209.md`。
