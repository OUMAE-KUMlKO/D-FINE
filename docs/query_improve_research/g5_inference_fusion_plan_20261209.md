# G5推理融合验证计划（2026-12-09）

用户认可推理融合、减少中间张量和调度；本轮不压缩编码器，不改变300query、六层G5、33候选、64维证据、采样密度或检测监督，不训练、不暂存或commit。

## 概念与固定基线

- 保留核心链路：原边界logits＋证据残差→softmax→概率加权解码。`_distribution_geometry`返回的额外原始概率在`StripProbabilityHead`中被`_`接收，不等同于最终解码概率；本轮不以删除核心概率计算换速度。
- 权重：`output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth`中的`model`，AP30.5270041567。
- 基线：23911已验证的2px宽带、chunk128、共享证据、support/zero/scalar缓存、解码复用及固定几何缓存。完整描述为`output/g5_equivalent_speed_final_20261209/validated_inference_variant.json`。
- Conv/BN与可合并分支融合属于推理重参数化；小算子融合保持参数及层间依赖，改变GPU执行分组。均可能有浮点舍入差异，需精度验收。

## 实施与最小验证

用户后续明确执行顺序：①只省掉G5几何helper返回但未使用的概率；②简化推理中间流程，不做参数合并或编译；③最后分别验证卷积重参数化、小算子融合及组合。按阶段保存冻结源码与独立对照，不将所有变化一次混入。

- [x] 阶段1：`_distribution_geometry`增加默认保留概率的可选入口，仅被显式开启的G5推理调用跳过该返回值计算；其他调用者、训练和核心Integral softmax不变。先验证真实head逐项相同，再同机前后夹测；即使速度收益小，也报告事实，不预设可节省多少。
- [x] 阶段2：优先检查宽带中“完整候选网格→重新归约几何”的中间流程；保持相同坐标、边界mask及读取语义。若严格等价改写需要大幅改变结构，则只实施有证据的局部简化并说明限制，不重试已失败的源特征缓存或逐边分桶。
- [x] 独立可恢复context仅转换encoder已有`ConvNormLayer_fuse`与`VGGBlock`；不调用整网deploy，不影响decoder或G5缓存接口。测试非默认BN、分组/步长、输出误差及context恢复。
- [x] 将G5逐层门控、offset和评分的连续纯tensor计算提取为等价helper；默认路径保持原算式，推理context局部编译。保留后续softmax、概率解码与有效性处理。CPU覆盖默认分支、log-prior、非有限mask及梯度一致性；GPU检查编译实际执行与数值误差。
- [x] 冻结本轮源码，严格加载同一raw。分别测基线、卷积融合、局部编译、组合；只在兼容和数值检查通过后计时，不启用profiler，不更改FP32/TF32口径。
- [x] 同机4张固定真实图前后基线夹测，记录逐图与整体平均、P90；预热与编译不进入计时。单个完整8GPU节点、单GPU顺序推理，不指定或排除节点。
- [x] 若某配置收益超过0.5%，对最快合格配置做548图12项精度复验。报告完整差值；本轮采用严格精度门槛，任一AP/AP75/APs下降超过0.01点则不作为保留版本。
- [x] 保存实际结果与使用限制，明确是否达到40ms，不将不同节点或旧单图结果混算。

效率对比区分方法贡献与部署实现：论文方法对比使用统一后端/精度/尺寸/batch/计时范围，给各基线启用适用的同类部署优化；当前模型的逐项工程优化另做消融。不可将只优化当前模型、未优化baseline的差值全部归因于模型创新。

## 文件范围

- 新增推理context与局部测试：`tools/g5_conv_deploy_fusion.py`、`tests/test_g5_conv_deploy_fusion.py`、`tools/g5_local_tensor_fusion.py`、`tests/test_g5_local_tensor_fusion.py`。
- 必要的纯计算helper：`src/zoo/dfine/strip_probability_head.py`。
- 短验收入口与Slurm：`tools/evaluate_g5_inference_fusion.py`、`slurm_files/evaluate_g5_inference_fusion.slurm`。
- 本目录记录方案与结果；实验目录独立保存冻结源码、参数和输出，不覆盖此前归档。

完成记录：阶段1/2均逐项等价但未获得速度收益，关闭；阶段3经过独立进程复核后选择仅encoder卷积重参数化，50.048889→46.870110ms，降时6.351348%。23918完成548图AP验收，AP30.527025214，极小舍入差异已记录。小算子编译未表现出稳定附加收益，不保留。详见`g5_ordered_inference_results_20261209.md`。未达到40ms，本轮停止追加实验，无训练或commit。
