# G5共享证据短程配对适配计划

**目标：** 在同一30.458 EMA初始化上，验证共享首层门控前G5证据的0.473289 AP直接替换损失能否通过短程适配缩小。

**授权和范围：** 用户已同意继续短程配对适配；不扩展为长训练，不commit，保留全部工作区改动。使用独立冻结实验目录，最多一个完整8GPU节点，不指定/排除节点。

## 模型及对照

- 来源：`output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth`，`ema.module`，epoch87/completed88，1284项。
- 源码：`output/g5_cache_diagnostic_20261208/source`；配置`configs/query_research/g5_c_single_content_ap3046.yml`。
- control：原六层G5，各自采样及编码。
- shared：首次G5生成网格及门控前证据，后五层复用；各层仍有自己的query门控、当前框相对offset、评分和边界logit修正。
- 300 query、六层decoder、C一次、首层空间采样与75936参数内容头、DDF关闭及原detach/DN规则不变。

## 训练协议

- 各3个epoch、seed0；单个dataloader逐batch依次喂给两组，恢复相同CPU/CUDA RNG，使数据、增强和DN随机轨迹一致。
- 总batch16，8GPU每卡2图，404次更新/epoch，1212次尝试/组；使用原后期640增强，data_epoch88..90。
- 两组均训练六层decoder层、LQE、query_pos_head、pre_bbox_head、dec_bbox_head、dec_score_head及实际使用的G5参数。
- decoder中的enc_output/enc_score_head/enc_bbox_head/input_proj、骨干、encoder、C证据头、首层采样头、既有内容头和DN嵌入冻结；所有BN统计冻结。shared额外冻结未使用的后五层projection/strip_encoder/edge_fusion。
- AdamW全新状态，decoder LR1e-5，G5 LR1e-4；分别clip0.1；沿用原betas及weight_decay，decoder norm/bn保持零衰减。AMP初始scale256；两组共同更新/跳步，禁止一组更新另一组跳过。
- 使用原完整criterion及aux/DN监督，不新增损失。原首层采样头冻结，因此无新的采样梯度路由。
- 不使用新的EMA；每轮完整548图FP32验证raw，每轮保存完整model、optimizer和scaler，可回溯。
- 3轮用于判断既有证据与各层读出的适配响应，并与原模型同期适配比较；不用于判断全量训练上限。

## 实现及验证

- [x] 扩展`tools/g5_cache_diagnostic.py`支持可微编码检查点：关闭跨整层G5的旧checkpoint，改在采样带编码内部checkpoint，避免反向重算时读取已清理的前向缓存；两组一致处理。
- [x] 局部测试验证共享证据未detach，后层损失可训练首层证据编码器；检查checkpoint开关前向和梯度一致、连续batch及DN前缀。新旧相关13项测试通过。
- [x] 新建`tools/train_g5_cache_adaptation_pair.py`及4项局部协议测试、Slurm入口；保存训练范围及冻结参数核验。
- [x] 23825的GPU预检通过：8rank两组各2次成功更新，梯度有效、冻结状态不变，峰值显存4.07 GiB；预检更新丢弃后重新初始化。
- [x] 重试作业23828初始化验证通过：control AP30.4580081229，shared AP29.9847220837；12项指标最大偏差分别0.0000036023、0.0000051975个百分点，低于调整后的0.0001个百分点容差。
- [x] 23828正常完成3轮，各1212成功更新、零跳步。两组最佳均第2轮：control30.455883、shared30.347092；第3轮均回落。详见`g5_cache_adaptation_pair_results_23828_20261208.md`。未扩展训练。

## 判断标准

重点看shared相对control的差距是否从初始−0.4733 AP缩小，以及是否接近/达到原30.458模型；仅shared自身上涨不足以证明恢复。精度恢复后才有理由保留共享候选。若明显落后，保留原模型，不能用3轮结果排除从头训练潜力。

## 初始化复现容差调整

23825正式训练在初始control验证处停止，未执行正式更新：最大指标偏差为3.602259693313847e-8（指标0..1尺度），即0.000003603个百分点，超过原1e-8阈值。权重严格逐项加载且真实GPU梯度预检通过，未观察到实质精度改变。将复现容差设为1e-6（0.0001个百分点），记录实际12项指标及偏差，不再要求bitwise指标一致。未定位该微小浮点偏差的底层来源，未改模型和训练协议。

初次失败目录保留，新建`output/g5_cache_adaptation_pair3_retry_20261208`，复用已通过的preflight证据，重新从原EMA启动正式训练。

重试作业：23828。两组decoder训练参数均8,045,086；control G5训练427,590参数，shared G5训练177,670参数。差异249,920参数对应未使用的后五层证据编码器。正式训练各1212次尝试，持续跟踪至3轮完成。
