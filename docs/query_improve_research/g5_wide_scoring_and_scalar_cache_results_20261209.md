# 宽带G5评分开销与固定尺度检查复用（2026-12-09）

## 当前评分结构与分项诊断

读取保留的宽带第一轮raw：`output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth`中的`model`，AP30.527004 / AP75 30.554617 / APs21.136507。2px宽带、128query分块、六层共享门控前证据、support/zero推理缓存、300query及DDF关闭保持。

实际评分器为**73→64→1**，包含64维证据、8维边方向、1维偏移；`use_log_prior=False`。23901因诊断入口误用类默认参数对应的74维断言而停止，没有计时或训练。修改诊断断言后，23902在独立目录完成。

23902使用4张等距原生验证图（索引0/182/364/547），每图20次预分配CUDA event计时，并单独做2次profiler前向。最终框、分类分数、共享证据均精确一致，参数及方法恢复、六层共享调用计数通过。2项计时汇总单元测试通过。

以下是四图各自汇总六层后取中位数的诊断值，**不是正式无hook速度，也不是直接可节省的时间**：

| 范围 | event时间/ms | profiler设备活动时间/ms |
|---|---:|---:|
| 六层评分MLP | 1.611 | 1.548 |
| 六层query投影 | 0.338 | 0.039 |
| 六层分布几何 | 6.179 | 0.520 |
| 首层证据编码 | 5.938 | 4.099 |
| 六层Integral解码 | 0.447 | 0.021 |
| 六层框解码 | 2.424 | 0.191 |
| 六层完整head | 28.311 | — |

首层证据编码包含条带卷积和法向融合，不能再叠加这些子项。未分类head时间还含门控、拼接、有效性判断、同步和启动间隙，不能全部归因于门控。非评分区间的profiler设备记录包含Memcpy/Memset，不全部是计算kernel。

短裸跑5次与插桩20次的整模型中位时间分别84.18/68.01ms，顺序漂移明显；不用这组数计算正式速度收益或替代既有51.35ms。评分MLP的独立设备活动时间也只有约1.55ms，因此没有依据为32维评分器承担表达能力下降和训练成本。本轮**未实现、未训练32维评分头**。

## 固定尺度参数的重复检查

每层`_distribution_geometry`均对固定up/reg_scale执行3次GPU标量转Python值的有效性判断。profiler确认六层共18次`aten::_local_scalar_dense`及18次对应stream同步；完整head共24次标量读取，另外6次来自动态`input_valid.any()`，仍保留。

新的独立缓存只复用固定尺度检查的bool结果：原判断表达式及短路顺序完整保留；每层logits/refs有效性、候选位置、门控、评分和解码不变。缓存按实际输入存储、形状、步幅、dtype和版本识别，并保留输入引用；每个forward和异常结束清空，训练/grad开启及无版本tensor回退。

代码：`src/zoo/dfine/pred_strip_head.py`仅提取无状态helper；`tools/g5_scalar_validation_cache.py`实现推理context。8项局部测试及原几何7项回归通过，包括真实几何输出、wide/shared/supportzero组合、整数scale转换、NaN/Inf/空值/零/负值、版本变化及异常恢复。

## 23903验收结果

四图最终boxes、logits及共享门控前证据逐项精确相同，状态和方法恢复通过。profiler确认每前向geometry的标量读取与stream同步都由18次降为3次。

RTX3090（本次分配到gpu10），640、batch1、FP32无TF32，固定第一张原生验证图常驻GPU，真实原图尺寸参与原生GPU后处理。正式计时不启用profiler或模块计时hook；每case预热30次＋3×100次，前向＋GPU后处理：

| 路径 | 均值/ms | 中位数/ms | 三轮均值/ms |
|---|---:|---:|---|
| 原宽带，开始 | 65.486810 | 64.762493 | 65.343088 / 65.704735 / 65.412607 |
| 固定尺度检查复用 | 64.141159 | 63.484159 | 64.031273 / 64.358297 / 64.033908 |
| 原宽带，末尾 | 65.358503 | 64.668880 | 65.350085 / 65.587053 / 65.138372 |

以较快原路径为基准，减少1.217344ms，降时**1.862564%**；这是小幅等价提速，不称为显著结构收益。前后原路径差约0.20%。本次节点和实图输入与23891的gpu2固定随机输入不同，不能把64.14ms与该次51.35ms跨作业直接比较，更不能据此推断优化后反而变慢。

超过0.5%门槛后完成548图验证（batch4）：**12指标与保留raw精确相同，最大差0**。AP30.527004 / AP75 30.554617 / APs21.136507。137个验证forward共822次helper调用、137次构建、685次命中、0旁路。没有训练或新权重。

保留为推理选项；原64维评分、六层G5和所有模型参数保持。实际安装顺序如下，先按候选记录加载原raw权重，并设置既有FP32数值后端：

```python
model.eval().float().requires_grad_(False)
with WideBandEvidence(model, 2., wide_chunk_size=128, collect_stats=False), \
     G5CacheDiagnostic(model, 'shared_evidence'), \
     SharedG5InferenceFastpath(model, cache_support=True, cache_zero=True), \
     G5ScalarValidationCache(model), torch.inference_mode():
    predictions = model(images)
```

独立候选描述：`output/g5_scalar_validation_cache_20261209/validated_inference_variant.json`；同目录`evaluate.json`包含逐图精确性、同步计数、完整时延样本和全部精度指标。23903正常结束（2分05秒），无遗留训练任务。

诊断结果：`output/g5_wide_scoring_profile_20261209_retry1/profile.json`。缓存验收目录：`output/g5_scalar_validation_cache_20261209/`。冻结的原验收目录及保留权重未覆盖，旧暂存状态保留，本轮未commit。
