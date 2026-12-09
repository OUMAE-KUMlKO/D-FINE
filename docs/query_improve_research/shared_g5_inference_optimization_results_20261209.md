# 共享G5归档及等价推理优化结果（2026-12-09）

最终保留：**原chunk32＋支持点缓存＋zero_loss结果缓存，FP32 57.3390 ms / 17.4401 FPS；548图的12项COCO指标与原归档完全一致，AP30.3292029。** 相对本轮较快的原路径对照，延迟降低13.1620%、FPS提高15.1570%。没有训练、没有修改模型权重或结构、没有commit。

## 先完成归档

原66.3048 ms模型已独立归档至`/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/`。23853使用归档源码、配置、标注与EMA完整复评，12指标最大误差0。归档包含所选完整checkpoint、初始化、120轮轨迹、源码及测速记录；图像与Python/CUDA环境作为外部运行条件。

[归档说明与调用方法](shared_g5_ap303292_archive_20261209.md)。后续优化在独立output副本进行，原归档不覆盖。

## 实际优化内容

1. 六层G5的几何与解码共调用12次相同的weighting_function。现在在单次模型前向内复用原算法生成的支持点，正常输入只计算1次、命中11次。原decoder自己的支持点生成保持原路径。
2. 每个head的zero_loss原本遍历15个参数执行占位零计算。现在保存原函数结果，参数identity/版本改变时重新计算；不直接替换为常量0，保留NaN/Inf行为。固定权重的331次前向中，六层合计仅计算6次、命中1980次。
3. 真实reg_scale参数为int64，原代码每次转FP32产生新张量。仅在推理head入口按原参数来源/版本缓存同样的转换，传入distribution副本，未改权重dtype或原字典。没有版本信息的原生inference tensor继续绕过缓存。

C、首层采样与内容重构、300 query、六层G5、33候选、5×7采样带、64维证据、当前框offset及全部有效性处理保持。共享图像证据仍只在首层计算，支持点缓存属于另一个固定计算复用。未扩展到低精度或改训练路径。

## 同机实测：作业23859

同一RTX3090（gpu2，设备0），batch1、640×640、FP32、输入驻留GPU、完整前向＋原生GPU后处理。每case独立进程，预热30次、3轮×100次；不含读图、CPU预处理和传输。TF32关闭，PyTorch2.1.2/CUDA12.1/cuDNN8902，CPU线程4，无compile/fusion/TensorRT。

| 配置 | 平均延迟 ms | FPS | 峰值显存 GiB | 三轮均值 ms |
|---|---:|---:|---:|---|
| 原路径（开始） | 67.7324 | 14.7640 | 0.3299 | 68.9600, 67.0174, 67.2198 |
| 仅支持点缓存 | 59.1747 | 16.8991 | 0.3299 | 59.0844, 59.1522, 59.2876 |
| 仅zero_loss缓存 | 64.9360 | 15.3998 | 0.3299 | 64.9433, 64.9511, 64.9134 |
| 两项组合，chunk32（保留） | 57.3390 | 17.4401 | 0.3299 | 57.3202, 57.3391, 57.3577 |
| 两项组合，chunk300 | 57.2790 | 17.4584 | 1.2434 | 57.3744, 57.1186, 57.3439 |
| 原路径（末尾） | 66.0299 | 15.1447 | 0.3299 | 66.0422, 66.0370, 66.0104 |

前后原路径均值为67.7324和66.0299ms，相差约2.51%；收益保守使用较快的66.0299ms计算，不借用较慢的起点放大收益。保留组合的三轮均值极差仅0.0653%。

自动按最小均值选出的both300为57.2790ms，且完整评估通过，但它只比both32快0.0600ms，处于轮间波动范围内，峰值显存却增加约0.9135GiB。因此另用23860对both32完成全量复评，最终保留原chunk32组合；自动选择的原始selected.json仍保留，最终选择另存retained.json。

## 精度与状态验收

- 18项局部测试通过：正常/无效/NaN/Inf/空query、int64 scale、参数变化、inference无版本回退、上下文恢复及选择规则。
- 四张真实图：chunk32的support、zero、both对照中，六层head完整返回与最终输出均逐项一致（NaN按相同位置比较）；参数/buffer对象和版本保持、所有临时补丁恢复。
- 23859 both300评估最大归一化差9.9400e-7，即0.0000994 AP点；AP差−0.00000613点。差值已如实保存。
- **23860保留both32：548图、8GPU、val总batch32，12指标最大绝对差0；所有rank参数/buffer状态保持，临时补丁恢复。**

| 指标 | 原归档 | 保留both32 | 差值 |
|---|---:|---:|---:|
| AP | 30.3292029 | 30.3292029 | 0 |
| AP50 | 50.8870471 | 50.8870471 | 0 |
| AP75 | 30.3678039 | 30.3678039 | 0 |
| APs | 21.0637730 | 21.0637730 | 0 |

## 阶段诊断与未保留尝试

- 23854短profiling：5次前向共22905次CUDA kernel启动；G5 support共60次、zero_loss共30次，确认小算子重复开销。带profiler的时间不作为正式速度，也不将嵌套inclusive时间相加。
- chunk32/64/128/300分别66.5594/65.7692/65.8161/65.4151ms；4图误差在既定舍入范围内，但单纯增加chunk收益只有约1.72%。
- 首轮23855支持点缓存全部绕过，原因是int64 scale转FP32产生无版本inference临时张量；该轮没有提速，zero组亦有明显轮间变化。保留该轮原始源码与结果，不拿它作为最终性能依据。修正追踪来源参数后，23859明确验证实际命中，并补充末尾原路径对照。
- 不采用大chunk作为最终版本，也未开展低精度或新训练。本次结果不代表经过TensorRT等部署优化的极限速度。

## 保留版本与复现

- 最终配置：`/cluster/home/zzy/D-FINE/output/g5_shared_inference_fastpath_retry_20261209/stage2/retained.json`。
- 模型spec：`/cluster/home/zzy/D-FINE/output/g5_shared_inference_fastpath_retry_20261209/model_spec.json`，固定读取归档`training/best_ema.pth`中的`ema.module`。
- 冻结运行源码：`/cluster/home/zzy/D-FINE/output/g5_shared_inference_fastpath_retry_20261209/source/`。原model src未改，新增缓存context及验证入口。
- 精度：`stage2/evaluation_both_32.json`；速度及轮间样本：`stage2/both_32.json`；全部对照：`stage2/stage2_summary.json`；自动最小均值选择：`stage2/selected.json`。

复测保留配置（在GPU节点使用新的输出文件）：

```bash
/home/zzy/.conda/envs/dfine/bin/python -B \
  /cluster/home/zzy/D-FINE/output/g5_shared_inference_fastpath_retry_20261209/source/tools/validate_shared_g5_fastpath.py \
  --phase benchmark --mode both --chunk-size 32 \
  --model-spec /cluster/home/zzy/D-FINE/output/g5_shared_inference_fastpath_retry_20261209/model_spec.json \
  --output /tmp/shared-g5-both32-new-benchmark.json
```

集成到推理循环时，先正常加载模型并移到设备、调用eval；保持两个上下文覆盖完整推理循环，让zero缓存跨图复用。支持点和输入转换缓存仍每次前向清空，避免跨图陈旧数据：

```python
with G5CacheDiagnostic(model, "shared_evidence"), \
     SharedG5InferenceFastpath(model, cache_support=True, cache_zero=True), \
     torch.inference_mode():
    for images in inputs:
        outputs = model(images)
```

缓存上下文仅用于推理，参数变化须采用PyTorch可追踪版本的正常操作；不支持绕过版本计数的`.data`写入。所有模型权重和原66.30ms归档保持不变。
