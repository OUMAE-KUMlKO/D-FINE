# G5剩余开销、重复解码与固定几何复用（2026-12-09）

固定权重仍为`output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth`的`model`，AP30.527004。基线包含2px宽带、128query分块、shared_evidence、support/zero及已验证的scalar-valid缓存。300query、六层G5、73→64→1评分器与DDF关闭保持；本轮没有训练。

## 23907：此前未归因的开销在哪里

将冻结head原语句临时标记为22个阶段，去除标记后的AST与原函数一致；两张原生验证图的预测、共享证据精确相同，方法恢复通过。另记录全网父子范围，按同次样本扣除嵌套C/G5，不把父子时间相加。

图547的插桩统计如下；这些值用于定位，不能直接预测正式无hook速度。

| 六层合计阶段 | CUDA event/ms | 设备活动/ms |
|---|---:|---:|
| 宽带证据编码（仅首层实际计算） | 6.764 | 4.866 |
| 分布几何 | 5.360 | 0.452 |
| 框解码 | 2.451 | 0.210 |
| 输入有效性 | 1.587 | 0.175 |
| 评分MLP | 1.581 | 1.603 |
| 边几何及offset | 1.460 | 0.108 |
| 最终mask/结果 | 1.128 | 0.097 |

此前未分类部分分散在有效性、offset、mask、query/box/source清理、gate/concat和zero缓存参数检查。图547的相应部分约11.846ms event / 2.022ms设备活动，其中还包括2.505ms head外层与阶段标记间隙；不是一个隐藏的大矩阵算子，也不能把event与设备活动的差值全部称作CPU计算。

该图非重叠全网event范围占比：backbone16.77%、encoder13.89%、C2.06%、G5 43.19%、decoder剔除C/G5后23.94%。设备活动占比分别约26.10%、17.71%、1.81%、40.58%、13.81%。G5在此次分组中最大，C很小；同时原decoder、骨干、encoder也是整体延迟的一部分。

几何约352次计算kernel提交/forward，框解码约174次；后者加Integral的设备活动仅约0.234ms。这个差异支持验证减少重复的小算子流程，不能直接换算为可节省的毫秒数。

计时限制：图0裸计时前后漂移+24.57%；图547裸64.114→63.964ms（−0.234%），但插桩比裸中点慢约8.86%。故正式优化验证使用**另一个新进程且完全不启用profiler**。原report中`kernel`字段包含Memcpy/Memset；独立派生摘要区分全部设备活动与纯计算kernel，原始数据及冻结源码不覆盖。

结果：`output/g5_remaining_work_20261209/profile.json`及`device_activity_summary.json`。23907正常结束，50秒。

## 23908：复用G5已解码的框

G5内部为有效性检查解码一次，LayerStripHeads随后返回校正logits，decoder又对相同分布解码一次。新增独立`G5DecodeReuse`推理context，仅在已识别的eval/no-grad、FP32、无DN、非deploy路径复用前一结果。保留进入G5前的粗框解码和head内部有效性解码；有效行使用head结果，无效行使用已有coarse框，防止非有限zero_loss污染回退。

Integral的内部deferred值仅由紧邻且身份匹配的decoder解码消费；不匹配时计算原Integral与原解码，不将框伪装为distance。训练、梯度、DN、AMP和deploy走原路径。7项真实六层CPU测试通过，覆盖mixed/all-invalid、非有限回退、逐层框/分布、训练梯度及aux/DN、旁路和异常恢复。

GPU四图逐项精确：六层head完整返回、12个native pre/post框、几何证据及最终预测。每层每前向保留1次pre解码和1次head解码，跳过1次post解码。

RTX3090/gpu12、第一张真实验证图、640、batch1、FP32无TF32，30预热＋3×100，前向＋原生GPU后处理：

| 路径 | 均值/ms |
|---|---:|
| 基线，开始 | 51.222231 |
| 解码复用 | 49.902978 |
| 基线，末尾 | 52.246204 |

以较快基线计算，减少1.319253ms，降时**2.575548%**。基线已经包含上轮固定尺度检查复用；不能与另一节点的旧绝对耗时混算累计收益。

548图12项指标与保留raw精确相同，最大差0：AP30.527004 / AP75 30.554617 / APs21.136507。137个验证forward中，每层均保留137次pre及137次head解码，跳过137次post，0旁路。权重和方法恢复通过，保留为等价推理选项。结果：`output/g5_decode_reuse_20261209/evaluate.json`。

## 23910：共享固定候选坐标

几何原来逐层重算由相同`ref_points_initial`生成的raw候选坐标，当前decoder更新的是另一变量`ref_points_detach`。本次仅共享raw坐标和refs有效性；每层logits有限性、最终mask、probabilities及原三元组输出保持。不能共享首层已经mask后的坐标，否则首层无效、后层恢复有效时会出错。

`pred_strip_head.py`提取原算式为`_reference_valid`和`_candidate_positions`，`G5FixedGeometryCache`在每个forward内缓存。普通张量按来源、布局及版本识别；默认对无版本inference引用旁路，只在本冻结模型明确不可变的来源路径中显式启用。该选项不适用于任意修改参考框的第三方decoder；训练、梯度、DN和未知来源仍走原路。

10项局部测试通过，加上scalar与decode测试共25项。GPU四图的六层几何三元组、head返回、12个native框、共享证据及最终预测逐项精确。548图12项指标再次精确复现；137个forward中，两个几何helper各调用822次、实际构建137次、命中685次、0旁路。权重和方法恢复通过。

单项夹测在RTX3090/gpu17，基线已含scalar与decode复用：50.400191→48.912340→50.309035ms，以较快基线计降时2.776231%。该值与23908来自不同作业，不能将百分比相加。结果：`output/g5_fixed_geometry_cache_20261209/evaluate.json`。

## 23911：组合后的同机总对比

复用23910冻结源码，新进程全程不启用profiler。相同RTX3090/gpu17、FP32无TF32、首张真实验证图、GPU驻留640×640、batch1；每组预热30次、3×100次计时。范围为前向＋原生GPU后处理，不含读取、解码、CPU预处理和H2D。两种基线均前后夹测，取其中较快者作保守参考。

| 路径 | 前向＋GPU后处理/ms |
|---|---:|
| 宽带原路径，开始（不含scalar缓存） | 51.841956 |
| 上轮scalar缓存，开始 | 51.414279 |
| scalar＋解码复用＋固定几何缓存 | **48.585155** |
| 上轮scalar缓存，末尾 | 52.532094 |
| 宽带原路径，末尾 | 53.231776 |

- 相对宽带原路径：减少3.256801ms，耗时降低**6.282173%**，约19.29→20.58FPS。
- 相对本轮开始已有的scalar缓存：减少2.829124ms，耗时进一步降低**5.502604%**。
- 这是单图重复计时的同机比较，不能把48.59ms直接与旧的66.30ms或其他节点、多图口径相减。前后基线存在漂移，以上均使用较快基线；尚未做多节点统计。
- 所有case输出有限、300query、调用计数及状态恢复检查通过。23907、23908、23910、23911均COMPLETED、ExitCode0:0。

精度仍为选定raw权重的AP **30.527004** / AP50 **51.069757** / AP75 **30.554617** / APs **21.136507**，全部12项指标最大差为0。本轮没有改变模型参数或训练。正式测速：`output/g5_equivalent_speed_final_20261209/benchmark.json`。

## 复现入口与结论

组合描述文件：`output/g5_equivalent_speed_final_20261209/validated_inference_variant.json`。其中固定权重、`model`组件、源码、runtime、全部指标及验证结果路径；原候选描述未覆盖。冻结模型源码为`output/g5_fixed_geometry_cache_20261209/source/`；总测速入口和启动命令保存在最终目录的`benchmark.py`及`run.slurm`。

仅加载权重不会自动开启这些推理选项。在描述文件指定源码中完成严格加载后，按以下顺序安装context（实际完整入口见上述脚本）：

```python
model.eval().float().requires_grad_(False)
with (
    WideBandEvidence(model, 2., wide_chunk_size=128, collect_stats=False),
    G5CacheDiagnostic(model, 'shared_evidence'),
    SharedG5InferenceFastpath(model, cache_support=True, cache_zero=True),
    G5ScalarValidationCache(model),
    G5DecodeReuse(model),
    G5FixedGeometryCache(model, allow_fixed_inference_reference=True),
    torch.inference_mode(),
):
    outputs = model(images)
```

此次证据支持：G5仍是主要耗时组，内部宽带编码较重，另外相当部分时间分散在几何、mask、清理和重复解码的小算子流程。评分MLP只占约1.6ms，不应优先围绕它大幅改结构。两项等价复用减少重复流程，带来可复现的同机收益；并没有消除全部G5开销，也未验证结构性精度提升。本轮到此收束，不再追加缓存或训练。

所有本轮新文件和修改未提交；旧暂存状态、归档和权重保持。未启动长训练。
