# G5未归因开销与重复解码验证计划（2026-12-09）

用户认可继续定位约9.6ms尚未细分的head流程，并检查重复解码能否共用。先做短诊断和等价推理验证，不启动长训练，不自动暂存或commit。

## 固定基准

- 权重：`output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth`中的`model`；AP30.527004 / AP75 30.554617 / APs21.136507。
- 源码基准：`output/g5_scalar_validation_cache_20261209/source/`，包含已验证固定尺度检查复用。
- 推理：2px宽带、128query分块、六层共享证据、support/zero及scalar-valid缓存；300普通query、六层G5、DDF关闭，评分器73→64→1。
- 最多一个完整8GPU节点，不指定/排除节点；旧目录、保留权重与工作区已有暂存状态保持。

## 执行步骤

- [x] 对冻结head原语句做临时阶段标记，细分有效性与清理、query/边方向/偏移、门控与拼接、残差mask、解码准备、解码和最终结果处理。使用少量真实图，四周操作不改变原数学表达式；移除标记后的AST应与原函数一致，最终预测及六层结果精确比对。
- [x] 同时标记backbone、encoder、C、G5与decoder外围范围，避免父子范围重复相加。模块CUDA event和profiler设备活动分别解释，不把两者差值称为全部CPU计算。裸计时前后均充分预热，若插桩扰动仍明显则只用于定位，不用作正式提速。
- [x] 独立检查后G5重复解码。G5内部需要解码以确定有效性；LayerStripHeads返回corrected logits后，decoder再对它解码。只对eval/no-grad、FP32、无DN、未deploy的已识别接口复用head结果；保留pre-G5粗框解码、head有效性解码和全部训练行为。
- [x] 推理复用必须正确处理mixed-validity与非有限zero_loss：有效行使用head框，无效行使用原coarse框；不得新增mask.all的GPU同步。跳过Integral时如使用内部deferred对象，仅允许紧邻的decoder.distance2bbox消费；身份不匹配时计算原Integral和原解码，不允许伪distance流出。
- [x] 局部测试覆盖正常/混合无效/非有限回退、六层调用计数、训练/grad/DN/低精度旁路、方法与异常恢复。通过后在独立冻结目录做四图逐层及最终预测精确对照，再做原路径→复用→原路径的标准夹测。
- [x] 正式测速：FP32无TF32，640、batch1、前向＋GPU后处理，30预热＋3×100，较快原路径作为参考。超过0.5%且四图逐项一致才做548图12指标复验；完整推理状态与权重保持。若收益不足或不等价，不纳入候选。
- [x] 根据真实分项决定是否还有本轮必要的局部后续；不重复C投影、逐边分桶、源特征缓存和缺乏耗时依据的32维评分路线。结果写回本目录。

新增文件以独立`tools/`实验context、profile/验收入口、Slurm和必要局部测试为主。全量训练、结构压缩和提交均不在本轮范围内。

## 分项结果驱动的一个局部后续

23907显示geometry包含每前向352次计算kernel提交，而评分MLP约1.6ms。23908解码复用四图逐层精确，标准夹测51.2222→49.9030ms（保守降时2.5755%），548图12指标精确复现。

因此再验证**固定参考框的原始候选坐标共享**，不扩展到其他结构：当前decoder只创建一次`ref_points_initial`，六层使用它，更新的是另一变量`ref_points_detach`。将原refs有效性及raw候选坐标算式分别提取为helper，默认运算顺序和三元组返回保持；只缓存raw坐标与refs mask，各层继续logits有限性、最终mask、safe_logits及probabilities计算。不能缓存第一层最终masked positions。

普通张量按存储、布局、dtype和版本识别，变化即miss；inference引用没有版本，默认bypass，仅在本冻结模型已确认的不可变ref_points_initial路径中显式启用可信引用。每forward清空并持有来源引用，不声称能识别第三方在forward内偷偷修改inference tensor的操作。训练、grad开启、DN及未知来源保持原路。

先做真实几何tuple、首层logits无效但后层恢复有效、来源/版本变化、旁路与恢复的局部测试；再在含已验证解码复用的基线上，做四图六层tuple与预测精确比较、1构建/5命中检查、标准夹测及条件548图验证。此阶段不启用profiler。完成后收束本轮，不继续追加其他缓存。

## 完成记录

23907分项诊断、23908解码复用、23910固定几何复用均完成；两项复用各经四图逐层对照及548图12指标精确复验。最后以23911同机前后夹测直接验证组合收益，不再追加优化：相对宽带原路径降时6.282173%，相对已有scalar缓存再降5.502604%。详见同目录`g5_remaining_work_and_decode_results_20261209.md`。所有作业正常完成，本轮未训练、未暂存或提交。
