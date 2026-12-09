# G5跨层缓存诊断结果：23817 / 23819

日期：2026-12-08。23817 COMPLETED 0:0，耗时3分05秒；测速复核23819 COMPLETED 0:0，耗时2分16秒。均为同一个完整8GPU节点内的短推理作业，依次执行，无节点指定/排除，无训练、无commit。

## 结论

固定首层G5采样网格的精度影响极小：AP只下降0.0079，APs上升0.0024。直接把后五层的编码证据替换为首层query门控前证据，则下降0.4733 AP、0.4356 APs。共享证据具有明确的减少计算潜力，但当前权重直接替换还不能保持原精度。

这支持先研究共享证据的适配，不支持将“逐层更新采样位置不可缺少”作为当前下降的主要解释。共享阶段的额外下降仍混合了层独立编码的作用及下游特征适配失配；没有证明重新训练的共享结构上限低于原模型。

## 固定模型和实验边界

- 权重：`/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth`，严格加载`ema.module`，1284项，epoch87/completed88。不是该文件中的raw。
- 原模型：C筛选一次、首层空间采样优化、原75936参数单层内容头、六层G5，300普通query，DDF关闭。
- 源码从`output/g5_single_content_ap30458_validation_20261206/source`复制到`output/g5_cache_diagnostic_20261208/source`；原模型源码不变，用临时诊断hook干预。
- 配置：`configs/query_research/g5_c_single_content_ap3046.yml`。
- baseline：原路径，增加相同的执行计数包装。
- fixed_grid：后五层读取第一层grid/point_valid/candidate_valid，仍使用自己的投影、采样、strip_encoder、edge_fusion、query门控、当前框相对offset、评分和原logit残差。
- shared_evidence：在fixed_grid基础上读取第一层门控前`[B*300,4,33,64]`证据，跳过后五层投影、采样与编码；后五层自己的query门控、当前框相对offset、评分和分布残差保留。
- 缓存只存活于当前model forward，退出即清理。这里的“一次采样”只指G5证据分支，C及decoder原生cross-attention仍按原流程执行。

## 完整548张验证图的精度

| 模式 | AP | AP50 | AP75 | APs | 相对原模型AP |
|---|---:|---:|---:|---:|---:|
| 原模型 | 30.458009 | 50.929740 | 30.560939 | 21.184711 | — |
| 固定首层网格，各层独立编码 | 30.450108 | 50.935564 | 30.591083 | 21.187108 | -0.007900 |
| 共享首层门控前编码证据 | 29.984720 | 50.709675 | 29.811746 | 20.749121 | -0.473289 |

共享证据相对fixed_grid额外下降0.465389 AP、0.779336 AP75、0.437987 APs。可见损失主要发生在跨层编码证据替换这一步；不能进一步断言这是不可恢复的信息丢失，或只需适配就一定能恢复。

## 测速和复核

RTX3090，PyTorch2.1.2/CUDA12.1/cuDNN8902，单卡batch1，640×640，FP32、TF32关闭、cuDNN benchmark开启；GPU常驻seed0随机输入，30次预热，3×100次CUDA event计时。表中为前向+原GPU后处理，不含读取图片、预处理、传输、加载和预热；未部署融合/编译/TensorRT。

| 模式 | 23817同进程顺序测速 ms | 23819独立进程反向复测 ms | 复测FPS |
|---|---:|---:|---:|
| 原模型 | 123.457850 | 122.805541 | 8.1430 |
| 固定网格 | 137.548496 | 119.096842 | 8.3965 |
| 共享编码证据 | 84.532138 | 66.089448 | 15.1310 |

23817顺序为baseline→fixed_grid→shared_evidence，一个Python进程内切换。因固定网格出现反而变慢的异常，23819按shared_evidence→fixed_grid→baseline，每组独立Python进程复核。两个作业均分配到gpu14，在同一型号GPU0上测量。复测各组wall时间均与CUDA event均值相差约0.02 ms。

主对比采用独立进程复测：共享证据延迟下降46.18%，吞吐为原模型的1.858倍；固定网格仅下降3.02%。首次测速的共享证据也更快（延迟下降31.53%），但绝对耗时受运行条件影响明显。复测同时改变了顺序和进程隔离，未分离两者影响，未定位底层原因；不能把固定网格首次变慢归因于结构本身，也不将46.18%推广为跨硬件/部署框架的固定收益。

## 有效性检查

- 8项局部CPU测试通过，包括缓存跨batch清理、异常恢复、无关head不受影响、实际模块跳过、门控前缓存不被后续门控修改及baseline不复现时立即停止。
- GPU预检：无包装原模型与baseline包装的最终boxes/logits逐项完全相同；三模式第一层G5的calibrated_corners逐项完全相同；输出有限。
- baseline完整验证集12项指标最大复现偏差为0。
- 实际调用计数确认：batch1每次forward，原模型与fixed_grid各有60次G5 grid_sample调用（六层各10个query chunk）；shared_evidence只有首层10次。后五层投影、strip_encoder及edge_fusion执行次数均为0。
- 三模式六层query_projection/score_head均正常执行。保留全部六层评分细化，未以跳过G5层代替缓存。

## 推进建议与本轮停止点

目前继续保留原AP30.458模型。下一步若推进，应优先用短程配对适配验证共享证据方案与原模型：判断约0.47 AP的差距能否缩小，同时确认加速仍存在，再决定是否增加轻量层内适配或做全量训练。固定网格可以作为该研究的基础；本轮没有启动任何训练。

## 文件

- 计划：`docs/query_improve_research/g5_cache_diagnostic_plan_20261208.md`。
- 干预：`tools/g5_cache_diagnostic.py`；评估/测速：`tools/evaluate_g5_cache_diagnostic.py`，复用既有`tools/benchmark_query_variants.py`。
- 测试：`tests/test_g5_cache_diagnostic.py`、`tests/test_evaluate_g5_cache_diagnostic.py`。
- 作业入口：`slurm_files/diagnose_g5_cache.slurm`、`slurm_files/recheck_g5_cache_timing.slurm`。
- 完整指标和首次测速：`output/g5_cache_diagnostic_20261208/results/{accuracy,timing,summary}.json`。
- 独立进程复测：`output/g5_cache_diagnostic_20261208/timing_recheck/{baseline,fixed_grid,shared_evidence}/timing.json`。
