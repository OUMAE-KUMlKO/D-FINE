# G5共享证据三轮配对适配结果：23828

日期：2026-12-08。正式作业23828 COMPLETED 0:0，43分17秒；单个完整8GPU节点、无节点指定/排除。两组各3轮、1212次成功更新、零跳步。未启动后续长训练、未commit。

## 结论

共享证据组从29.984722 AP提高到第二轮30.347092 AP，同期control为30.455883 AP。初始差距0.473286缩至0.108790 AP，缩小约77.01%。这支持多数直接替换损失可以通过适配恢复，不能把最初掉点直接解释成不可逆信息损失。

但共享方案仍未达到等精度：最佳轮次相对原保留模型约−0.1109 AP、−0.2015 AP75、−0.1847 APs。第三轮两组均回落，没有明确依据按同一学习率继续追加训练。当前保留原30.458模型作为精度主模型，第二轮共享权重作为加速候选。

## 固定协议

- 两组从同一`g5_query_boundary_content_extend120_20261203/results/best_ema.pth`的`ema.module`严格初始化，1284项，source epoch87/completed88。
- control为原六层G5；shared缓存首层G5网格及query门控前64维候选证据，后五层跳过投影、采样及证据编码，保留六层各自的query门控、几何offset、评分和边界分布修正。
- C仍只筛选一次，300普通query，原首层空间采样优化、75936参数内容头、六层decoder及DDF关闭设置保持。
- 两组均训练六层decoder、query_pos/pre_bbox/dec_bbox/dec_score/LQE和实际使用的G5；骨干、encoder、C路径、首层采样及内容头参数冻结，所有BN统计冻结。
- decoder训练参数两组均8,045,086；G5训练参数control427,590，shared177,670。共享组少249,920个训练参数对应后五层不再使用的编码器，完整checkpoint仍保存全部1284项。
- AdamW全新状态，decoder LR1e-5、G5 LR1e-4，分组裁剪各0.1，原betas/weight_decay，decoder norm/bn零衰减；AMP初始scale256，无scheduler、无新EMA、无阶段回载。
- 单个dataloader，8GPU每卡2图，同一batch依次训练两组；恢复CPU/CUDA RNG并检查结束状态相同。data_epoch88..90，原后期640增强；完整原criterion及aux/DN监督，无新增损失。
- 原跨整个G5 head的checkpoint关闭，改在证据编码内部checkpoint，两组一致；共享证据不detach，后层损失可回传首层编码器。

## 逐轮AP

| 适配轮次 | control | shared | shared−control |
|---|---:|---:|---:|
| 初始化 | 30.458008 | 29.984722 | -0.473286 |
| 1 | 30.435660 | 30.281754 | -0.153906 |
| 2 | 30.455883 | 30.347092 | -0.108790 |
| 3（末轮） | 30.328522 | 30.207031 | -0.121491 |

两组最佳AP都在第二轮，因此第二轮比较没有使用不同训练预算。末轮对照也保留，不能将第二轮最佳结果说成三轮末轮结果。

| 模型/轮次 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|
| 原保留模型（历史验证） | 30.458009 | 50.929740 | 30.560939 | 21.184711 |
| control第2轮 | 30.455883 | 51.063477 | 30.597067 | 21.115864 |
| shared第2轮 | 30.347092 | 50.903000 | 30.359436 | 21.000016 |
| control第3轮 | 30.328522 | 50.912968 | 30.356332 | 20.952960 |
| shared第3轮 | 30.207031 | 50.820114 | 30.137130 | 20.846379 |

第二轮共享组相对自身初始化+0.362370 AP，同期control相对自身初始化−0.002126 AP。共享组相对同期control为−0.108790 AP、−0.237631 AP75、−0.115848 APs；精确定位和小目标指标仍存在差距。

第三轮control比第二轮下降0.127361 AP，shared下降0.140061 AP。回落出现在两组，不能全部归因于共享结构；本轮没有EMA或自动回载，但没有进一步实验区分短期波动、适配过度等原因。

## 验证与初次失败记录

- 18项相关局部CPU测试通过：缓存前向行为、生命周期、checkpoint前向/梯度一致、后层损失回传首层、DN路径、训练参数范围、同步skip及checkpoint元数据等。
- 23825的两步真实AMP/DDP预检通过：8rank每组各2次成功更新，第一层G5投影及decoder/G5梯度均有效，冻结参数/BN不变，峰值分配显存4.07 GiB。更新全部丢弃。
- 23825正式初始化control验证最大偏差3.6022597e-8（0..1尺度），超过原1e-8阈值而停止，未执行正式训练更新。失败目录完整保留。
- 仅将复现容差调整为1e-6（0.0001个百分点），新建retry目录并复用通过的预检，重新加载原EMA训练。未定位该微小浮点偏差的底层来源，未改变模型或训练设置。
- 23828两组初始化12项指标最大偏差分别0.0000036023、0.0000051975个百分点，均小于容差；不称为精确逐项复现。
- 三轮所有冻结参数和buffer逐项核验不变，DN前缀保持，CPU/CUDA RNG轨迹相同，各1212成功更新、零跳步。
- 每组每轮完整checkpoint均已保存。回读第二轮共享checkpoint确认1284项、cache_mode正确、优化器步数808、指标和日志一致。

## 权重及加载

精度主模型继续使用原`best_ema.pth`的`ema.module`，不替换。

共享加速候选：

`output/g5_cache_adaptation_pair3_retry_20261208/results/shared/epoch_02.pth`

同期control：

`output/g5_cache_adaptation_pair3_retry_20261208/results/control/epoch_02.pth`

这两份新checkpoint读取`model`，没有新EMA。先安装原`boundary_content`桥并严格加载完整state；共享候选推理必须处于`G5CacheDiagnostic(model, 'shared_evidence')`上下文，control使用`baseline`或原路径。遗漏共享模式会调用冻结的旧后五层编码器，不是本报告中的模型。

训练适配源及复现工具在`output/g5_cache_adaptation_pair3_retry_20261208/source`，配置`configs/query_research/g5_c_single_content_ap3046.yml`。权重元数据保留cache_mode、training_scope、optimizer、scaler和加载说明。

## 速度边界及后续判断

此前23819对共享结构的独立进程测速为66.09 ms，而原模型122.81 ms（RTX3090，FP32，batch1，640，含GPU后处理）；23817同进程测速为84.53 vs123.46 ms。这里引用的是训练前结构诊断，本轮没有重测适配后权重的速度，不能把66.09 ms写成此次checkpoint的新实测值。

结果支持保留共享证据的加速研究价值，但尚不能宣布无损替代或精度提升。三轮是局部适配探针，没有验证共享结构从头训练的上限。当前停止同学习率追加，保留两组第二轮权重和所有末轮结果，再决定是否做进一步适配或完整训练。

## 文件

- 计划：`docs/query_improve_research/g5_cache_adaptation_pair_plan_20261208.md`。
- 核心修改：`tools/g5_cache_diagnostic.py`；新增训练入口`tools/train_g5_cache_adaptation_pair.py`及`slurm_files/train_g5_cache_adaptation_pair.slurm`。
- 新增测试：`tests/test_g5_cache_training.py`、`tests/test_train_g5_cache_adaptation_pair.py`。
- 成功实验：`output/g5_cache_adaptation_pair3_retry_20261208/results/{preflight,initial_validation,provenance,summary}.json`、`metrics.jsonl`。
- 首次失败及预检来源：`output/g5_cache_adaptation_pair3_20261208/`（23825）。
