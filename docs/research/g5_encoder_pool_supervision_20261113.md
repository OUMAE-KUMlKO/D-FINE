# G5：1200 候选 encoder 辅助监督的实现、结果与论文定位

记录日期：2026-11-13；结果补充于2026-11-14。本文汇总本轮 B/C 的代码及已完成验证轮次，不把提前停止的组记作完整 80 轮实验。A对照的最新结果见第5节及[续训结果汇总](g5_continuation_results_20261114.md)。

当前证据支持保留“扩大候选监督范围”的研究线索，但尚不能证明其独立收益；把 encoder 监督从 300 扩至 1200 本身也不足以构成新的方法贡献。更合适的定位是 G5 的配套训练策略，新增A的共同前31轮对照只有很小差值，尚不足以作为已验证的性能创新写入论文。边界评分 C 相对不加边界评分的 B，目前没有稳定增益。

## 1. 本轮实际改变了什么

基座仍为固定带宽六层 G5：每边 33 个分布候选、5×7 条带、64 通道 query 门控、logit 残差修正，DDF 关闭。下面的 1200 指 encoder 候选实例数，和每边 33 个边界分布候选是不同维度。

| 路径 | encoder 辅助监督对象 | 进入 decoder 的 query | 分类评分 |
| --- | --- | --- | --- |
| 原 G5 | 原生 Top300 | 300 | 原 encoder 分类头 |
| B：`pool_control` | 原分类 Top1200 池 | 300 | 原 encoder 分类头 |
| C：`boundary_score` | 同一规则构造的 Top1200 池 | 300 | 原分类 logit 加边界证据残差 |

原 D-FINE/G5 已有 encoder 辅助监督。本轮没有首次引入 encoder 分类或框损失，也没有把 decoder 扩成 1200 个 query。池构造先保持原 Top300 前缀，再从剩余位置补 900 个原分类高分候选；不足 1200 时使用可用数量。B 使用原分类分数选 300 个；C 在同一原分类候选池内重新排序。随着训练权重变化，两个模型的候选池可以不同，“同一规则”不表示两个训练轨迹的候选始终相同。

C 在 stride8 特征上读取候选框四边各 3×3 个采样点，法向范围 ±4 输入像素，投影至 32 通道；编码后映射到 256 维残差，再通过原分类头的权重得到分类 logit 残差。最后一层零初始化，初始分类结果保持原值。新增前端约 29,056 个参数；B 前端没有可训练参数。两组送入 decoder 的仍是选中候选的原 memory 和原预测框，不写入边界特征或额外框偏移。

### 损失、梯度和索引

encoder 输出为 `[batch,1200,classes]` 和 `[batch,1200,4]`，在完整候选池内执行自己的 Hungarian 匹配。它使用原有 VFL、L1、GIoU，权重分别为 1、5、2，按跨卡平均 GT 数量 `num_boxes` 归一化。匹配正样本按所属 GT 监督；VFL 保留原来由匹配框 IoU 构造的软分类目标。其余池内候选参与分类负样本项；框回归只监督匹配正样本。因此，扩大池不会让 1200 个候选都成为正样本，也不是为同一个 GT 自动增加四倍正匹配。分类损失按 GT 数量而非候选数归一化，新增负样本可能改变分类梯度总量。

六层 decoder、pre-head、辅助层和 DN 的检测监督保留，FGL=0.15、DDF=0。encoder 辅助输出没有 `pred_corners`，不额外产生 encoder FGL；未新增存在性、代表性、关系、独立 IoU 或蒸馏损失。

新增的 `enc_meta['selected_indices']` 为 `Long[batch,300]`，表示 **decoder 槽位 → 池内索引**。criterion 建立逆映射，仅将被选候选的 encoder 匹配转换成 decoder 槽位后加入跨层匹配并集；未选候选的匹配不会进入 decoder 并集。encoder 的框损失使用自身完整池匹配及 `num_boxes`，不使用 decoder 的并集索引或 `num_boxes_go`。没有该元数据的旧模型仍走原损失路径。

这个改变不只是把 K 从 300 改成 1200：原路径的 encoder 框损失复用 decoder 跨层并集及其归一化；新路径改为 encoder 自身 Hungarian 匹配和 GT 数量归一化，同时调整 encoder 匹配进入 decoder 并集的方式。论文中应把 B 描述为一整套候选池监督与匹配接口策略，不能将全部差异归因于候选数量。

池内分类张量及匹配框保持可导，未进入 decoder 的候选也可以获得 encoder 辅助监督。排序的整数索引不可导；初始化 query content 和参考框按原规则 detach，最终 decoder 损失不能通过硬排序索引训练 C 的评分分支。C 主要通过 encoder 分类损失训练边界评分；采样框另行 detach，分类损失不会沿采样坐标更新框回归头。encoder/backbone 仍可通过 decoder 对图像特征的读取及 G5 视觉修正等路径更新，不能据 query 初始化的 detach 说它们整体冻结。

训练与验证的 query 选择均不读取 GT；GT 用于训练匹配和损失。B 没有新增参数，但当前实现仍计算整个候选池的框，不能仅凭 decoder 保持 300 就声称推理开销完全不变。

## 2. 代码入口与实验边界

| 位置 | 本轮作用 |
| --- | --- |
| [boundary_score.py](../../src/zoo/dfine/boundary_score.py) | `BoundaryScoreFrontEnd` 构造池、执行 C/B 评分与选择；`DFINEBoundaryScore` 连接 G5，并输出所选索引 |
| [dfine_decoder.py](../../src/zoo/dfine/dfine_decoder.py) | `_get_decoder_input` 的 `query_initializer` 路径：将完整池 logits/boxes 写入 encoder 辅助输出，decoder 仍接收 300 个初始化 query |
| [dfine_criterion.py](../../src/zoo/dfine/dfine_criterion.py) | `_map_encoder_indices` 及 `forward`：区分池内索引与 decoder 槽位，使用 encoder 自身框匹配 |
| [boundary_score80 配置](../../configs/dfine/boundary_score80/common.yml) | `c_boundary_score.yml` 开边界评分，`b_pool_control.yml` 关闭；`g5_reference.yml` 为原 G5 配置，新增 A 组用它展开为32轮续训配置 |
| [train_boundary_score.py](../../tools/train_boundary_score.py) | 两组各自加载指定 G5 的 EMA；创建新的 optimizer/scaler/EMA，执行续训与验证 |
| [train_boundary_query.py](../../tools/train_boundary_query.py) | 仅复用其严格加载、优化器分组、FP32 损失和 AMP 更新辅助函数；旧 query 研究并非本轮模型 |
| [prepare_boundary_score_run.py](../../tools/prepare_boundary_score_run.py) | 冻结归档源码及本轮覆盖文件、展开配置、记录初始化权重 |
| [preflight_boundary_score.py](../../tools/preflight_boundary_score.py) | 原 G5 初始预测一致性、全池梯度和 C/B AMP 更新预检 |
| [run_g5_boundary_score80.slurm](../../slurm_files/run_g5_boundary_score80.slurm) | 一个 8GPU 作业内先 C 后 B，两组从相同 G5 初值独立开始 |
| [criterion 测试](../../tests/test_boundary_score_criterion.py) | 池内索引超过 decoder 数量、重排、未选匹配过滤、正样本梯度、旧损失兼容 |

本表限定本轮实现；此前的关系头、条件价值头、集合交换、缓存短训和 GT oracle 工具属于历史实验，不应当作这里的调用链。实际执行版本以两个实验目录各自的 `source/` 为准；顶层研究文件的后续编辑和未提交状态不代表已经改变冻结训练源码。本文只整理入口和证据，不重构或提交代码。

两轮实验均为 G5 checkpoint 续训，不是仅加载 backbone 的从头训练。共同设置为 seed0、8GPU、总 batch32，AdamW 固定学习率：backbone `1e-5`，encoder/decoder/G5 `2.5e-5`，C 新前端 `1e-3`；非归一化参数 weight decay `1.25e-4`，EMA decay `0.999`、warmups=0，AMP、全局梯度裁剪0.1。计划各80轮，内部 epoch72 停强增强及多尺度，没有阶段 checkpoint 回载。提前停止组尚未经历该阶段切换。

## 3. 已完成结果

所有数值为百分制 COCO 指标，轮次从1计。每行的 APs 来自该行 AP 所对应的同一轮，不另取 APs 峰值。只统计 `metrics.jsonl` 已写入的完整验证轮，未完成的下一轮不计入。

第一轮以归档 AP28.5186 的 G5 初始化。第二轮使用另一设备记录 AP29.2134765 的 G5 权重，但在本轮运行协议下，两组实际初始化 AP 均为 **29.1829076**。因此，下文的续训增量以本轮实际初始化 AP 为参照；不能混用来源记录的 AP 数字。

| 实验 / 组 | 实际初始 AP | 完整验证轮数 / 状态 | 已观察最佳轮 | 最佳 AP | 同轮 APs | 最后完整轮 AP / APs |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 归档基座 / C | 28.518593 | 80，完成 | 42 | 29.111530 | 19.747084 | 28.379489 / 19.575359 |
| 归档基座 / B | 28.518593 | 6，取消 | 6 | 28.771218 | 19.299657 | 28.771218 / 19.299657 |
| 较强基座 / C | 29.182908 | 51，提前停止 | 37 | 29.701146 | 20.441907 | 29.584957 / 20.460153 |
| 较强基座 / B | 29.182908 | 32，提前停止 | 10 | 29.649761 | 20.212831 | 29.632127 / 20.465287 |

逐轮结果和状态来源：

- 第一轮：`output/g5_boundary_score80_20261111/results/{c_boundary_score,b_pool_control}/{metrics.jsonl,status.json}`；原作业21379。
- 第二轮：`output/g5_boundary_score80_strong_g5_20261112/results/{c_boundary_score,b_pool_control}/{metrics.jsonl,status.json}`；原作业21385。C停止后，同一作业内转入独立初始化的B；B已按用户要求提前停止。

### 同预算比较

每轮实验取 `min(C完整轮数,B完整轮数)`，第一轮为6轮，第二轮为32轮。既列相同观察窗口内按 AP 选出的最佳 checkpoint，也列同一个末轮，避免用 C 更长训练窗口的峰值压过 B。

| 初始化 / 共同窗口 | 组 | 窗口内最佳轮 | 窗口最佳 AP / 同轮 APs | 共同末轮 AP / APs |
| --- | --- | ---: | --- | --- |
| 归档基座 / 前6轮 | B | 6 | 28.771218 / 19.299657 | 28.771218 / 19.299657 |
| 归档基座 / 前6轮 | C | 5 | 28.776157 / 19.269817 | 28.739540 / 19.249671 |
| 较强基座 / 前32轮 | B | 10 | 29.649761 / 20.212831 | 29.632127 / 20.465287 |
| 较强基座 / 前32轮 | C | 20 | 29.618710 / 20.256071 | 29.607938 / 20.355848 |

第一轮共同窗口的 C−B 最佳 AP 差为 +0.004939，第6轮差为 −0.031679。第二轮共同窗口的最佳 AP 差为 −0.031051，第32轮 AP/APs 差分别为 −0.024189/−0.109438。这些结果没有显示 C 的稳定增益；单种子的小差值也不足以支撑显著优越性的表述。C的51轮最佳29.701146与B的32轮最佳29.649761不应直接作为同预算 C−B 增益。

B 的已观察最佳 AP 相对实际初值，第一轮提高约0.2526，第二轮提高约0.4669。这支持“G5续训＋本轮候选池监督策略”的组合可以取得更高分数，但在2026-11-13本节汇总时尚无A组，不能分离额外训练与策略作用。2026-11-14已补齐A的31轮结果（第5节）：B的绝大部分分数提升不能再归给新监督；池大小、框匹配和归一化各自作用仍未拆分。

## 4. 与已有方法的关系及创新性判断

**Deformable DETR 的 two-stage 实现已经将 encoder 监督范围与 decoder query 数解耦。** 官方 `deformable_transformer.py` 对整段 encoder 输出计算分类与框预测，只取 TopK 框初始化 decoder，但返回的 encoder 分类/框张量仍是选取前的完整张量。[官方 transformer 源码，two-stage 分支](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/deformable_transformer.py#L142-L166)

官方 `deformable_detr.py` 将这些张量放入 `enc_outputs`，单独执行 Hungarian 匹配和辅助分类/框损失；该 two-stage 分支将 GT 类别置零进行 proposal 监督。这里的监督不只覆盖最终进入 decoder 的 TopK proposals。它与本轮保留真实类别、只监督原分类 Top1200 子集的实现并非完全相同，但已直接否定“首次监督未选 encoder 候选”或“首次监督数大于 decoder query 数”的说法。[官方模型输出与 encoder criterion](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/deformable_detr.py#L173-L175)，[独立 encoder 匹配及损失](https://github.com/fundamentalvision/Deformable-DETR/blob/main/models/deformable_detr.py#L340-L356)

**D-FINE 原生也有 encoder 辅助损失。** 官方 `_get_decoder_input` 先选 `num_queries` 个候选，训练时保留其 logits/boxes，再通过 `enc_aux_outputs` 交给 criterion。本轮是改变这条既有监督路径的覆盖范围与匹配接口，不能写成首次为 D-FINE 加入 encoder 监督。[D-FINE 官方候选选择与训练输出](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py#L694-L735)，[encoder 辅助输出](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py#L825-L836)

据上述代码证据，当前适合的论文定位是：在固定300个 decoder query 的 G5中，采用受限候选池的检测监督，并正确分离 encoder 匹配与 decoder 槽位匹配，作为候选生成与选择机制的配套训练策略。索引映射是正确训练的必要实现，不宜单独包装成算法创新；1200也是目前的工程选择，尚无证据说明该数量有特殊最优性。当前 C−B 结果也尚不支持把边界评分列为已验证的有效创新。

2026-11-14已补充原 G5 同初值、同续训协议 A，并以共同前31轮对照B（第5节）；结果尚未显示稳定的独立收益。若进一步要声称“增益来自300→1200”，还必须在相同 encoder 自身匹配及归一化下比较 K=300 与 K=1200；否则应只报告整套策略的效果。现有记录完成了前31轮的整套策略对照，尚未完成候选数量的独立归因；本文不据此安排新增训练，也不宣称效率改善或可重复的小幅优势。

可以用于当前论文草稿的表述是：“我们研究了保持 decoder 查询数量不变时，扩大候选检测监督范围的配套训练策略。同预算原G5续训对照未显示稳定的独立增益，边界评分增益也尚未得到确认。”

后续C瓶颈诊断、失败的几何去重回放以及新增候选条件门控C2的训练记录见
[C2实验文档](g5_boundary_score_c2_20261113.md)。新C2保留本节所述候选池监督，
其59轮提前停止结果不计入上述B/C结果，已在续训汇总单列，也不用于证明辅助监督的创新性。

## 5. 新增原 G5 同预算续训 A（2026-11-13）

用户已批准补充 A，并停止仍运行的 B/C。C2 作业21501已取消，保留59轮完整结果及最佳权重；此前B已结束32轮。A作业 **21509** 于2026-11-13 10:22提交并启动。运行目录为 `output/g5_native_control32_20261113`，提交记录为该目录 `submission.json`；配置、权重严格加载与关键训练源码一致性核对结果见 `preparation_check.json`。

A 使用 `DFINEAllLayerStrip + DFINECriterion`，恢复原生 Top300 encoder 辅助监督及原生匹配/归一化，保持300个 decoder query，不实例化边界评分前端。初始化与较强基座 B 完全相同：

```text
/cluster/home/zzy/D-FINE/desired_results/desired_results_12floor/visdrone_g5_no_distill_6gpu_20261019_232603/results/best_stg2.pth
```

只加载 `ema.module`，重新创建 optimizer/scaler/EMA。A计划运行32轮，seed0、8GPU、总batch32、固定学习率与B一致，增强策略的两个停止阈值均保留72，不随32轮预算提前关闭增强。训练入口只将原硬编码80轮改为读取配置；继续沿用同一加载、优化器、FP32损失、AMP、EMA和验证流程。A启动先评估初始化精度，参照B的29.182908。

准备命令（在仓库根目录，使用dfine环境）为：

```bash
python tools/prepare_boundary_score_run.py \
  --g5-only --epochs 32 \
  --output-dir output/g5_native_control32_20261113 \
  --checkpoint /cluster/home/zzy/D-FINE/desired_results/desired_results_12floor/visdrone_g5_no_distill_6gpu_20261019_232603/results/best_stg2.pth
```

共享Slurm脚本在仅原G5模式下直接运行A，无需边界前端专用预检；请求一个完整8卡节点，不指定节点。原计划比较前32轮；实际A作业21509已由Slurm确认 `CANCELLED`，只有31条完整验证记录，`status.json`的`training`为陈旧状态。最终共同窗口必须截为前31轮，不能将A记为32轮完成。

| 组 | 初始 AP / APs | 前31轮最佳轮 | 窗口最佳 AP / 同轮 APs | 第31轮 AP / APs |
| --- | --- | ---: | --- | --- |
| A：原G5 | 29.182911 / 19.684765 | 9 | 29.594480 / 20.180840 | 29.572167 / 20.430831 |
| B：1200池监督 | 29.182908 / 19.684765 | 10 | 29.649761 / 20.212831 | 29.580242 / 20.425230 |

B−A窗口最佳差为 **+0.055280 AP / +0.031991 APs**，第31轮差为 **+0.008075 AP / −0.005601 APs**。A自身较初始化的最佳AP提高0.411569，B提高0.466853；B相对原checkpoint的全部收益不能归因于池监督。此单种子结果尚不足以支持整套新监督策略的稳定独立增益，但不能断言其效果严格为零；本对照也不能进一步拆分成仅候选数的作用。

本轮属于固定低学习率、fresh optimizer/scaler/EMA、重新开启强增强的微调协议，不是仅在原训练优化状态后增加轮次。原生D-FINE在相同续训预算设置下完成32轮，自身最佳AP从28.119640提高到28.690288，也表明该协议本身可以带来收益。其DDF=1.5及历史标注口径与G5不同，不用于纯结构归因。各组完整结果、C/C2共同前31轮表现及日志/权重路径见[续训结果汇总](g5_continuation_results_20261114.md)。
