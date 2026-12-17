# C＋Q与单独Q完整训练计划（2026-12-10）

用户已授权立即安排两组消融。Q统一指原首层空间采样优化和75,936参数边界条件内容重构；两组均删除全部G5模块及分布修正入口，保留原D-FINE六层decoder、300query和DDF关闭。

- C＋Q：保持原C的最多1200候选池、边界重评分、300query选择和候选池监督，复用选中候选的边界证据供Q使用。
- 单独Q：原encoder分类Top300（包括原topk次序），保留原encoder的300候选监督及内容/参考框detach。只对选中300个粗框提取同定义的32维边界证据供Q使用，不构造1200池、不计算C重评分，不保留C评分参数。
- 两组使用同一零步初始化公共参数，内容头同seed0零输出初始化，不加载训练后checkpoint。
- 120轮、seed0、总batch16、val32，原完整criterion及aux/DN、原首层采样最终定位梯度路由、原内容头完整损失监督；与23934/23941相同学习率、增强、EMA及选模规则，不修改后期训练策略。
- 每个作业使用一个完整8GPU节点，不指定或排除节点；在23941之后依次安排C＋Q、单独Q。每组同一作业内先做三步AMP/DDP预检，成功后新进程重新初始化训练；预检失败不进入长训练。

新增文件范围：`tools/query_ablation_no_g5.py`、`tools/train_query_ablation_full120.py`、对应两个局部测试文件、`configs/query_research/cq_only_full120.yml`、`configs/query_research/q_only_full120.yml`、`slurm_files/run_query_ablation_full120.slurm`。只新增独立实验工具，不修改归档模型。

- [x] 模型去掉G5，Q-only恢复native选择/encoder监督，严格公共初始化。
- [x] CPU验证两种结构、Q-only选择与detach、无C评分/G5残留、内容头恒等初始化及有效梯度；核对训练协议和提交脚本。
- [x] 冻结源码，串行提交两个带预检的120轮作业；记录作业号、依赖和实际排队状态，不等待数小时资源队列，不commit。

## 提交记录

- 前一作业23941已正常完成120轮（Slurm `COMPLETED`、退出码0）。
- **C＋Q：24122**，目录`output/cq_only_full120_20261210/`。提交后状态`PENDING / Resources`，等待一个完整8GPU节点。
- **单独Q：24123**，目录`output/q_only_full120_20261210/`。依赖`afterany:24122`，状态`PENDING / Dependency`，不会与C＋Q同时占用节点。
- 两组各有独立`source/`、`initialization.pth`、`manifest.json`与`cpu_validation.json`。配置中的`DFINEBoundaryScore`仅为零步初始化构模入口，必须通过`tools/train_query_ablation_full120.py`的相应`--variant`转换；最终模型均为`QueryAblationDetector`，没有G5模块。
- 冻结源码上的4项CPU测试通过，覆盖native Top300含并列分数、detach和候选监督、实际六层decoder前向/反向、DN、内容零输出、采样/内容梯度及EMA绑定。
- 两组均先严格载入1272项原始零步状态，再转换。C＋Q最终1194项（删除90项G5状态，加入12项内容头状态），可训练31,198,796参数；单独Q最终1188项（额外删除6项C评分状态），可训练31,177,964参数。两组优化器均为空且参数完整无重复。
- **截至本次提交记录，GPU预检尚未执行，正式训练尚未开始。** 各作业分配资源后自动先执行800→640→800三步AMP/DDP预检；失败即退出，通过后新进程重新初始化并训练120轮。CPU测试不能替代这一预检。
- 无Git commit，未修改已归档模型或前一实验。
