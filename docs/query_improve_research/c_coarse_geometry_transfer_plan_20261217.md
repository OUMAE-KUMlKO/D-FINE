# 初始几何改善是否已经被原decoder吸收：24963后诊断

24963的1540参数几何头在完整验证集上将selected300对小目标的粗框IoU≥0.5覆盖从19151提高到19815，平均最大IoU从0.592406提高到0.609394；末点AP却仅+0.000489，APs−0.033041。当前冻结头方案未达到继续训练标准，不延长、扩头或扫描学习率，也不把粗框改善替代AP门槛。

下一步先检查：粗框新覆盖的目标是否本来就已被原decoder恢复。如果大部分原本已检出，则不能据此认定下游不适配或启动适配训练。

## 唯一评估

加载原23934第86轮EMA及24963的`results/geometry_step_200.pth`，完整新G5+C+Q与所有原权重冻结。复用24960 `results/records.pt` 中original模式的548图原pool、原query顺序、最终预测及GT缓存，仅跑几何头ON一次548图。不重新执行完整OFF或COCO评估，不训练。

每图严格核对原pool身份/boxes/base_logits/logits、GT与selected顺序；各rank首batch额外OFF核对缓存pred_logits/pred_boxes精确一致，失败立即停止。验证集32张global batch、8rank，去除采样补齐后必须548图。小目标以原标注area<1024判定，核对标注与缓存GT顺序；不采用缩放后面积。

## 统计口径

按selected300粗框IoU≥0.5的变化划分gain/loss/shared/neither，分别汇总所有GT和小目标。对每个组计算原/新最终预测在IoU0.5和0.75下的三种逐GT覆盖：

1. 不看类别，全部300个query的几何覆盖。
2. 原生flatten(class,query) Top300输出中，类别符合GT的覆盖。
3. 在上一集合内，每类仅保留最高分100个后的覆盖。

分别报告原cover、新cover、gain、loss，核心是coarse_gain中原final已经覆盖多少，以及新final实际补入/损失多少。单个预测可以覆盖多个GT，这不是COCO一对一召回，也不是AP分解；类别符合与预算筛选须分开，不把候选数量等同独立目标发现。

原/新粗框小目标覆盖19151/19815以及26575个小目标必须与24963一致。输出`report.json`和必要逐图`records.pt`，保留相同query身份及原/新粗框和最终框，不保存特征。合成测试覆盖逐GT口径、类别/Top300/每类100筛选、粗框分组。

单个完整8GPU节点、10分钟上限，无节点指定/排除。本次只做诊断，不启动decoder适配或长训练；之后再根据结果判断是否有必要。未修改归档模型，不commit。

已提交24964，目录`/cluster/home/zzy/D-FINE/output/c_coarse_geometry_transfer_20261217/`。以24963/source冻结源码为底，新增独立诊断，并从24960/source复制原`normalized_targets`所在评估脚本依赖；不覆盖模型文件。冻结目录3项测试、真实验证首图标注适配及Slurm语法通过。预期输出`results/report.json`及`results/records.pt`。

24964最终TIMEOUT（10分09秒），没有报告。日志先出现image0–3的pool ids缓存不一致，其他rank等待collective；不是因548图正常计算需要更长时间。它们正好也是548/8分布式采样的4张补齐图，在rank4–7末尾以batch1再次出现，而24960去重缓存保留首次batch4版本。该口径差异是当前最直接解释，尚需重跑的padding诊断记录确认具体数值。

修复只改变诊断的重复图处理：按Sampler全局槽位识别4个padding样本，正式548图保留全部精确比较；padding单独记录rank/batch/形状、pool身份及共同候选logit差异，不进入正式统计。异常时及时退出进程以免其他rank等待至超时。保留24964冻结源码及日志，修复后另建retry目录，不放宽真实图断言。

修复后24965已提交，目录`/cluster/home/zzy/D-FINE/output/c_coarse_geometry_transfer_retry_20261217/`，冻结目录5项测试通过。新增测试确认548/8/batch4的补齐项确为rank4–7、batch17、batch1、image0–3，真实图错误仍会触发断言；补齐图也继续接受新旧C输出内部不变量检查。GPU实际补齐差异待本次报告确认。
