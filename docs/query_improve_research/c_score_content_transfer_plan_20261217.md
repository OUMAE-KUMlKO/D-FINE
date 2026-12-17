# C评分表征传入query初值：零训练兼容性诊断

24971表明，218个几何合格但最终全局Top300失败的小目标候选中，194个在移除LQE后的原类别分数排序下仍失败；原选择直接改用raw分数还使小目标预算内覆盖在IoU0.5/0.75净减17/69。不删除或调节LQE，也不将排序不足直接归因为某个模型分支错误。

代码中有一个可检验接口差异：C对原候选`memory`计算`boundary_delta`，使用`base_logits + W * boundary_delta`重评分，等价于原分类头读取`memory + boundary_delta`（浮点运算顺序可有微差）；入选query内容仍取`memory.detach()`。这不是已确认的缺陷，评分表征未必适合decoder。

历史`g5_c_query_content_and_shared_evidence_plan_20261119.md`第118行曾因混用排序/解码表征而暂不采用直接相加C评分残差；近期精确查阅未找到该直接传递的实测记录。过去另训内容残差/空间投影/QKV等路线不在本次重跑。本次仅用新的分类分数诊断作依据，测试现有C自身评分表征的兼容性，不新增内容头。

## 唯一干预

使用原第86轮EMA，全部原参数/BN冻结，保持C池1200、最终300身份/次序、分类logits、参考框、原证据、Q和六层共享宽带G5不变。ON只把普通query初值改为选中候选的`(memory + boundary_delta).detach()`，OFF完全保留原输出。参考框仍原detach；Q仍执行原首层采样与内容重构，G5仍执行原流程。GT不参与此干预。

固定系数1，表示传递现有C评分时实际使用的特征，不扫描强度、不增加参数或采样、不训练。它改变query内容初始化，应与C纯重评分定义区别记录，不能把ON后的全部差异称为筛选收益。

## 验证与记录

OFF/ON各完整548图，原FP32及val batch32协议。OFF须精确复现原12指标；ON确认仅content改变，原pool/选集/ref/证据保持，原参数及BN逐位不变。检查原共享分类头读取`memory+delta`与C logits在1e-5量级一致，记录误差，不要求变换后浮点计算逐位相同。报告选中候选delta/memory范数比、修改前后余弦及精度，保存最终预测/候选对应/GT等轻量记录，避免后续重复GPU。

单个完整8GPU节点、10分钟上限，无指定/排除节点；Luna每10分钟检查、间隔休眠。若直接传递精度下降，停止这一固定设置，不扫系数或据此启动长训；若有明确正信号，仍需归档权重确认与训练接口判断。保留归档不修改，不commit。

已提交24972，目录`/cluster/home/zzy/D-FINE/output/c_score_content_transfer_20261217/`。冻结源码以24971/source为底，追加context、evaluator、Slurm与测试；原模型文件不改。冻结目录5项CPU测试及真实checkpoint原content接口/前置hook/状态1284项/零训练参数检查通过。统计按每图选中300×256展平，分别记录delta与memory的余弦、memory与memory+delta的余弦。报告`results/report.json`，指标差`results/comparison.json`，最终预测和固定pool对应`results/records.pt`；OFF额外核对24960全部548图预测与匹配。
