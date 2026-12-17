# 仅向C新增选入query传递C评分内容

24972将全部已选query初始化为memory+boundary_delta，AP下降0.116640。缓存固定匹配的子组分析不支持按C/base类别翻转门控：翻转组GT logit及类别正确数均下降。另一预先检查的子组有弱正信号：C选入而原pool内base max Top300未选的3,816匹配query，GT logit均值+0.034820、类别正确数+14、IoU均值+0.001038、自身预算内IoU.5覆盖117增78损；base也入选的32,039对覆盖净−290。该分析来自所有query同时干预，有decoder交互影响，并不是子组因果结果。

本次只验证一个无训练规则：以同一1200池中base_logits max的stable Top300建立原始成员集，C实际选中但不在该集合的query使用(memory+boundary_delta).detach，其余保持原memory.detach。α固定1，没有学习门控、GT条件、阈值或系数扫描。评分、选集、参考框与Q证据保持，完整Q及六层共享宽带G5继续执行，300query/DDF关闭，无额外图像采样或参数。该干预改变少数query的入口内容，不保证其余query最终预测不受self-attention影响。

使用同一epoch85 EMA（AP30.354534）完整548图，OFF12指标和已有缓存精确；ON只实施上述规则，记录AP/APs及所有query中的实际新成员数量。验证非门控位置入口完全一致、C评分特征线性恒等、原pool/selected/ref/Q证据一致、所有原参数/BN不变及4个分布式padding排除。原24972统计只作前置依据，不能冒充本次子组效果。

只新增helper/evaluator/tests/Slurm，冻结24983源码；一个完整8GPU节点、不指定或排除节点。Luna十分钟检查，其余休眠。若没有完整AP/APs正向收益则停止此选择性传递规则，不调α、不直接训练。无commit，归档版本不变。

已提交24984：`/cluster/home/zzy/D-FINE/output/c_promoted_content_transfer_20261217/`，冻结副本2项测试通过。
