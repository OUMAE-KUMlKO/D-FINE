# 小目标 query 表征诊断执行计划

目标：判断 C 保留的 query 缺少目标对应、有效图像读取还是目标区分能力，为下一种 query 优化机制提供依据。

约束：使用 `output/g5_final_sampling_long40_20261128/results/best_raw.pth` 的 `model` 及该实验冻结源码/config；保留 C、首层采样、六层 G5、300 query、DDF=0。不训练、不改变已有模型文件、不提交。最多一个完整 8GPU 节点，不指定或排除节点。

- [x] 检查已有缓存：23350 initial_pairs 只有固定配对派生指标，缺全 query 坐标/logits/采样位置，需一次补充推理。
- [x] 新增独立提取脚本 `tools/diagnose_query_representation.py`，从冻结源码构建并 strict 加载 raw；548 图 FP32，保存各 rank 全 query 记录，移除分布式补齐重复图。同步复现原 12 项 COCO 指标。
- [x] 新增离线分析 `tools/query_representation_metrics.py`，用独立 GT 作分母，计算粗框/pre/首层G5/final 的一对一几何覆盖；分离无重叠、GT 类分数未保留、匹配竞争与成功检测。匹配/IoU阈值仅用于离线分析。
- [x] 记录首层原始/实际采样点和权重，比较目标框内、其他目标框内和所有标注框外的加权采样量。GT框仅是图像读取代理，不能证明真实前景或因果；原始点与实际点比较只是几何反事实，不等于完整 OFF 推理。
- [x] 用小型合成样例验证一对一计数、类别/分数截断与拥挤目标匹配，随后在一个节点执行诊断推理；结果保存在 `output/g5_query_representation_diag_20261130/`。14项测试通过，作业23369提取缓存后在去重检查处退出，CPU收尾按原评估器规则完成并精确复现指标；未重跑GPU。
- [x] 将结果、局限和下一步研究判断写入本目录的结果文档，并补充同类全验证集排序的前置FP检查。

判断边界：类别 argmax 不等同于 sigmoid 多标签后处理；固定 query/GT Hungarian 配对不等同于独立目标覆盖。不得把较低粗框 IoU 解释为不可恢复，不把匹配上限或框内采样比例当成可实现 AP 增益。
