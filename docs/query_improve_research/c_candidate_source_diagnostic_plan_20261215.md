# C训练后的原encoder候选源质量（2026-12-15）

前两项短诊断没有支持简单减弱C或直接拆分共享投影。本项用已有同协议“新G5+Q”的最佳EMA，补测其原生Top300和仅供分析的Top1200粗框质量，与24636中C训练权重的原Top300/Top1200及C重排后的300比较。

- 无C检查点：`output/g5_q_full120_20261211/results/best_ema.pth`，第85轮`ema.module`，1278项严格加载，预期AP30.499133。
- 源码和配置使用24160的冻结source与`configs/query_research/g5_q_full120.yml`；通过`configure_g5_query_ablation`构模。
- 一个8GPU节点，548图，FP32、global val batch32；先验收原12项指标，保证真正decoder输出未改变。
- 原生Top300用实际前端导出的粗框；额外900仅在观察hook内用同一bbox head计算，不进入decoder，不提取额外Q/G5证据，不改变预测。
- 几何覆盖采用24636相同定义，GT计数必须一致，分布式548图去重；原标注面积<32²为小目标。
- 两份权重来自各自独立训练及各自最佳EMA轮次。差异只能支持候选源质量假设，不能单独证明C损失造成退化；不把两份权重当同权重消融。
- 只评估、不训练、不commit。结果写在本目录。
