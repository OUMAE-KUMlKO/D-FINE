# G5跨层证据缓存诊断执行计划

**目标：** 对保留的单层内容重构模型（AP 30.4580086744）做同权重推理诊断，分别量化取消逐层采样网格更新、共享首层编码证据的影响。

**边界：** 不训练、不提交；300 query、C一次、原首层采样与75936参数内容头、六层G5、DDF关闭。保留工作区已有改动。实验新增文件独立于模型源码，实际运行复制已验证冻结源码。

## 协议

- 权重：`output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth`，仅`ema.module`，1284项，epoch87/completed88。
- 源码：`output/g5_single_content_ap30458_validation_20261206/source`。
- 配置：`configs/query_research/g5_c_single_content_ap3046.yml`。
- baseline：原始执行路径。
- fixed_grid：每次forward保存第一层G5 grid/point_valid/candidate_valid，后五层复用；后五层仍执行自己的投影、采样、编码、门控、当前框相对offset、评分和分布残差。
- shared_evidence：同样固定网格，额外复用第一层query门控前`[B*300,4,33,64]`候选证据，跳过后五层投影、grid_sample、strip_encoder及edge_fusion；保留各层自己的门控、当前框相对offset、评分和原分布。
- 缓存严格限于一次图像forward，不跨batch，不缓存query门控后特征。
- 完整548张验证图，原FP32评估路径；baseline必须复现已有12项指标。
- 同一完整8GPU节点，三组顺序评估；测速单卡batch1、640、FP32、30次预热、3×100次，使用既有CUDA event前向及前向+GPU后处理方法，不指定/排除节点。
- 精度下降属于无适配直接替换结果；尤其shared_evidence同时含跨层编码适配失配，不能直接推出共享结构重新训练无效。

## 执行清单

- [x] 新建`tools/g5_cache_diagnostic.py`和局部测试，验证缓存生命周期、首层一致、各模式实际调用次数及门控前缓存不被修改。
- [x] 新建`tools/evaluate_g5_cache_diagnostic.py`和Slurm入口，复用已有评估与测速函数，加入baseline复现及模式完整性检查。
- [x] 本地8项CPU局部测试通过；冻结实验目录`output/g5_cache_diagnostic_20261208`，已提交作业23817。
- [x] 23817与测速复核23819正常结束，结果保存于`g5_cache_diagnostic_results_23817_23819_20261208.md`。

## 测速异常的最小复核

23817已COMPLETED 0:0（3分05秒），baseline12项指标精确复现。首次顺序测速中fixed_grid比baseline更慢（137.55 vs123.46 ms），因此追加一次反向顺序、各模式独立进程的短测速，排查测量顺序/进程状态影响；保持原权重与所有算法不变，不重跑精度、不训练。
