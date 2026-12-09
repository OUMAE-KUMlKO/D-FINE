# 首层实际采样内容匹配：三轮配对验证

日期：2026-11-30。用户已批准本次短程验证；不自动 commit，不启动长训练。

## 假设与边界

保留 C 筛选、首层空间采样、300 个 query、六层 G5、DDF 关闭及原 detach 接口。仅检验：首层 cross-attention 对实际采样内容做匹配，能否改善小目标 query 表征并保留已有好 query。邻居抑制收益很小，不能预设邻居信息有害；此实验也不是重新训练 C 边界点权重头或增加 G5 反馈。

初始权重固定为 `output/g5_final_sampling_long40_20261128/results/best_raw.pth` 的 `model`；AP 30.3033556、AP50 50.6424632、AP75 30.2692701、APs 20.8927600。模型源码和基础配置使用该实验 `source/`，不混入当前工作区未完成的模型修改。

## 唯一新增机制

复用第一层原有 stride8/16/32 的 3/6/3 个采样特征，每个 head 32 维，共 8 heads。对原 cross-attention query（含原位置编码）和实际采样特征按 head 做无仿射 LayerNorm，FP32 计算：

`delta[q,h,p] = 0.5*tanh(dot(LN(query[q,h]) @ W[h], LN(sample[q,h,p])) / sqrt(32))`

`new_weight = old_weight * exp(delta) * (sum(old_weight) / sum(old_weight*exp(delta)))`

唯一参数 `W[8,32,32]`，8,192 参数，全零初始化。除法先于最终乘法，保证零初值逐项等价且梯度不中断。保留每个 head 原总质量，但允许跨现有尺度/采样点分配。仅最后 300 个普通 query 使用修正；DN 权重保持原值。不增加 grid_sample，不改原采样位置，不增加预测头或损失。沿用原 Gate 与 FFN，修正幅度上界 0.5 仅是保守限制，不代表能保证好 query 不退化。

## 配对训练

- control：只训练第一层 `gateway.*`、`linear1.*`、`linear2.*`、`norm3.*`。
- content：训练相同接收端参数及新增 `cross_attn.content_match_head.bilinear`。
- 第一层 self-attention、原注意力权重预测器、采样位置预测器、C、首层空间采样头、G5、其余 decoder、预测头和 BN 均冻结。两组整个首层采样位置相同。
- 同一 raw 初值、seed0，各 3 轮，数据 epoch90–92，640 弱增强，总 batch16、验证 batch32；每组 1,212 次真实更新。
- 原接收端 LR1e-5，新头 LR1e-4；AdamW，WD1.25e-4；两组参数分别 norm0.1 裁剪。
- 原完整 criterion、aux/DN 监督与匹配；AMP 初始 scale256、增长间隔10000；重建 optimizer/scaler，EMA仅跟踪可训练参数、decay0.99。
- 一个完整 8GPU 节点串行运行两组，不指定或排除节点。

## 实现与验证步骤

1. 新建 `tools/query_content_attention.py` 及局部测试：在首层已有采样核心内重分配权重，测试零初值输出/梯度等价、DN 不变、概率质量、内容敏感性、单次采样及 deepcopy/EMA 独立性。
2. 新建 `tools/query_content_match_experiment.py` 与 `tools/train_query_content_match_pair.py`，复用已有短程配对训练和固定 C 粗框 Hungarian 分析；只允许接收端与新增头训练。
3. 在 `output/g5_query_content_match_pair_20261130/source/` 冻结原最佳模型源码、实际工具与配置。局部测试、严格恢复原权重；初始 548 图预测逐项一致，12 项指标复现。
4. 两组各两次真实 AMP/DDP 更新预检，检查新增头获得最终定位梯度、各参数组更新、冻结参数及 BN 不变；预检实例丢弃后才正式训练。
5. 每轮 raw/EMA 验证；固定第三轮 raw 为主要终点；自动比较 content−control 和同一 content 权重 ON−OFF；核对8个rank输入轨迹、成功步数与零跳步。
6. 输出 pre、首层 G5、final 固定对应几何及分类变化，按初始粗框质量、小目标及基线好 query 分组。关注收益是否传递到最终预测及好 query 损伤。GT 仅作评估分析。

## 判断标准

先看机制有效工作、末轮 raw 配对 AP/APs/AP75 和 ON−OFF 是否一致支持，再看弱 query 收益与好 query 退化。三轮小幅涨落不视为稳定提升；不以最佳单轮或 EMA 挑选替代末轮结论，也不预设能提高 1 AP。若变化仍只停留在首层、最终分类/定位未改善，则停止此路线的直接延长。

## 执行记录

- 作业 **23379**；结果目录 `output/g5_query_content_match_pair_20261130/`；实际执行源码、配置和脚本冻结于 `source/`。
- 16 项局部测试通过；严格恢复原 raw 权重全部 1,272 个张量，仅新增一个零初始化 bilinear 张量。完整模型 EMA deepcopy 检查通过。
- control 训练首层接收端 10 个张量、789,248 参数；content 增加 8,192 参数，共 797,440 参数。
- 初始548图预测逐项一致、12项指标精确复现；两组AMP/DDP预检通过。各三轮、1,212次更新、零跳步，8个rank输入轨迹一致；作业已完整结束。
- 固定末轮raw：control AP30.276801，content AP30.237539；配对差−0.039263 AP。同一content权重ON−OFF为−0.029321 AP、−0.084292 APs。不保留新增头，不直接延长训练。
- 完整分析见 `query_content_match_pair_results_23379_20261130.md`。
