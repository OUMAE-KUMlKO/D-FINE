# 24972：直接传递 C 评分特征的兼容性结果

作业 24972 已完成（COMPLETED，56 秒），零训练更新。固定 α=1 把 C 评分特征传入 query 初值后，AP 下降 0.116640、APs 下降 0.143807；停止这一直接传递设置，不扫描 α、不延长或启动长训练。结果只针对已有收敛模型上的直接替换，不能外推为所有内容重构方案无效。

目录：`/cluster/home/zzy/D-FINE/output/c_score_content_transfer_20261217/`。原始依据为 `results/report.json`、`results/comparison.json` 和 `results/records.pt`；冻结入口为 `source/tools/evaluate_c_score_content_transfer.py`。方案见 [计划](c_score_content_transfer_plan_20261217.md)。

## 干预与精度

使用 `g5_wide_evidence_full120_20261209/results/best_ema.pth` 的 `ema.module`（内部 epoch=85，完成第 86 轮），原模型及 BN 全冻结。OFF 保留原 query 内容 `memory.detach()`；ON 只将入选内容改为 `(memory + boundary_delta).detach()`。这是候选内容初始化干预，不能归为 C 纯重评分收益。两组均保持 C 池 1200、同一 300 个候选及次序、原分类分数与参考框、Q 前置证据、首层 Q 和六层共享宽带 G5，DDF 关闭。没有加载训练所得的新头，没有新增参数或图像采样。

OFF/ON 各评估全部 548 图，FP32、全局验证 batch32。指标以百分数表示，差值为 ON−OFF 的百分点。

| 模式 | AP | AP50 | AP75 | APs |
| --- | ---: | ---: | ---: | ---: |
| OFF 原始 | 30.354534 | 50.904837 | 30.475263 | 20.965211 |
| ON α=1 | 30.237894 | 50.667173 | 30.536685 | 20.821404 |
| ON−OFF | −0.116640 | −0.237663 | +0.061422 | −0.143807 |

AP75 的小幅提高没有抵消总体 AP 和小目标 AP 的下降，当前结果不支持直接使用 C 的评分特征替换已训练 decoder 的内容入口。

## 不变量与实际内容变化

全部检查通过：OFF 精确复现原 12 项 COCO 指标，548 图预测、固定原 pool Hungarian 对应及 GT 与 24960 缓存精确一致；ON/OFF 的原 pool、分类分数、候选身份/顺序一致。frontend 仅替换 `content` 字段，原参考框与 Q 证据对象保持，内容及参考框的 detach 接口保持；原参数与 BN 逐位不变。两次评估各排除 4 个 sampler 补齐项。

以下每项先将每图的 selected300×256 展平，再计算；不是逐 query 余弦的平均值。

| 量 | 548 图均值 | 最小值 | 最大值 |
| --- | ---: | ---: | ---: |
| `||boundary_delta||₂ / ||memory||₂` | 0.24191037 | 0.18181230 | 0.39753011 |
| `cos(boundary_delta, memory)` | −0.09411799 | −0.26388097 | 0.01993120 |
| `cos(memory, memory + boundary_delta)` | 0.97083626 | 0.92184496 | 0.98334169 |

原共享分类头读取 `memory + boundary_delta` 与实际 C logits 的最大绝对误差为 `5.7220458984375e-6`，通过 `atol=rtol=1e-5` 检查；未要求不同浮点运算顺序逐位相同。这些统计证实有实际内容变化，但不能单靠范数或余弦定位性能下降的原因。诊断增加了评分特征等价性线性核对，本次不报告推理速度。

历史 `g5_c_query_content_and_shared_evidence_plan_20261119.md` 曾暂不采用该直接相加方案；此前未找到实测记录，不能把历史的“暂不采用”当作已完成负面实验。24972 补充的是固定 α=1、无适配条件下的兼容性证据，不否定后续其他明确内容重构设计。

下一步仅利用既有 24960 缓存，分解原 C pool1200 的 VFL 在 selected300/unselected900 中的正负项；目前尚未证实负项过重，不据此启动 GPU 实验或提出已有效的新训练方法。
