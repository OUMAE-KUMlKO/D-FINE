# 最终框定位监督短实验：23180

## 结果与决定

恢复原初始参考detach，只用最终框L1/GIoU更新原首层采样投影，出现小幅正向信号。raw和EMA的AP、AP75、APs均高于source84；相对同预算原全loss对照，三个指标也均提高。继续40轮低学习率实验，检验该方向能否积累为稳定收益；不追加新模块或新损失。

| 模型 | AP | AP50 | AP75 | APs |
|---|---:|---:|---:|---:|
| source84 EMA | 30.216062 | 50.646424 | 30.239317 | 20.791150 |
| 23179-A 原全loss raw | 30.216102 | 50.638692 | 30.183916 | 20.817393 |
| 23180 最终框loss raw | 30.236084 | 50.640160 | 30.274734 | 20.830496 |
| 23179-A 原全loss EMA | 30.223135 | 50.638817 | 30.227510 | 20.814902 |
| 23180 最终框loss EMA | 30.232285 | 50.638606 | 30.276977 | 20.821755 |

百分点变化：

- raw相对source：AP+0.020022、AP50−0.006264、AP75+0.035417、APs+0.039346。
- raw相对同预算A：AP+0.019982、AP50+0.001468、AP75+0.090817、APs+0.013103。
- EMA相对source：AP+0.016223、AP75+0.037660、APs+0.030604。
- EMA相对同预算A：AP+0.009150、AP75+0.049467、APs+0.006852。

这是一轮、一个seed的微小增益；raw和EMA相关，不能当作两次独立重复。AP50没有相对源模型提高，不称为全面改善，也尚不足以宣称论文级增益。

## 实际方法

C筛选、共享边界证据的首层空间采样、6层G5、300query、DDF关闭全部不变。只更新已有 `first_sampling_head.projection.weight`（18,432参数），其他参数与BN固定。原完整criterion仍计算全部loss，保留aux/pre/encoder参与的union匹配及匹配query数归一化；只反传已经加权的 `loss_bbox + loss_giou`（原5/2权重，不重复加权）。最终分类/FGL/pre/辅助/DN loss不进入本次反传目标。

初始和层间参考、G5取样几何沿用原detach。梯度从最终框通过query与累计边界分布回到采样投影。不增加任何推理参数或采样次数，不修改C筛选规则。

初始化严格使用source84 EMA；同23179-A的seed0、data epoch84、train16/val32、640弱增强、404次更新、AdamW LR1e-5、WD1.25e-4、clip0.1、AMP256/growth10000、仅We EMA0.99。分别新建optimizer/scaler/EMA。

## 验证与诊断

- 训练器6项、目标探针2项局部测试通过；固定GT几何工具另有4项测试通过。
- 初始化以及末轮恢复源We的全部12验证指标精确复现source；非We状态和BN逐tensor不变；404次真实更新、0跳步。
- 8个真实训练batch的两个目标共16次丢弃更新，完整前向、loss、匹配精确一致。最终定位梯度/全loss梯度余弦全部为正（0.278–0.649），不支持“辅助监督普遍相互对抗”的强结论。
- 原全loss/最终框loss单步后的固定union配对平均IoU变化分别为+0.00000956/+0.00000709，改善比例51.37%/53.90%。该微小训练batch诊断本身不能预测验证AP；完整验证才是本轮正向证据。
- 同作业完成23179三权重固定GT诊断：打开参考梯度先损伤pre框，G5随后缓解损伤；最终高质量小目标组平均IoU仍退化。详见[23179结果补充](pre_reference_grad_results_23179_20261128.md)。该几何诊断针对23179，不是23180训练后权重的几何结果。

## 文件

- 作业23180：COMPLETED、ExitCode0:0、8分33秒，单节点8GPU，无节点限制。
- 目录：`output/g5_final_sampling_objective_20261128/`。
- 权重：`results/last.pth`，含`model`和`ema.module`。
- 指标与冻结核验：`results/status.json`、`metrics.jsonl`、`initial_validation.json`、`provenance.json`。
- 梯度探针：`preflight.json`；23179几何：`geometry/report.json`及`pairs.json.gz`。
- 冻结代码/配置：`source/`、`source/configs/final_boxes.yml`。
- 训练入口：`tools/train_pre_reference_grad.py --pre-reference-grad 0 --objective final_boxes`。
- 未commit；保留已有修改。

后续40轮作业23181已启动，首轮raw/EMA完整指标精确复现本实验且无跳步，已进入第2轮。详见[长训练计划与启动记录](final_sampling_long_plan_20261128.md)。
