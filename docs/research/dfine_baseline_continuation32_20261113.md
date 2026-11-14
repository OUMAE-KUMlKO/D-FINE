# 原生 D-FINE baseline 同预算续训（2026-11-13）

用户要求将归档 AP28.119640 的 baseline 再续训，排在 G5 A 作业21509之后。此实验沿用A的32轮续训预算与优化设置，检验原生baseline自身能否从继续训练中获益。

## 初始化与结构

- 归档：`/cluster/home/zzy/D-FINE/desired_results/visdrone_dfine_ddf_on_seed0_ap28.1196`。
- 权重：归档 `training/best_stg2.pth` 的 `ema.module`，原epoch79；只加载模型，重新创建optimizer/scaler/EMA。
- 模型及源码：归档自己的 `source/src`，`DFINE + DFINECriterion`，HGNetv2-B4、HybridEncoder、六层原生decoder、300 query、每边33 bins，无G5条带分支。
- 保持原损失：VFL=1、L1=5、GIoU=2、FGL=0.15、**DDF=1.5**。DDF使用原decoder最后层分布作为detach目标，不增加外部教师。
- 使用归档自己的训练及验证标注绝对路径。该baseline历史标注保留ID0，与G5归档的正值ID口径不同；本次优先比较自身初始与续训后AP，不将和G5的绝对AP差直接解释为纯结构收益。

## 与G5 A相同的续训设置

32轮，seed0，一个8GPU节点，总batch32，原6471/548 train/val划分；AdamW固定学习率backbone `1e-5`、encoder/decoder `2.5e-5`，betas=(0.9,0.999)，非归一化参数weight decay `1.25e-4`，norm不衰减。EMA decay=0.999、warmups=0，AMP初始scale1024，FP32 criterion，全局梯度裁剪0.1。

增强和多尺度停止epoch仍为72，因此32轮内不切换阶段；不恢复原optimizer/scheduler，不执行warmup和阶段checkpoint回载。先评估初始化EMA，再训练，每轮验证并保存best/last。共享训练入口新增显式 `--expected-ddf-weight 1.5` 校验；G5默认仍要求DDF=0，运行中的G5冻结源码不受修改影响。

## 入口与运行记录

- 配置：`configs/dfine/boundary_score80/dfine_baseline_control32.yml`。
- 共享入口：`tools/train_boundary_score.py`，复用严格EMA加载与优化器辅助函数。
- 启动脚本：`slurm_files/run_dfine_baseline_control32.slurm`。
- 实验目录：`output/dfine_baseline_control32_20261113`，其中 `source/` 为实际运行源码，`manifest.json` 记录初始化及训练协议，`preparation_check.json` 记录加载/前后向检查，`submission.json` 记录作业ID和依赖。
- 提交采用 `--dependency=afterany:21509`：G5结束（包括取消或失败）后才可调度baseline，最多同时8GPU，不指定或排除节点。

作业 **21617** 于2026-11-13 11:38提交，提交时为 `PENDING (Dependency)`，依赖 `afterany:21509`。随后21509取消，21617获调度并完成32轮；截至2026-11-14，Slurm状态为 `COMPLETED`。请求一个8GPU节点，ReqNodeList/ExcNodeList均为空。

提交前已通过Slurm脚本语法检查、1173个模型张量的严格EMA加载，以及冻结归档源码的CPU单批次前向/反向检查（输入1×3×256×256）：DDF辅助项非零、总损失及所有已产生梯度有限，decoder输出仍为300 query。CPU检查不替代正式初始AP评估，后者在作业获分配后执行。

## 已完成结果（2026-11-14）

`metrics.jsonl`包含32条完整验证记录，`status.json`为`completed`，optimizer updates为6462。AP/APs均为百分制，轮次从1计，最佳按AP选择，APs取同一轮。

| 位置 | 轮次 | AP | APs |
| --- | ---: | ---: | ---: |
| 本作业初始化 | 0 | 28.119640 | 18.497119 |
| 全程最佳 | 27 | 28.690288 | 19.189293 |
| 前31轮末值 | 31 | 28.656578 | 19.166539 |
| 最后完整轮 | 32 | 28.653853 | 19.189206 |

最佳相对初始提高 **0.570649 AP / 0.692174 APs**，说明原生baseline自身也能从本续训协议获益。此协议重新设置学习率、optimizer/scaler/EMA并从epoch0重新启用增强，不是沿原优化状态仅增加32个epoch。DDF和标注口径保持该baseline自身设置，不能把与G5的绝对分差解释为纯结构收益。

实际源码与配置为 `output/dfine_baseline_control32_20261113/source/`、`source/configs/dfine_baseline_control32.yml`；日志为 `output/dfine_baseline_control32_20261113/logs/21617.out` 和 `21617.err`；指标、状态、`best.pth`及`last.pth`均在 `output/dfine_baseline_control32_20261113/results/dfine_baseline/`。完整路径、各组结果及共同前31轮比较见[续训结果汇总](g5_continuation_results_20261114.md)。G5 A只有31个完整轮，不能记为32轮已完成。
