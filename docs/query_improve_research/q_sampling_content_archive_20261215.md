# 当前完整Q独立归档（2026-12-15）

用户明确要求先将当前包含采样优化和内容重构的Q归档，再推进C研究。本次归档以独立Q消融作业24123为准；不使用旧30.46组合替代当前单独Q。

- 预定分支：`archive/q-sampling-content-ap304079`，提交说明使用中文。
- 文件归档：`/cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215`。
- 来源：`/cluster/home/zzy/D-FINE/output/q_only_full120_20261210/source`及`results/best_ema.pth`，第87轮（零起始epoch86），完整120轮训练、seed0。
- 模型：原生encoder Top300；仅为这300个粗框提取32维边界证据；首层stride8采样位置偏移，8heads×3点、最大2输入像素；复用已有三个尺度cross-attention采样值，经75,936参数边界条件内容头在首层Gate/FFN之后、首层框预测之前重构普通query内容。DN入口保持。
- 保留原六层decoder、300query、DDF关闭。单独Q没有C重评分/1200池，也没有G5模块；边界证据提取仍是Q的必要部分。
- 配置中的`DFINEBoundaryScore`是构模入口，必须调用`configure_query_ablation(model, 'q')`后再严格加载1188项最终状态。
- 权重读取`checkpoint['ema']['module']`。完整checkpoint中的`model`是同轮raw，不对应AP30.4079。
- 同时保存零步初始化、原训练配置/指标/预检证据与标注。原始图片数据和Python/CUDA环境继续使用现有共享环境。

归档使用独立索引构建分支快照，不切换当前研究分支，不修改当前暂存区或带入未完成实验。先做CPU严格加载及已有必要局部测试，再以一个完整8GPU节点复评548图，不指定或排除节点、不启动训练。验收与提交身份随后补充。

## 独立复现

在归档分支checkout根目录，或文件归档的`source/`目录执行同一入口；入口使用自身所在checkout源码，权重/标注/基准从归档根读取，不访问旧实验初始化或旧训练检查点。

```bash
/home/zzy/.conda/envs/dfine/bin/python tools/validate_q_sampling_content_archive.py \
  --archive-root /cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215 \
  --phase cpu --output /tmp/q-archive-cpu-new
```

精度复现需在已分配的单个8GPU节点执行：

```bash
/home/zzy/.conda/envs/dfine/bin/python -m torch.distributed.run --nproc_per_node=8 \
  tools/validate_q_sampling_content_archive.py \
  --archive-root /cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215 \
  --phase accuracy --output /tmp/q-archive-accuracy-new
```

输出目录必须不存在，每次生成`report.json`。精度复现使用FP32、global validation batch32（每卡4）、全部548图和原生评估器，逐项比较12项COCO指标，容差1e-8。可使用归档中的`slurm_files/validate_q_sampling_content_archive.slurm`提交独立复评。

已通过4项复现入口定向测试及2项原Q模型功能测试；真实CPU严格加载通过，记录为`runtime/cpu_validation_v2/report.json`。模型的固定`reg_scale`参数为int64，FP32要求仅适用于浮点参数，未转换模型常量。GPU归档验收作业为24633。

分支提交身份最终记录于归档根的`metadata/git_archive.json`，精度验收结果记录于`runtime/validation_24633/report.json`。

## 验收结果

作业24633完成8GPU、548张唯一验证图复评，12项COCO指标与第87轮原EMA记录逐项完全相同，最大差异0。

| AP | AP50 | AP75 | APs | APm | APl |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30.407857 | 51.237289 | 30.249442 | 21.445865 | 42.037105 | 59.743061 |

验收采用RTX3090、FP32、每卡4张。没有进行新训练，也没有把EMA指标归给raw权重。归档用于保护当前完整Q结构与其独立消融检查点；与已有`archive/g5-wide-ap305270-39ms`中的新G5组合版本分别保留。
