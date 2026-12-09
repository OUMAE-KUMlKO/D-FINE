# 30.3292 AP / 66.30 ms共享G5模型归档

归档目录：`/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/`。

## 模型身份

- 训练作业23843，从原始骨干预训练和随机检测器初始化训练120轮；最佳EMA在第87轮（checkpoint epoch=86）。
- `training/best_ema.pth`保留完整checkpoint；**推理必须读取`ema.module`并启用`shared_evidence`**。同文件raw模型AP25.8150，不是所选模型。
- 原结构保留C一次筛选、首层空间采样、75936参数首层内容重构、300 query、六层G5、每边33候选、5×7采样带和64维证据；DDF关闭。G5首层计算门控前证据，后五层复用，各层query门控/当前框offset/评分独立。
- 历史验证：AP30.3292029、AP50 50.8870471、AP75 30.3678039、APs21.0637730。
- 23852测速：RTX3090、640×640、batch1、FP32、模型前向＋GPU后处理，66.3048366 ms / 15.0818560 FPS。排除读图、CPU预处理和设备传输；3×100次平均，并非部署优化性能。
- 另保留原30.458精度主模型，本归档为共享效率候选。

## 独立内容

`source/`为冻结源码副本，`training/`含所选完整checkpoint、零更新初始化、120轮指标及训练出处；`annotations/`保存train/val标注；`archive_eval.yml`将标注改为本归档路径；`model_spec.json`固定权重组件、结构模式和12项期望指标。

`benchmark/`保留五模型测速的全部单次/轮次数据、原spec、硬件及冻结测速入口；`metadata/`保留原训练manifest、预检、硬件和成功作业日志。没有复制120份逐轮checkpoint；它们仍保留在原训练目录。

归档不依赖旧实验目录的源码、权重或标注。图像数据与现有Python/CUDA环境为外部条件。文档位于本研究目录。首次文件归档没有创建Git提交；现已补充独立分支 `archive/g5-shared-ap303292-66ms`，提交 `3202170`，详见[Git归档与分支复现](shared_g5_git_archive_20261209.md)。

## 使用

在一个8GPU计算节点上复评（输出目录使用新的目录名）：

```bash
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --nproc_per_node=8 \
  /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/source/tools/evaluate_shared_g5_archive.py \
  --model-spec /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/model_spec.json \
  --output-dir /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/evaluation/manual-new
```

单GPU测速：同目录`source/tools/benchmark_query_variants.py --model-spec <归档model_spec.json> --output <新的JSON路径> --precision both --warmup 30 --iterations 100 --repeats 3`。

## 验收

- CPU严格加载1284项EMA通过；imported_src位于本归档，缓存上下文安装/恢复通过，见`metadata/archive_cpu_validation.json`。
- 独立评估入口4项局部测试和Slurm语法检查通过。
- GPU完整复评作业23853已正常完成，548图的12项指标与原最佳记录完全相同，最大绝对差为0；验收容差为1e-6（归一化指标）。报告为`evaluation/job-23853/metrics.json`。

后续优化只在独立实验副本开展，不覆盖本归档的模型定义、权重或原测速记录。
