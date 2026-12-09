# 共享G5 66.30 ms版本的Git归档

- 分支：`archive/g5-shared-ap303292-66ms`。父版本：`archive/g5-single-content-ap3046`（`b406455`）。
- 本分支收录已验收文件归档的冻结源码、训练配置、评估配置及工具；没有纳入后来的57.34 ms推理缓存优化。
- AP30.3292029 / AP50 50.8870471 / AP75 30.3678039 / APs21.0637730。
- 原测速：RTX3090，640×640、batch1、FP32、前向＋GPU后处理，66.3048366 ms / 15.0818560 FPS。
- 训练23843，共120轮，最佳EMA为第87轮。权重固定为 `/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/training/best_ema.pth` 中的 `ema.module`。必须启用 `shared_evidence`。
- C一次筛选、首层采样与75936参数内容重构、300 query、六层G5、33候选和5×7采样带保持；DDF关闭。
- 文件归档23853已完成548图复评，12项指标与原记录完全一致。本次Git归档核对冻结文件一致性、分支代码严格加载1284项EMA及归档评估及共享训练器局部测试，不重复完整GPU评估。

## 从当前分支源码复现

权重和标注仍在上述独立文件归档中，图像数据使用现有数据集。分支spec中的source按spec所在目录解析。测速入口与评估入口的相对路径规则不同，先生成绝对路径spec，以确保实际加载本checkout源码。

在分支根目录执行：

```bash
/home/zzy/.conda/envs/dfine/bin/python -B - <<'PY'
import json
from pathlib import Path
from tools.evaluate_shared_g5_archive import read_spec
spec = read_spec('configs/query_research/g5_shared_ap303292_archive_spec.json')
Path('/tmp/g5-shared-archive-spec.json').write_text(json.dumps(spec, indent=2))
print(spec['source'])
PY
```

在已分配的GPU节点测速：

```bash
/home/zzy/.conda/envs/dfine/bin/python -B tools/benchmark_query_variants.py --model-spec /tmp/g5-shared-archive-spec.json --output /tmp/g5-shared-archive-speed.json --precision fp32 --warmup 30 --iterations 100 --repeats 3
```

在一个完整8GPU节点评估：

```bash
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --nproc_per_node=8 tools/evaluate_shared_g5_archive.py --model-spec /tmp/g5-shared-archive-spec.json --output-dir /tmp/g5-shared-archive-evaluation
```

保留的旧训练/Slurm文件记录原实验路径。复现本分支请使用上述分支spec，不直接使用指向外部冻结源码的旧model_spec。
