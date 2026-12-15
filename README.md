# D-FINE：新 G5 / C / Q 统一消融

分支：`final/g5-cq-ablation`，基于 `archive/g5-wide-ap305270-39ms`。提供三个组件的 **8 种组合**，通过配置选择，统一进行模型检查、训练和评估。

**[详细说明与运行命令](docs/query_improve_research/ultimate_ablation_usage_20261215.md)** · [完整复评记录](docs/query_improve_research/ultimate_checkpoint_recheck_results_24662_20261215.md) · [39ms 部署归档](docs/query_improve_research/g5_wide_39ms_archive_20261209.md)

## 三个组件

- **C：query 筛选。** encoder 结束后，利用边界证据对最多 1200 个候选重新评分，选择 300 个 query，只执行一次。
- **Q：query 优化。** 首层 cross-attention 的 stride8 采样位置优化，加上边界条件的显式内容重构。这里的 Q 同时包含两部分。
- **新 G5：定位细化。** 宽边带采样、整带编码一次，六层共享门控前证据；每层仍独立执行 query 门控和边界分布修正。

所有组合使用 HGNetv2-L（B4）骨干、六层 decoder、300 个 query，DDF 关闭。Q 复用 C 的边界证据；G5 使用自己的共享宽带证据，不代表整个模型只进行一次采样。

## 配置与已复评结果

| 组合 | 配置 | 历史消融 EMA 的 AP |
|---|---|---:|
| Baseline | [baseline.yml](configs/ultimate/baseline.yml) | — |
| C | [c.yml](configs/ultimate/c.yml) | — |
| Q | [q.yml](configs/ultimate/q.yml) | 30.4079 |
| 新 G5 | [g5.yml](configs/ultimate/g5.yml) | 30.1136 |
| C＋Q | [cq.yml](configs/ultimate/cq.yml) | 30.3494 |
| 新 G5＋C | [g5_c.yml](configs/ultimate/g5_c.yml) | — |
| 新 G5＋Q | [g5_q.yml](configs/ultimate/g5_q.yml) | 30.4991 |
| 新 G5＋C＋Q | [g5_cq.yml](configs/ultimate/g5_cq.yml) | 30.3545 |

以上 5 组已有消融权重，在 VisDrone 验证集 548 张图上复评，全部 12 项指标与历史结果完全一致；“—”表示本次没有验证对应的历史检查点。

**保留模型是另一份新 G5＋C＋Q 的 raw 权重**：历史部署 AP **30.5270**，本分支普通评估入口 AP **30.5322**，本次结果已接受。原部署路径在 RTX3090、640×640、batch1、FP32 下两次平均延迟为 **38.94 / 39.97 ms**，包含前向和 GPU 后处理。普通评估与部署路径不同，普通入口没有重新测速。

## 使用入口

在已安装依赖的 `dfine` 环境、分支根目录检查组合：

```bash
python -B tools/run_ultimate_ablation.py \
  -c configs/ultimate/g5_q.yml --phase inspect
```

训练和评估均使用 **`tools/run_ultimate_ablation.py`**，不要直接用旧 `tools/train.py` 加载这些配置。共同设置在 [common.yml](configs/ultimate/common.yml)：VisDrone、120 轮、全局训练 batch16、验证 batch32、seed0；训练脚本先完成 3 步 AMP/DDP 预检。

数据、标注、共同初始化和已训练权重是外部文件，未包含在 Git 中；请按[详细说明](docs/query_improve_research/ultimate_ablation_usage_20261215.md)配置路径、选择权重组件并运行训练或评估。Slurm 使用一个完整 8GPU 节点，源码路径必须在计算节点可访问。

项目基于 [D-FINE](https://github.com/Peterande/D-FINE)。原项目中文说明见 [README_cn.md](README_cn.md)，许可证见 [LICENSE](LICENSE)。
