# 四模型推理测速清单（2026-12-08）

依据 `archives/selected_models/README.md` 和集群 C 筛选归档 README 定位；已只读核对四份 checkpoint 的组件及状态项数，未进行本次 GPU 评估或测速。

四者均为 VisDrone 10 类、HGNetv2-B4/D-FINE-L、640×640、300 query、六层 decoder、stride 8/16/32、cross-attention 点数 `[3,6,3]`，DDF=0。全部使用各自 checkpoint 的 `ema.module`，不混用 raw。

| label | 结构 | 归档 AP | EMA 状态项数 |
| --- | --- | ---: | ---: |
| dfine | 原版 D-FINE，DDF关闭，指定归档seed1 | 27.875368 | 1173 |
| g5 | 原六层 G5 | 28.518592 | 1263 |
| g5_c | 原六层 G5＋C筛选，无首层采样/内容头 | 29.701146 | 1271 |
| single_content | C＋首层采样＋首层75,936参数内容头＋六层G5 | 30.458009 | 1284 |

最后一项是保留的30.458方案，不含新增45,312参数pooled头、第二层内容头或置信度门控。C的归档目录拼写为 `visdroen_g5_queryselection`，请保留原路径。不同模型训练协议不同，本表AP仅标识所选权重，不作为严格同协议消融结果。

可执行 spec 映射：

```json
[
  {
    "label": "dfine",
    "source": "/cluster/home/zzy/D-FINE/desired_results/visdrone_dfine_ddf_off_seed1_ap27.8754/source",
    "config": "/cluster/home/zzy/D-FINE/desired_results/visdrone_dfine_ddf_off_seed1_ap27.8754/archive_eval.yml",
    "checkpoint": "/cluster/home/zzy/D-FINE/desired_results/visdrone_dfine_ddf_off_seed1_ap27.8754/training/best_stg2.pth",
    "component": "ema.module",
    "register_modules": [],
    "install_hook": null,
    "expected_state_tensors": 1173,
    "expected_model_type": "DFINE",
    "expected_checkpoint_metadata": {"last_epoch": 79}
  },
  {
    "label": "g5",
    "source": "/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186/source",
    "config": "/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186/archive_eval.yml",
    "checkpoint": "/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186/training/best_stg2.pth",
    "component": "ema.module",
    "register_modules": [],
    "install_hook": null,
    "expected_state_tensors": 1263,
    "expected_model_type": "DFINEAllLayerStrip",
    "expected_checkpoint_metadata": {"last_epoch": 79}
  },
  {
    "label": "g5_c",
    "source": "/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/source",
    "config": "/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/source/configs/c_boundary_score.yml",
    "checkpoint": "/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/results/c_boundary_score/best.pth",
    "component": "ema.module",
    "register_modules": [],
    "install_hook": null,
    "expected_state_tensors": 1271,
    "expected_model_type": "DFINEBoundaryScore",
    "expected_checkpoint_metadata": {"last_epoch": 36, "completed_epochs": 37, "epoch": 36}
  },
  {
    "label": "single_content",
    "source": "/cluster/home/zzy/D-FINE/output/g5_single_content_ap30458_validation_20261206/source",
    "config": "/cluster/home/zzy/D-FINE/output/g5_single_content_ap30458_validation_20261206/source/configs/query_research/g5_c_single_content_ap3046.yml",
    "checkpoint": "/cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth",
    "component": "ema.module",
    "register_modules": [],
    "install_hook": "tools.query_boundary_content_live:install_boundary_content",
    "expected_state_tensors": 1284,
    "expected_model_type": "DFINEBoundaryScore",
    "expected_checkpoint_metadata": {"last_epoch": 87, "completed_epochs": 88, "epoch": 87}
  }
]
```

构建方式：每个case使用独立 Python 进程，将其 `source` 置于 `sys.path` 首位后导入 `src.core.YAMLConfig`；四份 `src/__init__.py` 都自动导入注册所需的 data/nn/optim/zoo，无须额外注册模块。按 `cfg = YAMLConfig(config); model = cfg.model` 构建。四配置的 `HGNetv2.pretrained` 均为false，不需要加载额外骨干或初始化checkpoint。

仅 `single_content` 在加载权重前调用上述 install_hook；随后四者均严格加载 `checkpoint['ema']['module']`，并执行 `eval()`。G5应构建 `DFINEAllLayerStrip`，不是另一个带baseline加载要求的 `DFINEAllLayerStripRefiner`。`single_content` 的 `first_sampling_enabled` 与 `boundary_content.enabled` 均应保持开启。

切换case时只改 `sys.path` 不能清除已经缓存的 `src` 模块，故不得在同一进程中依次导入四份冻结实现。测速统一使用原生eval前向，不单独为某一模型启用deploy/fusion/compile；输入搬运、预处理及后处理是否计时应使用同一口径。

结构与权重来源：

- 原版/G5：`/cluster/home/zzy/D-FINE/desired_results/<对应归档目录>/manifest.json`、`archive_eval.yml`；原始配置位置分别为manifest中的 `configs/dfine/ablation/dfine_hgnetv2_l_visdrone_baseline_ddf_off.yml`、`configs/dfine/ablation/dfine_hgnetv2_l_visdrone_g5_ddf_off.yml`，使用展开的 `archive_eval.yml` 更直接。
- G5+C：`/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/README.md`，明确指定C组最佳权重的EMA。
- 单层30.458：`/cluster/home/zzy/D-FINE/output/g5_single_content_ap30458_validation_20261206/manifest.json`，记录归档提交 `b406455`、作业23754、12指标最大复现误差0。
