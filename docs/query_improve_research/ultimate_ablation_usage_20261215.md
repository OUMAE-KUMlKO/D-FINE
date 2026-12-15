# 新G5／C／Q统一消融：详细说明

分支：`final/g5-cq-ablation`。基于`archive/g5-wide-ap305270-39ms`（4ce5048），保留原30.5270 raw模型及39ms部署入口；新增统一消融组装、训练和评估入口。根目录[README](../../README.md)提供简洁导航，本文说明结构、配置、外部资源、使用命令和实测结果。

## 只需选择一份变体配置

|配置（位于`configs/ultimate/`）|新G5|C重评分|完整Q|
|---|---|---|---|
|`baseline.yml`|关|关|关|
|`c.yml`|关|开|关|
|`q.yml`|关|关|开|
|`g5.yml`|开|关|关|
|`cq.yml`|关|开|开|
|`g5_c.yml`|开|开|关|
|`g5_q.yml`|开|关|开|
|`g5_cq.yml`|开|开|开|

八份配置仅以`ablation.variant`选择组合，共享`common.yml`。数据路径和共同训练设置在`common.yml`中修改；模型组合不通过修改其中的初始化模型开关实现。

- **C**：encoder结束后一次1200池边界重评分，取300query，保留池监督与选中索引映射。
- **Q**：首层stride8采样位置优化＋75936参数边界条件内容重构，两部分一同开关。关闭C时，原生Top300仍提取Q需要的边界证据；不保留1200池及C评分参数。
- **新G5**：法向采样间隔2输入像素的宽边带，整带编码后按候选位置读取，六层共享门控前证据，各层独立query门控和分布修正。这里的2像素是采样间隔，不是边带总宽度。关闭G5时移除其模块及计算；开启时冻结后五层不再使用的证据编码器。
- 所有组保留六层原decoder、300query、DDF关闭。因此这里的baseline是该统一协议下DDF关闭的D-FINE，不能直接替代历史DDF开启baseline的指标。

**统一使用`tools/run_ultimate_ablation.py`。** 直接用旧`tools/train.py`加载这些YAML，只会构建共同初始化模型，不能完成消融装配。新入口自动处理内容桥、宽带上下文、参数移除及监督接口。

## 完整组合的数据流

骨干为HGNetv2-L（B4），HybridEncoder输出stride8、16、32三个256维特征层。完整组合按以下顺序执行：

1. **C选择query。** encoder原分类分数建立最多1200候选的池；在stride8特征上围绕粗框四边采样，每边3×3、法向±4输入像素、32维证据。边界证据通过特征残差与原分类头重评分，选出300个query。C只在encoder结束后执行一次；原encoder内容和参考框的detach接口保留。
2. **Q调整首层采样。** 从C中取入选query的结构化边界证据，展平为384维（4边×3法向位置×32通道），预测首层cross-attention在stride8层的采样位置偏移，最大2输入像素。stride16/32仍采用原采样位置。三尺度cross-attention本身仍执行原来的图像特征读取。
3. **Q显式重构内容。** 保留首层cross-attention已经采到的三尺度加权内容，每尺度256维；在首层原生Gate/FFN之后、pre-box和第一层G5之前，用当前query和384维边界证据生成三组32维通道门控。各尺度图像内容经256→32→256映射，门控后的三个残差相加并写回query。输出映射零初始化，头共75,936参数；只修改普通300个query，DN分支保持原路径。这部分不新增图像采样，边界证据负责调节写入内容，写入值来自实际图像内容。
4. **新G5逐层细化定位。** 第一层构造四边、每边33个候选对应的采样范围，将重叠候选采样带合为较宽的边带，编码后插值读取候选特征。首层生成的候选网格和64维门控前证据缓存到本次前向结束；后五层复用该网格和证据，不重新从图像采样或执行证据编码。六层仍分别用各自query进行通道门控、候选评分和logit残差修正，再计算本层边界分布。宽带按32/64/128列分桶，超出范围时回退到原候选编码。

**复用范围：C的边界证据供Q的采样头和内容头复用；G5仍有自己的特征投影、宽带采样和编码，然后在六层之间共享。** 当前没有让G5直接读取C的32维证据，也不是整个检测器只进行一次采样。六层原cross-attention均继续读取多尺度图像特征。

## 环境与资源

现有环境使用`conda activate dfine`；新环境的基础依赖见根目录`requirements.txt`及[原项目中文说明](../../README_cn.md)。Slurm示例按现有集群加载`gcc/8.3.0`、`cuda/cuda12.4`，在其他机器需对应调整模块和环境激活路径。

仓库只包含代码和配置；数据集、检查点、归档部署资源没有随Git上传。运行前检查以下位置：

|资源|当前配置位置或路径|
|---|---|
|训练／验证图像|`common.yml`中的`train_dataloader.dataset.img_folder`、`val_dataloader.dataset.img_folder`，默认`/home/zzy/datasets/visdrone/`下相应images目录|
|COCO格式标注|同配置的`ann_file`，默认归档目录下`annotations/train.json`、`annotations/val.json`|
|共同零更新初始化|下文`INITIALIZATION`指定的`initialization.pth`，已含骨干预训练状态|
|独立训练后的权重|下文“已验证结果与检查点”中的路径|
|39ms部署归档目录|默认`/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/`|

迁移机器时修改数据路径，并显式传入权重路径。检查模型的`inspect`阶段不读取数据或权重；训练和完整评估需要这些外部资源。验证集为548张、10类、640×640输入。

## 检查模型，不启动训练

在本分支checkout根目录，使用已有dfine环境：

```bash
python -B tools/run_ultimate_ablation.py \
  -c configs/ultimate/g5_q.yml --phase inspect
```

输出组件开关、状态张量数、参数量和训练协议。未传权重时仅为随机构模检查，不代表训练或预训练结果。

## 从共同初值进行独立训练

统一训练协议：120轮、seed0、全局batch16、验证batch32、72轮停强增强、72至120轮余弦降至原LR的0.1、500步warmup、不执行阶段最佳回载。原完整检测损失保持；仅Q采样投影的梯度替换为最终L1+GIoU，其余Q参数用完整监督。

八组使用同一份仅骨干预训练、检测器零更新的初始化，先严格加载1272项共同状态，再装配对应变体；Q内容头使用固定seed0零输出初始化。训练入口拒绝将成熟检测器检查点冒充该初值。

当前已有初始化：

```text
/cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215/weights/initialization.pth
```

单组Slurm入口示例（执行此命令才会提交训练）：先在计算节点可见的共享目录中准备本分支checkout，再从其根目录执行。`SOURCE_ROOT`不能指向仅管理机可见的`/tmp`工作树。

```bash
export SOURCE_ROOT="$PWD"
export CONFIG=configs/ultimate/g5_q.yml
export INITIALIZATION=/cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215/weights/initialization.pth
export OUTPUT_DIR=/cluster/home/zzy/D-FINE/output/ultimate_g5_q_new
sbatch slurm_files/run_ultimate_ablation.slurm
```

只申请一个完整8GPU节点，不指定或排除节点。脚本在同一作业内先执行3步真实AMP/DDP预检，然后以新进程重新加载初值正式训练。预检检查成功更新、必要梯度、Q梯度替换和G5共享路径，训练只接受匹配变体及初始化的预检报告。新输出目录必须不存在。

结果位于`OUTPUT_DIR/results/`：`metrics.jsonl`记录raw和EMA；`best_raw.pth`读取`model`，`best_ema.pth`读取`ema.module`。另外保留逐轮、last检查点、共同配置、组件身份及初始化信息。当前入口只提供新训练，未提供自动恢复／续训命令。

## 独立权重评估

先选择与权重一致的变体，并显式选择权重组件。以保留的完整组合为例，在已分配GPU节点内：

```bash
python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
  tools/run_ultimate_ablation.py -c configs/ultimate/g5_cq.yml \
  --phase evaluate --component model \
  --checkpoint /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/weights/model.pth \
  --output-dir /cluster/home/zzy/D-FINE/output/ultimate_full_eval_new
```

独立Q30.4079则使用`q.yml`、`--component ema`和：

```text
/cluster/home/zzy/D-FINE/desired_results/visdrone_q_sampling_content_ap30.4079_20261215/weights/best_ema.pth
```

评估在消融组装后严格加载状态，不会自动删键或在raw与EMA间回退。完整组合的权重不能直接当作其他组合独立训练的权重。新生成的检查点还包含`ablation_variant`，会额外核对组合身份。

## 原30.5270／39ms部署复现

原入口原样保留：

```bash
bash tools/run_g5_39ms_archive.sh accuracy /tmp/full39ms-accuracy-new.json
bash tools/run_g5_39ms_archive.sh benchmark /tmp/full39ms-speed-new.json
```

它包含该完整模型已验证的部署融合和编译组合。统一消融入口采用常规FP32评估，不自动将完整组合专用部署路径套到其他组合；这里未重新测量各组延迟。

迁移归档目录可设置`G5_39MS_ARCHIVE_DIR`，切换Python可设置`G5_PYTHON`。归档目录需保留`architecture_spec.json`、`evaluation.yml`、`runtime/reference_validation.json`、`weights/model.pth`及配置引用的外部资源。完整归档使用raw/model，独立Q归档使用EMA，二者不可混用。

## 已验证结果与检查点

作业24662通过本分支统一入口分别完成六组548图评估。前五组使用历史独立训练检查点的EMA，12项COCO指标均精确复现；第六组为另一个保留raw检查点。

|配置|权重组件|历史AP|统一入口AP|检查点，相对`/cluster/home/zzy/D-FINE/`|
|---|---|---:|---:|---|
|`g5.yml`|`ema`|30.113588|30.113588|`output/g5_wide_only_full120_20261210/results/best_ema.pth`|
|`cq.yml`|`ema`|30.349415|30.349415|`output/cq_only_full120_20261210/results/best_ema.pth`|
|`q.yml`|`ema`|30.407857|30.407857|`output/q_only_full120_20261210/results/best_ema.pth`|
|`g5_q.yml`|`ema`|30.499133|30.499133|`output/g5_q_full120_20261211/results/best_ema.pth`|
|`g5_cq.yml`，全量训练|`ema`|30.354534|30.354534|`output/g5_wide_evidence_full120_20261209/results/best_ema.pth`|
|`g5_cq.yml`，保留模型|`model`|30.527014|30.532226|`desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/weights/model.pth`|

保留模型普通入口得到的30.532226 AP已由用户接受，继续沿用这份权重。它与原30.527014部署记录采用不同推理路径和图像分组；这里同时保存两个结果，不将差值视为结构收益，也不把原39ms延迟直接标到新评估路径。原比较程序因这组未达到逐项一致阈值而返回非零，六组评估本身均已完成。详细数值和协议差别见[复评报告](ultimate_checkpoint_recheck_results_24662_20261215.md)。

`baseline`、`c`、`g5_c`已有统一配置和局部验证，此次未用可确认的同协议历史检查点复评，表中不填其他训练协议的结果。八种配置可分别从共同初值独立训练，不能只关闭已训练完整模型的组件，就把所得结果当作对应的独立训练消融。

本次复评原始记录位于`/cluster/home/zzy/D-FINE/output/ultimate_checkpoint_recheck_20261215/`，包括`manifest.json`、`results/comparison.json`、各组`evaluation.json`和冻结`source/`。批量复评入口为`tools/verify_ultimate_checkpoints.py`与`slurm_files/verify_ultimate_checkpoints.slurm`，其历史一致性判定保持原始结果。

## 代码位置

- `tools/ultimate_ablation_model.py`：8组合装配。
- `tools/run_ultimate_ablation.py`：共同初值、严格加载、训练、预检、评估和宽带执行上下文。
- `tools/query_ablation_no_g5.py`、`tools/query_g5_ablation.py`：复用此前已实际训练过的Q相关装配。
- `tools/train_g5_wide_evidence_full120.py`：复用动态图像尺寸宽带上下文、闲置编码器冻结和后期LR调度。
- `configs/ultimate/`：公共配置与8组变体；`slurm_files/run_ultimate_ablation.slurm`：单组训练调度入口。

局部构建、前向、训练循环与权重加载验证见[验证记录](ultimate_ablation_validation_20261215.md)；完整精度复评见[作业24662报告](ultimate_checkpoint_recheck_results_24662_20261215.md)。统一入口整理阶段没有新做完整训练，上表是用新分支读取已有权重得到的结果。
