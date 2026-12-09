# AP30.5270 / 39ms版本归档（2026-12-09）

归档分支：`archive/g5-wide-ap305270-39ms`。文件归档：`/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209/`。

## 模型和部署身份

- 权重复制自`output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth`，保存为`weights/model.pth`，必须读取`model`，不是EMA。
- C一次筛选、首层空间采样及75936参数内容重构、300query、六层G5、每边33候选、64维证据和DDF关闭保持。首层G5采用2px宽带、128query分块编码，后五层共享门控前证据，各层独立门控、评分和边界分布修正。
- 部署启用已有support/zero、scalar-valid、解码复用、固定参考几何缓存；encoder部署融合62模块、完整G5采样后计算段编译、HGNetv2骨干Conv/BN融合80模块。
- 通道裁剪、切向汇聚前移、候选读取编译、小helper编译、概率省略和compact geometry均关闭。源码快照包含研究工具，但保留配置只开启上述已验证组合。
- AP30.527014153 / AP50 51.069790111 / AP75 30.554619227 / APs21.136504081；完整548图验证已通过。
- 两次独立测速均值38.943273和39.967452ms，相对各次较快原部署基线降时15.924%和13.564%。RTX3090、4张固定原生图、640/batch1、FP32无TF32、前向+GPU后处理，每配置600计时样本。复测P90为41.343794ms，因此平均达到40ms以内，不代表每次推理均低于40ms。编译准备、读图、CPU预处理和H2D不计入稳态延迟。

## 独立归档内容与复现

`source/`保存23925已验证源码；`weights/`保存完整raw checkpoint；`annotations/`保存train/val标注；`evaluation.yml`指向归档标注；`evidence/`保留23924/23925/23926原始精度、计时、环境和日志；`runtime/reference_validation.json`只将参考记录的checkpoint字段重定位到归档副本，原记录另行保留。图像数据与Python/CUDA环境仍使用现有安装。

`validated_inference_variant.json`中的嵌入model_spec固定真正加载的raw/model。`architecture_spec.json`保留原EMA架构及祖先路径字符串，以满足既有`paired_model_spec`来源检查；祖先路径仅作字符串校验，不读取旧EMA文件。不要直接拿这份架构spec当作模型加载配置。

在归档分支checkout根目录，或文件归档的`source/`根目录，运行同一入口；它自动使用当前checkout源码，并显式传入raw/model权重：

```bash
bash tools/run_g5_39ms_archive.sh benchmark /tmp/g5-39ms-speed-new.json
bash tools/run_g5_39ms_archive.sh accuracy /tmp/g5-39ms-accuracy-new.json
```

输出必须是新文件。GPU复评/测速须使用已分配的计算节点；此处不会自行提交训练或调度作业。完整运行入口包含必需的runtime contexts，仅加载pth不能得到39ms路径。

## 是否需要从头训练

这次39ms提速本身不需要重训。Conv/BN部署融合根据原参数换算，G5编译段保留原运算目标，没有新增需要学习的参数。

当前30.5270权重来自共享G5完整训练所得EMA，再对宽带结构做一轮适配（checkpoint epoch=0，completed_epochs=1，data_epoch=87）。因此，若要把最终宽带共享结构作为论文的完整训练结果，建议另做同协议的全量训练；这与验证部署融合是两件事。完整训练期间保持可训练的原模块，训练完成后再应用本归档的编译与Conv/BN融合。本次归档不启动训练。

归档验收及Git提交身份见`metadata/archive_validation.json`和`metadata/git_archive.json`。研究分支的工作文件与已有暂存状态保持原样。
