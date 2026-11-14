# G5边界检测评分：C先行的80轮续训对照

用户批准直接训练80轮，B/C均从同一归档G5 EMA初始化，先C后B。
基座为`archives/selected_models/README.md`定义的六层固定带宽G5：33 bins、5×7条带、
64通道query门控、logit残差、DDF关闭。不是从主干预训练重新训练，也不加载低权重B模型。

## 两组定义

| 组 | 评分方式 | encoder辅助监督 | decoder query |
| --- | --- | --- | --- |
| C boundary_score | 原类别logit加边界证据经原分类头产生的残差 | 原分类Top1200池 | 300 |
| B pool_control | 原类别logit | 同一规则的Top1200池 | 300 |

候选池保留原Top300前缀，再补900个原分类高分候选。边界前端在stride8特征上采样
四边各3×3点、±4输入像素，投影32通道、沿边聚合、编码后零初始化映射至256维。
增强只作用于评分：`pool_logits + linear(boundary_delta, enc_score_head.weight, bias=None)`。
这与线性分类头读取`memory+delta`等价，同时保证零残差初始logit逐元素保持原值。
一次排序取300个，decoder仍接收原memory与原预测框，无query内容/参考框残差。
采样坐标使用detach的预测框，分类损失不会通过采样坐标调整框头。
无存在性、代表性、关系或独立IoU头，无额外损失类型，无迭代交换。

## 索引与梯度

encoder监督输出为1200个预测，decoder始终为300个。模型提供
`enc_meta['selected_indices']`，形状[B,300]，表示decoder槽位对应的池内索引。
全池encoder匹配在加入decoder跨层匹配并集前，先映射到被选中的decoder槽位，
未选中的池内匹配不进入decoder并集。全池encoder框损失使用其自身Hungarian匹配，
不会把decoder槽位索引错误地用作池内索引。
所有池内分类logit可收到encoder分类监督；框回归仍只监督匹配正样本。
旧模型不提供此元数据时保留原损失行为。

## 训练协议

- 初值：归档`visdrone_g5_ddf_off_seed0_ap28.5186/training/best_stg2.pth`的EMA。
- 每组80轮、seed0、8GPU、总batch32；C完成后B从相同归档初值独立启动。
- 沿用已有G5续训入口的学习率：backbone=1e-5，encoder/decoder/G5=2.5e-5，
  新前端=1e-3；AdamW，非归一化参数weight_decay=1.25e-4，固定学习率。
- EMA decay=.999/warmups=0；AMP init_scale=1024，损失FP32，全局梯度裁剪0.1。
- 沿用归档增强，epoch72关闭强增强和多尺度；本续训入口不进行阶段checkpoint回载。
- 保留VFL=1、L1=5、GIoU=2、FGL=.15、DDF=0。VFL原有匹配IoU监督保留。
- 全部原可训练分支共同更新，原stem/norm冻结设置保留。正式训练不使用GT选择query。
- 单Slurm作业顺序C/B、8GPU，不指定/排除节点，不自动commit。

80轮预算由用户明确选择；这是一组完整模型续训实验，而非此前1153参数头的5轮缓存短训。
C相对B才用于判断边界证据的增量；归档G5仅作为初值/参考，未训练A时不对B−A做严格归因。

## 实施与验收

- [x] 新建评分前端与G5 wrapper，注册模型；测试原始Top300、300唯一索引、内容/参考框保持、
  零初始化和采样框梯度隔离。
- [x] 补齐全池encoder损失索引映射；测试池内索引>299、未入选匹配、选中槽位重排、
  全池匹配框梯度及旧接口保持。
- [x] 冻结归档源码及必要覆盖文件、展开C/B配置；严格加载原G5权重由预检验证。
- [x] GPU预检：同G5初始预测、C/B三步真实batch AMP更新、全池/decoder维度、
  未选分类梯度、新边界分支梯度、DDF=0及有限损失。
- [x] 提交单作业，确认C先进入8卡训练；记录B顺序等待执行及作业状态。

局部验证：模型8项、criterion 3项、预检辅助函数6项，共17项通过；
训练入口/冻结脚本/预检脚本编译、Slurm语法及C/B展开配置一致性检查通过。

实验目录：`output/g5_boundary_score80_20261111`。单个8卡作业`21379`已提交，
顺序为真实数据预检、C 80轮、B 80轮；两组训练分别重新加载归档G5初值。
配置与执行源码固定在实验目录`source/`，启动信息见`submission.json`。

GPU预检通过：C新增29,056参数，B前端0参数；真实2图（672×672、GT数26/37）
两组各3步均成功更新，未选候选分类梯度、原模型与边界分支梯度均通过。
两组初始预测相对原G5最大误差：logit 1.19e-5、框1.79e-7，Top300索引相同。
单卡预检峰值分配显存C 4424MiB、B 4414MiB（不是正式batch/多尺度峰值）。
C正式8卡训练前在548张验证图的初始AP为28.518593，与归档G5对齐。
详细记录见实验目录`preflight.json`及`results/c_boundary_score/initial_metrics.json`。
作业21379已处于RUNNING；C的epoch0/step0真实训练损失30.72705，
AMP scale1024且`optimizer_updated=true`。B在C完成后于同一作业内启动。

2026-11-12更新：C已完成80轮，最佳AP29.1115305（第42轮）。用户要求改用更强G5基座，
作业21379已取消，B停止于已完成6轮、最佳AP28.7712184，全部既有产物保留。
后续实验见[g5_boundary_score80_strong_g5_20261112.md](g5_boundary_score80_strong_g5_20261112.md)。
