# B组辅助损失降权重实验

用户于2026-11-10批准将B组三项辅助损失统一乘0.1，启动同协议80轮训练。

## 实验定义

唯一训练变量为`BoundaryQueryCriterion`权重：存在性1→0.1、代表性1→0.1、关系0.25→0.025。
保留`query_selection_only=true`和`query_force_original_selection=true`；原始类别Top300同时用于decoder输入及encoder检测监督。
保持全部辅助梯度路径和全局梯度裁剪0.1，无内容/参考框残差头；不调整排序公式中的0.5。

沿用B组相同初值、seed0、batch32、80轮、主干预训练、500步warmup、EMA及epoch72阶段规则。
不加载任何训练后的检测器checkpoint。对照为已有A组最佳AP28.385504与原权重B组27.432017。
第20/40轮可比较同轮趋势，正式比较完成80轮的AP/AP75/APs及最佳AP对应checkpoint。

## 实施与验证

- 新配置：`configs/dfine/boundary_query_aux_control80/aux_control_lowweight.yml`。
- 冻结准备协议：`tools/prepare_boundary_query_run.py --protocol auxcontrol80_lowweight`。
- 复用单B组Slurm脚本及原训练入口，不新增或重复训练A/C组。
- 核对冻结有效配置：相对原B仅三个权重和输出目录变化；检查实际criterion的损失及梯度缩放。
- 作业内执行原始Top300、共享初值及三步真实batch GPU预检，通过后进入正式训练。
- 单节点8GPU，不指定或排除节点；提交时检查现有作业以保证同时最多8GPU。

运行目录：`output/g5_boundary_aux_control_lowweight80_20261110/`。
作业号 **21317**，已获调度，单节点8GPU，ReqNodeList/ExcNodeList/Features均为空。
不提交git commit。

## 验证记录

冻结配置相对原B仅三个辅助权重及输出目录变化；模型、criterion、训练入口和预检代码与原B一致。
从冻结配置构建的实际criterion权重为0.1/0.1/0.025，基础检测权重保持VFL=1、bbox=5、GIoU=2、FGL=0.15、DDF=0。
使用原有数值夹具检查：三个辅助loss及对应logit梯度均精确为旧值乘0.1且非零，基础检测loss/梯度不变。
证据为运行目录的`configuration_check.json`及`criterion_weight_check.json`。

作业内先运行三步GPU预检，再运行8卡训练。启动及预检状态见`jobs.json`、`preflight.json`；
日志见`logs/21317.out`、`logs/21317.err`，训练结果写入`results/aux_control/`。

GPU三步预检已通过：三次optimizer更新成功，原始Top300与encoder输出检查均通过。
已进入8卡正式训练，首步loss=49.31958、裁剪前grad norm=14.69415、AMP scale=1024，optimizer更新成功。
正式训练effective_config确认三项辅助权重为0.1/0.1/0.025。
