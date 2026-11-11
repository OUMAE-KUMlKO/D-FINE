# G5 B组：原始筛选＋新增辅助监督

用户于2026-11-09批准新增B组，用于区分辅助训练与候选替换的影响。

## 实验定义

- A：原G5，无新增辅助损失；使用作业21261中已有的同协议g5_control。
- B：计算Top1200边界前端及存在性、代表性、关系损失，但decoder输入和encoder检测监督始终采用原始类别分数Top300。
- C：已完成的selection_only组，代表性重排，80轮AP为27.344451。
- B设置 `query_selection_only=true`、`query_force_original_selection=true`；无内容或参考框残差头。
- 三项辅助损失权重保持1、1、0.25，全部原有反向路径保持；不增加detach、不修改全局梯度裁剪。
- 与A/C相同：80轮、seed0、总batch32、6层G5、DDF关闭、FGL=0.15；只加载HGNetv2-B4主干预训练，不恢复检测器checkpoint。
- 相同初始化、优化器、500步warmup、EMA、epoch72增强切换及阶段回载规则；复用原scratch训练入口。
- B只训练一个组，不重复运行A。申请单节点8GPU，不指定或排除节点；等待21261结束后才具备调度资格，保证总并发GPU数不超过8。

## 实施计划

- [x] 在`src/zoo/dfine/boundary_query.py`暴露原始选择开关，复用frontend已有`force_original_selection`接口。
- [x] 在`tests/test_boundary_query_model.py`验证非零评分下仍选择原Top300，encoder输出和query保持原值，辅助损失继续更新评分与共享网络。
- [x] 在`tools/preflight_boundary_query_scratch.py`及其局部测试中验证B组配置和实际原始选择；保留默认模式。
- [x] 新增`configs/dfine/boundary_query_aux_control80/`、单组Slurm脚本，并扩展冻结源准备工具支持`auxcontrol80`。
- [x] 冻结运行源码，执行局部CPU测试和真实数据初始化预检；将GPU三步预检置于正式训练之前。
- [x] 设置Slurm依赖后提交，核实资源、节点约束与作业状态；记录作业号。

## 结果判读

A/B比较新增辅助训练的整体影响；B/C比较改变选择的训练影响，包含encoder监督集合变化。
以相同轮数的AP、AP75、APs曲线和80轮结果为依据。若A自身未复现历史G5，先区分训练协议差异。
本轮不新增损失拆分、梯度隔离、评分校准或其他训练组，不提交git commit。

## 执行记录

运行目录：`output/g5_boundary_aux_control80_20261109/`。作业号 **21283**。
提交依赖：`afterany:21261`，初始状态PENDING/Dependency；21261结束后等待可用GPU节点。
调度器确认NumNodes=1、gres/gpu=8、ReqNodeList/ExcNodeList/Features为空。

- 模型局部测试11项、预检局部测试13项通过，包含非零代表评分下仍保持原选择、辅助共享梯度保留。
- 窄范围代码复核通过；冻结B/C配置仅原始选择开关及输出目录不同。
- 冻结源真实数据CPU初始化预检通过：1263个共有状态张量与G5精确一致；初始pred_logits/pred_boxes最大差均为0；原Top300、query与encoder输出检查通过。
- GPU三步预检尚未执行，将在21283获得节点后运行；通过才启动80轮正式训练。
- 训练入口、损失、优化器及梯度裁剪均未改动；不重复训练A组。

证据：`jobs.json`、`cpu_initialization.json`、`logs/cpu_initialization.log`。
后续GPU预检写入`preflight.json`，正式训练日志为`logs/21283.out`、`logs/21283.err`，
结果写入`results/aux_control/`。本次未提交git commit。
