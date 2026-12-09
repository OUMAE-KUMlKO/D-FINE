# 边界条件逐点内容残差：实现与短预检计划

日期：2026-12-06。承接23757诊断及用户“继续推进”。本轮完成独立候选实现、局部测试、初始完整验证和两步真实AMP/DDP梯度检查；不启动长训练，不commit。

## 目的与范围

23757显示正确E相对匹配置换仅约+0.03～0.04 AP，但E改变会引起内容头输出变化。本候选检验一个不同的内容构造位置：对已有采样点先做边界条件下的非线性向量变换，再使用原注意力权重汇聚。

保留当前已训练的75,936参数内容头，不改变C筛选、首层采样位置、注意力权重、原cross-attention返回值及六层G5。新增旁路放在首层Gate/FFN之后、该层pre-box/G5之前，只更新普通300个query。DDF关闭，原detach及DN入口保持。

## 明确结构

原生首层cross-attention在三个尺度采样[3,6,3]个点，每个head的每点是32维，8个head。复用这些已经读取的特征，不增加grid_sample。

记Gate/FFN输出为q，当前已训练内容头输出为q_old，C证据E为384维，点特征为v_lhp，原注意力权重为a_lhp。新增瓶颈为8维：

```text
c = Linear64→192(concat(GELU(Linear256→32(LN(q))),
                        GELU(Linear384→32(LN(E)))))
c reshape 为 [3尺度, 8head, 8通道]
h_lhp = GELU(A_lh LN32(v_lhp) + c_lh) - GELU(c_lh)
t_lhp = B_lh h_lhp
delta_q = concat_heads(sum_l,p a_lhp * t_lhp)
q_new = q_old + delta_q
```

- A、B按尺度/head独立，尺寸分别32→8、8→32，无偏置；B全零初始化。
- LN均无可学习affine。q/E的条件投影和64→192映射含偏置。
- 新增45,312参数；原内容头继续保留。原注意力权重既不重算、不重归一化，也不经过新的点门控。
- 减去GELU(c)保证零点特征产生零残差，避免退化为不读取图像内容的纯q/E注入。
- 同query的E是所有点的共享实例条件，不声称逐点边界对齐；不将粗框内外解释为前景/背景。
- 零初始化仅保护接入起点，不能保证训练后保护好query。

## 文件与实现顺序

1. 新增`tools/query_boundary_point_content.py`和`tests/test_query_boundary_point_content.py`，先写失败测试，再实现最小模块。
   - 独立采样核心保留点特征和原权重，原输出/三尺度汇聚保持相同算子顺序，仍只有3次grid_sample。
   - bridge继承现有实现，保留`boundary_content.head.*`状态路径；新增`boundary_content.point_head.*`和`point_enabled`。
   - 在旧bridge清空缓存前保存旁路所需局部张量，最后清空全部缓存。使用绑定方法，保证EMA deepcopy不会共享原对象。
2. 新增`tools/preflight_query_boundary_point_content.py`及必要局部测试。
   - 使用单层最佳epoch87 checkpoint的`ema.module`，仅新增point_head状态；其余1284项严格加载。
   - 三个核心函数族：安装并加载固定模型、初始完整验证、两步短梯度检查。复用现有evaluate和原criterion，不调用训练fit。
3. 新增`slurm_files/run_boundary_point_content_preflight.slurm`，在冻结单层源码副本中运行，一个完整8GPU节点，不指定/排除节点。
4. 保存结果与解释到本目录，保留主工作区已有修改。

## 最小充分验证

- 局部：原生核心输出/三尺度内容精确一致，采样次数3；旧头非零时新旁路零初始化仍恒等，DN前缀不变；零点内容输出零；同加权均值但点分布不同可产生不同残差；输出投影及第二步上游条件得到梯度；EMA对象/缓存独立。
- 真实推理：548图的12项指标精确复现AP30.4580086744；首batch旁路ON/OFF预测逐项相同。
- 真实梯度：旧模型参数和BN冻结，仅新增头AdamW、LR1e-4，两步AMP/DDP，使用原完整criterion及aux/DN。首步输出投影梯度非零；第二步A和q/E条件梯度非零；最终L1+GIoU能到达新输出投影；DN前缀不变、梯度同步、零跳步。
- 两步结束即停止，不保存用于后续研究的训练权重，不据此判断精度潜力。

## 后续效果验证边界

如果接入预检通过，后续应比较参数量相同的“逐点非线性后汇聚”与“汇聚后非线性”，两组保留相同旧头并使用相同训练协议。这样才区分处理顺序与新增容量的作用。不要再次用已持续退化的后期微调协议直接给新结构下结论；本轮不决定或启动该训练。

后续的汇聚后对照应保留每尺度/head的原注意力总量m：使用`m * transform(sum(a*v)/m, c)`，m为零时输出零；逐点组为`sum(a*transform(v,c))`。这样比较非线性相对于汇聚的顺序，不额外混入注意力总量变化。本轮不实现此训练对照。
