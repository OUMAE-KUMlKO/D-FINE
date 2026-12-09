# 最终框＋pre框定位监督单变量实验

## 依据

23256固定GT诊断确认23181后期小目标pre及首层G5框退化，最终高质量小目标也受损；分类分数没有同步明显退化。最佳权重则允许早期轻微让步换取最终收益，所以需要直接检验增加pre约束的利弊，不能预先认定约束越强越好。

## 方法

仅将训练目标由最终框两项改为四项原已加权loss：

```python
loss = losses['loss_bbox'] + losses['loss_giou'] \
     + losses['loss_bbox_pre'] + losses['loss_giou_pre']
```

每阶段原L1/GIoU权重为5/2，返回值已加权，不再次乘权重。pre两项只包含普通300query，不加入`_dn_pre`。完整原criterion仍执行；pre和final使用相同`indices_go`和`num_boxes_go`，不改union匹配或归一化。

原初始参考detach保持：pre直接监督沿“采样投影We→首层采样坐标→cross-attention→冻结pre_bbox_head→pre框”训练We。它与23179打开初始参考到后续解码的梯度不同。没有新增预测头、参数、采样次数或推理开销。

## 最小验证

1. 局部测试确认目标仅含四项，不包含辅助、分类或DN项；loss字典保持原样。
2. 8个真实batch，同源权重/RNG比较final-only和final+pre；记录final/pre梯度范数、余弦及实际小步更新，确认其他状态不变。所有探针更新丢弃。
3. 用原union固定配对和normalizer比较更新前后pre/首G5/final框；按source最终IoU分组，不重新匹配或按更新后的IoU换组。
4. 数值/梯度检查通过后训练1轮，和已完成23180 final-only、23179-A原全loss的一轮结果比较。raw为主、EMA辅助，完整AP/AP50/AP75/APs均记录。源模型、第6轮最佳候选均保留。

## 不变协议

从source84 EMA重新初始化，仅We18,432参数可训练，其余C/G5/BN全部固定。seed0、data epoch84、640弱增强、train16/val32、404次更新、AdamW LR1e-5、WD1.25e-4、clip0.1、AMP256/growth10000、仅We EMA0.99。原参考detach、300query、DDF关保持不变。这样可复用已有同预算对照，不引入从best6重建优化器的混杂。

训练前全12指标应复现源；训练后暂时恢复源We再评估，核验变化仅来自该投影。若pre修复但最终定位/检测受损，不能称为成功；依据实际梯度占比和几何取舍再决定下一步，不先搜索损失权重。

最多一个8GPU节点，不指定/排除节点。短实验跟踪到完成并分析；不自动commit。
