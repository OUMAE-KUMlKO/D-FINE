# pre定位监督系数0.2的验证

23256确认早期框退化；23257表明直接补回原pre监督未改善AP75，同时实测pre梯度范数约为final的5.4倍。下一步仅改变pre组系数，从1改为0.2，依据训练探针的范数比约0.185取简单固定值，不做验证集系数搜索。

```python
loss = loss_bbox + loss_giou + 0.2 * (loss_bbox_pre + loss_giou_pre)
```

四项是原criterion已经加权的值，final有效权重5/2，pre有效权重1/0.4。完整原criterion、union匹配、normalizer、原detach不变；只训练已有We18,432参数，不增加推理参数或取样。

从source84 EMA重新初始化；seed0、data epoch84、640弱增强、train16/val32、404步、AdamW LR1e-5、WD1.25e-4、clip0.1、AMP256/growth10000、仅We EMA0.99均与23257/23180一致。

新增CLI `--pre-loss-scale 0.2`，默认1保留已实现行为；仅final_pre_boxes目标允许非1系数，拒绝负数及非有限值。metadata记录实际系数和有效pre权重。先8批真实更新检查，再一轮完整验证；比较source、final-only和原pre系数1，重点AP75/APs及raw/EMA方向。

该调整是在检验pre约束是否过强，不把梯度范数匹配当作最优性证明。若仍伤害最终检测，不直接扩大预算。保留source84及23181第6轮最佳权重，短实验跟踪到完成分析；最多单节点8GPU，不限节点，不自动commit。
