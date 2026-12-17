# 原anchor与预测框中心的一点语义信息对照

24990广资格确认监督没有带来实用收益，不继续换同一输入的评分目标。缓存按真实encoder anchor网格核对：原pool小目标匹配中22.53%为anchor在GT外而coarse中心在GT内；广资格extra成功恢复的小目标中为43.28%。中心到GT中心均距，前者4.292→2.203像素，后者5.141→2.628像素。encoder memory已融合空间信息，几何错位并不证明其没有语义，需实际信息对照。

在原C已计算的stride8 projection32特征图上，每个pool候选额外读取一个双线性采样点。anchor组读原encoder anchor中心，center组读原coarse预测框中心；两组采样图、数量、头和监督相同，只改读点位置。每图额外1,200个点，相比原C四边3×3共43,200点；这是采样数量比较，不是速度结论。复用现有C投影，不新增图像投影卷积、stride4分支或切向结构头。

新增头输入原fusion32、无仿射LN(memory256)、无仿射LN(point32)，共320维，经320→32→1，末层零初始化，10,305参数。原Cmax加scalar只决定选集；原pool类别logits、候选粗框、memory与原Q边界证据不变，新选集按原content/ref/Q证据同步gather。原完整Q与六层共享宽带G5保持、300query、DDF关闭。headOFF旁路额外一点读取。

只训练新头，原检测器/C/BN全部冻结，两臂同初始化，唯一监督为原pool Hungarian及完整proxy VFL。FP32、seed0/data epoch85、globalbatch16、AdamW1e-3、wd0、clip1。两步真实DDP预检丢弃后fresh200步，100/200完整548图评估，初始及末OFF12项精确复现源EMA AP30.354534。记录采样数、原投影调用数、原anchor至coarse中心距离、点特征范数及新输入梯度；不把更少的loss当作检测提升。

局部验证真实像素中心采样/停止输入梯度、真实10305参数头零初始化/新增point输入列梯度、一次原C投影加一次额外采样、完整tuple同步、anchor与coarse重合时两组完全一致。source继承24990修复版。一个完整8GPU节点、不指定或排除节点；Luna每十分钟查看、其余休眠。无commit。

center若在两评估点不优于anchor和源，结束这个具体中心点输入设置，不扫采样点数/偏移/头宽。达到约+0.15 AP/+0.10 APs且方向一致才做进一步确认，不能仅因几何对齐有依据便启动长训练。

已提交24997：`/cluster/home/zzy/D-FINE/output/c_center_information_pair_20261217/`，冻结副本4项测试通过。
