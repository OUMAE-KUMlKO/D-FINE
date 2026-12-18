# C优化本轮迭代索引

### 25135 图间分数校准

[完整对照与分类结果](c_scene_confidence_20261218.md)。W1 tiny 达到 30.625968 AP、21.270576 APs，主要增量来自 truck 和 motor。只用 encoder 五项统计的 W1 native 已有 30.627215 AP、21.270233 APs。加入 C 边界统计没有独立的 APs 收益。S_202 的两组 APs 都提高约 0.022，但 AP 和 AP75 均下降。两份权重六项召回均未变化，保留 W1 native 作为图间校准备选，不据此长训。

### 25126 W1 共享六项系数配对续训

[交叉评估与结果](c_w1_admission_pair_20261218.md)。第 202 步新 C 训练和推理得到 **30.63284 AP、30.71753 AP75、21.20530 APs**。相对未续训 W1 直接启用新 C，AP +0.02826、AP75 +0.06517、APs −0.04275。第 404 步相同对比分别为 +0.01036、+0.03263、−0.10528。控制推理策略后，训练使用新选集的额外 APs 仅 +0.00356 和 −0.00047。保留未续训 W1 共享系数方案为小目标主方案，S_202 作为总 AP 和 AP75 备选，不按该方式启动长训。

### 25121–25123 无 GT 入选与排序达到 30.6 AP

[完整对照与推理入口](c_wide_transfer_20261218.md)。W1 是原归档的来源权重 `g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth` 的 `model`，同权普通入口 30.532226 AP。六项可靠性用于 C 入选和末端排序，W1 入选、E86 排序为 **30.607854 AP**，相对同权原模型 +0.075628 AP、+0.078440 AP75、+0.105340 APs。两处共用 W1 系数为 **30.604580 AP、30.652367 AP75、21.248043 APs**。推荐后一组作为单套系数方案。两者均为单次前向 300 个 query，评估时只输入图像。

独立列报 E86 原训练第 86 轮 EMA 的结果。原始为 30.354534 AP，25103 的 E86 系数双阶段方案为 30.49053 AP。上面的 30.60 使用 W1，并非在 E86 上获得约 0.25 AP 提升。原部署融合速度与精度口径不变。

### 25102–25108 分层 C 后续验证

保留本地提交 `15aa772` 的分层选择与最终六项可靠性排序。相对同权重的已提交方案，[25103、25104、25107 提前将六项读出用于 C 竞争](c_prior_admission_20261218.md)在 E86、L85 提高 0.01232、0.00781 AP。新增七个时点平均 AP +0.00972、AP50 +0.03118、AP75 −0.00234、APs +0.00639，仅一个时点 AP75 提高。暂不合入，不据此启动新长训。

[25102 逐边特征与分组拟合](c_rank_profile_20261218.md)、[25105 上位者概率与第二个保留候选](c_owner_probability_20261218.md)、[25106 场景相对尺度](c_scene_scale_20261218.md)、[25108 按类别读出](c_class_readout_20261218.md)均未支持替换已提交设计。

### 25056–25077 分层 C 与第二阶段续训

12 月 18 日，[25077 分层 C 第二阶段长训及复现入口](c_level_prior_stage2_20261218.md#25077-完成结果)已完成。第 85 轮 EMA 的分层选择加六项排序取得 30.47181 AP、30.59300 AP75、21.07361 APs。相对原始第 86 轮 30.35453 提升 0.11727 AP。第 92 轮 APs 为 21.24236。[25076 原权重直接启用同一策略](c_query_prior_20261218.md)为 30.47821 AP、30.61224 AP75、21.15177 APs。主要收益来自选集与排序，未证实额外训练本身改善峰值。归档 30.5270 另计。

本阶段记录依次为 [25056 重置优化器的适应对照](c_level_adaptation_20261218.md)、[25069 补入竞争](c_entry_competition_20261218.md)、[25070–71 实例判别](c_identity_graph_20261218.md)、[25072–73 评分参数的跨轮次验证](c_score_time_20261218.md)、[25074 配对续训](c_level_resume_20261218.md)及 [25075–76 可靠性读出和复核](c_query_prior_20261218.md)。

### 25055 及以前

截至 12 月 18 日，优先保留 [25052 分层竞争选择及 25055 批量入口](c_level_selection_20261218.md)。第 86 轮原 EMA 相对变化为 AP +0.080382、AP50 +0.260059、AP75 +0.023611、APs +0.115649。相对 25047 static，AP −0.001816、AP75 +0.035630、APs +0.006453。第 80、90 轮迁移时 AP75 也高于同轮 static。按图拆分，B 组 AP75 仍比原始低 0.011620，未启动长训。

独立入口为 `tools/c_level_selection.py`，冻结目录为 `/cluster/home/zzy/D-FINE/output/c_level_selection_20261218/source/`。默认使用[随代码保存的 25047 系数](../../configs/query_research/c_level_static_risk_25047.json)，也可传入冻结目录中的 `readout.pt`。原有 static 入口不变。25051 逐边位置交接、25054 额外内容头均无稳定收益，25055 省略读出降低 AP75。

25050 已验证[可撤销的独立推理入口](c_redundant_slots_20261217.md#25050-批量推理复核)，源文件和读出冻结于 `/cluster/home/zzy/D-FINE/output/c_static_selection_20261217/source/`。全部 164,400 个位置与 12 项指标精确复现 25047，未修改默认模型。两半验证图的 AP 均提高，AP75 一正一负。

前项 [25047 static 竞争选集](c_redundant_slots_20261217.md)。25048 同权重复核 12 项精确。第 86 轮 EMA 从 30.354534 到 30.436732 AP，AP50 +0.264551、AP75 −0.012019、APs +0.109196。25049 只读迁移至同次训练第 80、90 轮，相对各自原始模型 AP +0.066798、+0.075138，APs +0.068610、+0.109008。第 80 轮 AP75 仍有下降。没有长训练。25048 unique 得到当前这组更高的 APs 21.086876，整体 AP 和 AP75 均低于 static。

复现入口为 `/cluster/home/zzy/D-FINE/output/c_coverage_risk_20261217/` 的 `source/tools/evaluate_c_coverage_risk.py`、`results/readout.pt` 第一列及 `results/report.json`。static 只在训练图学习重叠项被移出后的覆盖风险，推理只读原 C 内部量，无 GT。仍以原第 86 轮 EMA 为基准。当前为冻结检测器评估，未把调研 hook 接入常规训练和部署。

25020、25038、25040 的[定位诊断与结果](c_terminal_residual_20261217.md)未支持长训练。单独改变坐标基准使原命中小目标末框四边误差下降，APs 却下降 0.147249。真值尺寸分组中的正向效果未能用预测粗框尺寸复现。停止该门控。

25011 后的[离线方向诊断](c_reference_response_20261217.md)显示，按图等量随机取已覆盖项，缓存 APs −0.03641。对小目标，RGB 法线对比度和最终分类置信变化识别定位是否改善的平衡准确率分别为 49.95% 与 50.98%。暂不继续基于这两种信号的参考框门控或蒸馏。

前项 [25011 选择性参考框修正](c_reference_response_20261217.md)，学习组 −0.001386 AP、−0.023460 APs，低于等数量错配。GT 事后选择实际前向 +0.179972 AP、+0.221450 APs，不能部署或据此长训。前项 [25007/25010 C 参考框响应](c_reference_response_20261217.md) 实测梯度末点相对源 +0.003031 AP、−0.036075 APs，停止该设置。

前项 [25006 候选组成拆分](c_precision_challenge_20261217.md)，GT 指定位置单换参考框 +0.048284 AP、+0.080985 APs、+0.072992 AP75。只换内容为负。无 GT 直接坐标投票的缓存检验未通过，不做 GPU 重放。

前项 [25005 已覆盖小目标的精确定位挑战者](c_precision_challenge_20261217.md)。GT 辅助整项替换 AP75 +0.053151，APs −0.047770；补充 AP75 −0.075018，APs +0.016174。均不支持训练。后续固定 365 项拆分内容与位置。

前项 [25003 四边读点](c_edge_readout_20261217.md)，相对源 +0.012328 AP、+0.007235 APs。前项 [25002 同伴偏置](c_peer_prior_20261217.md) 200 步相对源 +0.000727 AP、−0.000856 APs。两项均停止该设置，不长训。

前项24997：单点从anchor移到coarse中心，200步相对anchor仅+0.0044 AP/+0.0040 APs，100步AP略低，停止此设置。补做24669缓存重组，固定ON选集、共同query恢复OFF框和分数会降低AP/AP75/APs，不做统一隔离。详见[结果及下一步对照](c_peer_prior_20261217.md)。

前项24990（COMPLETED，4分12秒，退出0）：固定原teacher、同9281头，pool proxyVFL对照加0.1广资格确认scalar排序，各200成功零跳步。256图去重extra确认17项通过门槛；正式8278 proposals/6662 extra，自身确认954/432，保护拒427/179，最终527/253。confirmed200 AP30.365076/APs20.969679，相对源+0.010542/+0.004468，但相对control−0.004465/−0.006773，100步亦不优，停止不延长/扫权重/长训。预检第2步1个extra两项梯度均推升分数，score norm rank0.075324/VFL0.048510不是参数比例，不能泛化全部候选。初始/OFF12及原state精确；旧scoring_intervention=false字段不表示关头，独立head标志及实际评估均为ON。24989仅因冻结head不接受normal参数在28秒构造失败、零更新；只删无关传参与补生产构造测试，旧source保留。下一步拟CPU检查anchor位置与粗框中心错位，尚无新GPU。详见[c_broad_confirmed_pair_results_24989_24990_20261217.md](c_broad_confirmed_pair_results_24989_24990_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_broad_confirmed_pair_retry_20261217/`。

前项24987（COMPLETED，51秒，退出0）：原EMA零更新、保留24968 qualified身份后扩大GT辅助候选资格。GPU原后处理缓存CPU COCO评估原12全部exact；broader AP30.599257/APs21.259770，相对源+0.244723 AP/+0.294559 APs，AP75+0.068480。潜在2660/all、2399/small，实际2566/all、2308/small；原qualified587small保留，实际extra1721small自身预算覆盖成功134，qualified自身220。合法out不足丢94extra/all；全small覆盖@.5新增429/损失17、净+412，@.75净+66。联合交换覆盖非一对一召回/AP分解，该GT辅助构造非部署方案/理论上界。后续固定teacher广资格confirmed短试24989构造失败、24990完成，未优于对照，见上。详见[c_broader_swap_oracle_results_24987_20261217.md](c_broader_swap_oracle_results_24987_20261217.md)及[CPU AP](c_broader_oracle_ap_20261217.json)，目录`/cluster/home/zzy/D-FINE/output/c_broader_swap_oracle_20261217/`。

前项24984（COMPLETED，55秒，退出0）：原EMA零训练，只对C已选但同pool base max Top300未选的query注入memory+boundary_delta，α固定1。ON AP30.330754/APs20.944306，相对源−0.023780/−0.020905，AP75−0.093154，停止此选择性传递、不扫α。实际gate72112/164400次query，平均131.591/图、最多213；非gate入口exact不代表最终预测不变。OFF原12及548缓存/pool/refs/Q证据/state精确，各mode排除4padding。前置CPU分析的3816固定匹配子组正向关联没有转化AP；不能把3816分析项与72112门控query混为一谈，旧全300delta统计也不是实际门控输出变化。后续广资格oracle24987已完成，见上。详见[c_promoted_content_transfer_results_24984_20261217.md](c_promoted_content_transfer_results_24984_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_promoted_content_transfer_20261217/`。

前项CPU补充：24968保存的GT辅助oracle预测已按原COCO评估协议重建AP，见[脚本](c_qualified_oracle_ap_20261217.py)及[JSON](c_qualified_oracle_ap_20261217.json)。使用保存的GPU Top300索引，不做CPU重新选集、无模型前向。original AP30.354534/APs20.965211；oracle AP30.487672/APs21.102350，相对original+0.133137 AP/+0.137139 APs，但AP75−0.020535。这只是该特定GT辅助构造的AP，不是理论上界或可部署方案。原11项指标逐位一致，AP/APs精确；APm的CPU重建差为+9.6523e-7百分点，故JSON的original_metrics_exact=false，未宣称12项全精确。该差在明确记录的raw1e-7重建容差内，容差只用于缓存CPU重建，不用于放宽模型复现；缓存不足以唯一定位差异来源。后续24972缓存子组检查及仅C新增入选项内容传递24984已完成，完整AP/APs下降，见上；未重复全体注入。

前项24983（COMPLETED，3分53秒，退出0）：同初始化18497参数邻居头，真实最近同C类已选邻居local对照图内同类打乱shuffled，唯一原pool proxyVFL监督，各200成功零跳步。local100相对源+0.013049 AP/−0.004162 APs，200−0.007543/−0.021626、AP75−0.113236；200相对shuffled−0.028171/−0.028180。初始及末OFF12精确、原state冻结、score/proxy重算误差0。末批有效邻居19009，打乱16926个ID，中心距均值真实0.141676/打乱0.484673，确实破坏空间对应；local该批原pool损失较低不等于检测更好。停止此context设置，不扩头/扫参/延长。后续24968缓存oracle AP的CPU重建已完成：原11项精确、APm有明确微小差异及容差，详见上；未启动GPU。详见[c_neighbor_context_pair_results_24983_20261217.md](c_neighbor_context_pair_results_24983_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_neighbor_context_pair_20261217/`。

前项24982（COMPLETED，36秒，退出0）：固定24975相同32训练图，原模型无head、零更新，逐个独立插入qualified漏选候选，9次/6图，其中small7次/4图。7small目标原生最终匹配cost均下降、无旧预算覆盖loss；新增@.5覆盖3次/@.75为1次，均来自图1144的独立试验，不是联合交换/32图AP。small仅1项两端margin有效，成本改善可能来自几何而分类代价变差（如3904/GT74），不能把cost下降当检出收益。7/7small反馈与24969blind方向相同，不能只改这套标签重复200步。原32基线预测/pool/GT/GPUtop300精确、1284state冻结、Q/G5和override检查通过。后续等结构真实/打乱邻居上下文短配对24983已完成，未获检测收益，见上。详见[c_targeted_swap_results_24982_20261217.md](c_targeted_swap_results_24982_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_targeted_swap_20261217/`。

前项24981（COMPLETED，1分06秒，退出0）：同feedback200头按原C预测类别对pool1200残差减均值，零训练548图。centered AP30.084505/APs20.601968，相对源−0.270029/−0.363243，相对global−0.071283/−0.085714；原/global12精确、全state冻结、各mode排除4padding。同类分数差最大误差9.54e-7；类间均值方差占总残差方差的逐图比例均值19.44%，不是AP解释比例。仍移出31586项（57.639/图），减少改动未改善检测。停止本类别均值中心化设置，不延长，不宣称类别偏移唯一原因。补充CPU精确缓存：cutoff同类proposal在413图中仅触及4图/4个不同small GT，固定跨类最高分在548图中仅触及7图/7个不同GT，两组不重叠；全pool固定匹配有587个合格漏选small。24960/24968原缓存精确对齐，临时统计无新增文件；当前proposal机会窄，GT粗框资格潜力不是AP上界。详见[c_class_center_replay_results_24981_20261217.md](c_class_center_replay_results_24981_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_class_center_replay_20261217/`。

前项24980（COMPLETED，1分06秒，退出0）：同24979 feedback200头零训练比较original/global/local，各548图。original30.354534/APs20.965211、global30.155788/20.687681均12精确；local30.356774/20.968448，相对源仅+0.002239 AP/+0.003237 APs，不能当有效提升。global全548图累计移出35688项（65.124/图），移出原C前100/200/250为147/8991/20419；残差每图signed mean均值−1.173719、去均值std均值0.630370、range均值3.043445，并非纯共同平移。local413个可行pair接受122项，至少299tuple精确；各mode排除4padding、全state冻结。停止当前global head及延长，local仅恢复损失。后续类别残差中心化单规则零训练24981已完成，精度进一步下降，见上；未使用class quota/GT频率加权，不支持将类别偏移认定为唯一原因。详见[c_local_action_replay_results_24980_20261217.md](c_local_action_replay_results_24980_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_local_action_replay_20261217/`。

前项24979（COMPLETED，4分48秒，退出0）：原模型全冻、9281独立头，原pool proxy VFL对照实际交换标签softplus，均200成功零跳步。100步feedback AP30.318279/APs20.884811，200步30.155788/20.687681；200步相对源−0.198746 AP/−0.277530 APs，相对control−0.213754/−0.288771。初始及双方末headOFF12精确、原全state冻结。反馈累计2238对：1082换入/1140保留/16tie，2222有效标签；覆盖保护46次，其中16次否决代价改善。训练probe@.5新增23/丢25、@.75新增23/丢23，含标out交换，不能当最终收益。末步rank0残差绝对均值1.1951/最大2.61084且有梯度，但未量去中心化标准差，不能据此断言排名变化幅度。停止本设置、不延长；后续零训练动作范围复评24980已完成，local基本恢复global损失，但相对源无实用提升，见上。详见[c_actual_swap_feedback_pair_results_24979_20261217.md](c_actual_swap_feedback_pair_results_24979_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_actual_swap_feedback_pair_20261217/`。

前项CPU诊断：对24975已有32图实际交换预测计算固定GT的focal集合代价，见[c_swap_set_objective_stats_20261217.json](c_swap_set_objective_stats_20261217.json)。64端点CPU Hungarian与原GPU缓存匹配一致，首图背景项加匹配修正分解误差0，原matcher的epsilon数值差约2.48e-8。局部23对中原梯度对新代价的方向判断仅13/23（56.5%，多数52.2%）；604和3904仍呈现代价下降但覆盖丢失，不能把失败单归因于VFL软标签漂移。增加allGT原预算覆盖@0.5/0.75零损失保护后，实际反馈标签为10对换入、13对保留，否决1个原代价改善交换；这10对没有覆盖得失，只说明反馈非空。后续[实际交换反馈配对短试](c_actual_swap_feedback_pair_plan_20261217.md)24979已完成，反馈组AP/APs下降，见上；该试验未使用替代梯度。

前项24977（COMPLETED，4分19秒，退出0）：原模型全冻、同初始化9281独立排序头，proxyVFL对照仅direct task gradient。100步task−control−0.044839 AP/−0.040571 APs；200步−0.040695/−0.053758，task−源−0.025687/−0.042516。两臂8rank各200成功零跳步，初始/末headOFF12精确、原全state冻结、同权桥ON/OFF预测精确、分数重算误差0；累计2,254次task pair。任务头末步rank0训练批残差绝对均值0.1458377、最大0.496699，确实更新；不能仅归因为24976的pool损失压制。停止当前surrogate训练，不延长/扫权重/长训。后续24975缓存focal集合代价CPU分析及24979实际交换配对已完成，见上；不能将失败单归因于VFL软目标漂移。详见[c_independent_selection_gradient_pair_results_24977_20261217.md](c_independent_selection_gradient_pair_results_24977_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_independent_selection_gradient_pair_20261217/`。

前项24976（COMPLETED，4分09秒，退出0）：只训练原C评分20,832参数，原全poolVFL对照局部桥最终任务梯度，各200成功零跳步。100步task−control−0.003465 AP/−0.000751 APs；200步仅+0.000189/+0.000842，task−源−0.026226/−0.006995，未获明确收益，不延长本设置。8rank通过，初始12精确、非C参数BN冻结、同权桥ON/OFF预测精确、重算误差0；训练累计2,270次active pair。预检两步task/pool logit范数比分别约1.105%/0.2633%，不是参数梯度比例，弱logit信号也未证明唯一失败原因。后续冻结原C、已有9281独立score残差头direct task gradient配对24977已完成，未获收益，见上；不是final-quality标签监督。详见[c_local_selection_gradient_pair_results_24976_20261217.md](c_local_selection_gradient_pair_results_24976_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_local_selection_gradient_pair_20261217/`。

前项24975（COMPLETED，39秒，退出0）：32图/32对/零更新的完整content+ref+Q证据选择梯度诊断，原pool/证据/状态、零前向及α1对旧实际swap均精确，Q/G5计数通过。动态最终三loss方向一致率71.875%高于多数56.25%，但image604（pairIoU0、g=−0.18434主要来自ref）强烈主导；去掉该例仅作敏感性分析，Pearson由0.976降至0.34866，动态总差由−0.0098769变+0.00168973。梯度建议换入17对虽有13项动态loss改善，small@.5覆盖仍0增/2失、@.75为0增/1失。IoU>0的23对方向69.565%（多数52.174%）、Pearson0.6110；建议换入9对中7改善/2恶化，但small@.5无得失、@.75失1。IoU0的9对梯度L1为0.194477，相交23对仅0.0012685，不能按loss下降或相关性宣称检测收益。不直接长训、不做跨位置梯度桥；后续GT-free实际重叠局部域IoU>0的200步配对24976已完成，保留C全pool正监督、不扫阈值，但未获明确AP收益，见上。所有正负零记录保留。详见[c_selection_gradient_probe_results_24975_20261217.md](c_selection_gradient_probe_results_24975_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_selection_gradient_probe_20261217/`。

前项CPU诊断：548图缓存检查未匹配候选的代表性缺口，见[脚本](c_unmatched_representative_gap_stats_20261217.py)及[JSON结果](c_unmatched_representative_gap_stats_20261217.json)。原最终漏覆盖的7,334个小目标中，741个存在未选、未匹配且自身最大IoU归属该GT、IoU≥0.5的候选；再要求C主类正确后剩340个GT/376个候选。其中IoU与GT类概率同时不劣于原匹配候选的数量为0，原已覆盖小目标对应数量也为0。可比缓存字段逐位核对，最终覆盖使用保存的GPU Top300及每类100限制；不支持据此更换正例身份或扩充正例，停止此方向。本结论不等价于Hungarian在最终检测效用上最优，也不证明所有未匹配候选无用。无GPU、无训练。

前项24973（COMPLETED，3分54秒）：相同9,281参数独立选择头，class_vfl与全pool类别无关quality_vfl配对，各200成功零跳步。100步quality−class为+0.006337 AP/+0.012390 APs；200步为−0.007910/+0.014957，quality−源仅+0.007097 AP/+0.026198 APs且AP75−0.060029，未达继续门槛。8rank预检/训练通过，初始12和双方末点OFF12精确，原参数BN冻结、原pool/匹配目标一致、分数及proxymax重算误差0，新头两层有梯度。监督目标/类别维数/负项与梯度幅度不同，不比较loss大小宣称学习改善，也未证明高质量漏选改善。停止当前设置，不延长/扫参/长训。详见[c_pool_quality_pair_results_24973_20261217.md](c_pool_quality_pair_results_24973_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_pool_quality_pair_20261217/`。

前项CPU标量代理监督诊断：见[脚本](c_scalar_vfl_class_conflict_stats_20261217.py)及[JSON结果](c_scalar_vfl_class_conflict_stats_20261217.json)。多类proxy VFL存在4,187项类间梯度方向冲突，其中已选4,115、未选72；未选且q≥0.5的1,309项冲突为0。改为类别无关标量监督时，3,540项由proxy推动下降转为上升，但未选仅39项、平均q=0.2563。该问题属于新增shared-scalar评分头承受多类代理监督，不是原10类C本身存在shared-scalar结构缺陷，也不能解释高质量漏选。后续相同9,281参数头的class VFL/quality VFL短配对24973已完成，未达到继续标准，见上；尚未证明漏选改善。两种监督的类别维数、负项与梯度幅度都可能变化，不能伪称只改变梯度方向。

前项CPU预筛：固定概率margin规则（sigmoid top1−top2，保留C类别纠正）已在548图缓存完成，缓存核对精确；见[脚本](c_probability_margin_selector_stats_20261217.py)及[JSON结果](c_probability_margin_selector_stats_20261217.json)。小目标粗框IoU≥0.5覆盖19,151→17,868（−1,283），C类别正确的小目标固定匹配入选19,080→17,654（−1,426）；全目标对应30,873→29,331（−1,542）和29,522→27,805（−1,717）。每图平均替换62.17个候选，移除固定匹配候选4,178项、加入524项。被移除且C类别正确的小目标匹配候选1,801项，其平均粗框IoU为0.5607、C最大类别概率0.3347、margin为0.0422；低margin不能直接当作无用候选。停止该固定margin规则，不进行GPU AP评估；上述粗框/固定匹配代理变化不能称作AP下降。下一步仅CPU检查独立标量头接受多类proxy VFL时是否发生类间梯度抵消，这与extra900负项数量问题不同；尚未训练，也没有确认有效的新方法。

前项CPU诊断（无GPU任务、无训练）：已用24960缓存完成原C pool1200的selected300/unselected900 VFL正负项分解，见[脚本](c_pool_vfl_budget_stats_20261217.py)及[JSON结果](c_pool_vfl_budget_stats_20261217.json)。extra900负项占全部负项数量75.40%，但仅占负项loss的7.08%、负项logit梯度L1的8.42%、完整pool logit梯度L1的4.12%；不支持仅凭数量直接降低负项权重。未选且IoU≥0.5的1,309个匹配正项全部满足GT类概率p<IoU目标q，原VFL均推动该类logit上升。另有259个未选匹配正项p>q，其中194个梯度推动下降、65个梯度为零；q=0时positive weight=0，不能把p>q全部算为受抑制。第一图与真实criterion的loss逐位一致，logit梯度最大误差9.31e-10；以上是logit层统计，不是模型参数梯度。下一步仅在已有缓存上做CPU单规则概率margin选择统计（sigmoid top1−top2，保留C类别纠正）；尚无GPU任务、新结构或训练。

前项24972（COMPLETED，56秒）：原第86轮EMA零训练、固定α=1，仅将C评分特征memory+boundary_delta传为detached query初值。OFF精确复现12指标和548图预测/固定pool匹配；ON AP30.237894/APs20.821404，相对OFF−0.116640 AP/−0.143807 APs，AP50−0.237663、AP75+0.061422。原评分/选集/参考框/Q证据与参数BN保持；delta/memory范数比均值0.241910、前后内容余弦0.970836，评分特征核对最大误差5.722e-6通过1e-5检查。停止α1直接传递，不扫α/延长/长训；不能泛化所有内容重构失败。历史仅暂不采用，本次补充实测兼容性证据。后续CPU VFL正负项分解已完成，见上；不支持仅凭数量降低负项权重。详见[c_score_content_transfer_results_24972_20261217.md](c_score_content_transfer_results_24972_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_score_content_transfer_20261217/`。

前项24971（COMPLETED，51秒）：548图原始/24968 oracle 记录全字段精确，raw+LQE质量标量精确还原最终logits、原模型冻结。218个小目标oracle进入候选在最终全局Top300失败，其中raw仍排除194，仅24进入全局、17满足每类预算；原始选择固定框用raw分数替代最终分数，小目标受限覆盖@0.5新增85/损失102、净−17，@0.75净−69，全目标净−123/−172；oracle小目标净−6/−71。LQE不是主要解释，不移除/调节LQE，不计算AP、不训练。后续固定α=1内容传递兼容性探针24972已完成，结果见上。详见[c_oracle_score_split_results_24971_20261217.md](c_oracle_score_split_results_24971_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_oracle_score_split_20261217/`。

前项24970（COMPLETED，1分37秒）：四步/64图预检执行检查通过，但无确认信号，`checks_passed=true / passed=false / no_confirmed_signal`，正式200步正常跳过、更新数0；两臂各4步预检更新已丢弃。每臂计划pair按步0/2/1/2，共5项，几何全部通过，预算内GT类输出0，原GT损失0，confirmed0；其排序梯度全0，blind后三步有非零梯度。初始12、原冻结、双前向原pool/evidence、同RNG均精确，actualscore/proxy误差0，节点6项含CUDA测试通过。没有100/200评估、没有新增AP或有效新头。仅说明该64图5项probe无确认，不能否定全数据可用性，未细分类别/排序/每类cap也不能归因为LQE。停止当前硬确认设置，不换seed/跳数据/放宽阈值强行训练；后续缓存分析及零训练分数拆分已由24971完成，见上。详见[c_confirmed_missed_ranking_preflight_results_24970_20261217.md](c_confirmed_missed_ranking_preflight_results_24970_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_confirmed_missed_ranking_pair_20261217/`。

前项24969（COMPLETED，4分04秒）：原模型全冻结、9,281参数独立选择头配对，各200成功零跳步。100步ranking−control为+0.003764 AP/+0.002344 APs，200步转为−0.019113/−0.020184；ranking−源为−0.004105/−0.008942，control−源仅+0.015008/+0.011242。初始12、双方末点OFF12、全部原参数/BN精确，actualscore/proxymax重算误差0；ranking190/200步有pair、累计1,522次，信号确实生效。停止当前合格候选rankloss与独立头设置，不扩头、扫LR/权重、延长或长训。后续硬确认方式24970仅执行预检，因无确认信号跳过正式训练，见上。详见[c_independent_missed_ranking_pair_results_24969_20261217.md](c_independent_missed_ranking_pair_results_24969_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_independent_missed_ranking_pair_20261217/`。

前项24968（COMPLETED，48秒，退出0）：GT辅助合格漏选候选替换oracle，零更新，节点4项含CUDA测试全通过。全548图缓存/冻结/原pool证据精确、零交换32图精确，padding4排除。交换696候选（587小目标），小目标正确类别Top300/每类100覆盖@0.5新增230、损失6、净+224，@0.75净+49；被干预587目标中208获得正确覆盖，其中进入候选自身207。其他小目标+22/−6，不能声称原好query绝对不受影响。结果证明oracle下存在选择空间，不是AP/独立召回，也未证明可训练头能实现；后续独立评分短试24969已完成，未达标，不直接长训。24967仅因CPU/CUDA索引设备错误30秒失败，原source/日志保留；24968只修设备并补CUDA测试，规则未改。详见[c_qualified_swap_oracle_results_24967_24968_20261217.md](c_qualified_swap_oracle_results_24967_24968_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217/`。

前项24966（COMPLETED，3分38秒，退出0）：仅训练原C评分MLP的20,832参数，原VFL与原VFL+0.1合格漏选排序两组各200成功、零跳步。100步ranking−control为−0.011732 AP/−0.009653 APs；200步−0.002261/−0.012967，ranking−源模型−0.028675/−0.020804。初始12指标精确，其余原参数/BN精确、重算误差0；ranking在189/200步有全局pair，累计1,544次、均值7.72，监督确实生效但无检测收益。pairs随模型变化，不能用两组loss差值宣称同目标学习改善。停止该loss，不扫权重、不延长、不长训。后续GT辅助候选进入decoder只读oracle由24968完成，不是性能模型。结果见[c_qualified_missed_ranking_pair_results_24966_20261217.md](c_qualified_missed_ranking_pair_results_24966_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_qualified_missed_ranking_pair_20261217/`。

前项24965（COMPLETED，40秒，零更新）：548真实图pool/GT/selection精确、首batch32图OFF最终预测精确。小目标粗框新增924、损失260、净增664；新增组中765项（82.79%）原本已被原最终框几何覆盖。类别符合GT、Top300、每类100、IoU≥0.5下，新增组最终净增14，但全部小目标19,241→19,241（新增169/损失169）；IoU≥0.75净增51。大部初始改善原decoder已能恢复，并有损失抵消；不是AP分解，不证明所有适配无效。停止当前几何头路线，不启动decoder适配/长训；继续优化的授权有效，本次证据不足以支持适配。后续缓存检查C未选pool固定正候选与最终漏检的重合，促成24966短配对。4个padding差异单列，真实图断言未放宽；不能把最大logit差0.392510称为细微舍入或声称定位了CUDA算子。结果见[c_coarse_geometry_transfer_results_24964_24965_20261217.md](c_coarse_geometry_transfer_results_24964_24965_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_coarse_geometry_transfer_retry_20261217/`。

24964诊断失败保留（TIMEOUT，10分09秒，无报告）：4个补齐图在batch size1下的pool身份与缓存首次batch size4版本不同，其他rank等待至超时。修复仅将padding移出正式统计并单列差异，真实548图检查不变，24965完成；原失败源码、日志、manifest保留。计划[c_coarse_geometry_transfer_plan_20261217.md](c_coarse_geometry_transfer_plan_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_coarse_geometry_transfer_20261217/`。

前项24963（COMPLETED，2分34秒）：复用C原384维证据的1540参数有界四边几何头，固定原pool匹配L1/GIoU、仅新头200次成功更新，零跳步。100步相对原始−0.064206 AP/−0.013976 APs；200步+0.000489 AP/−0.033041 APs，未达标。selected300小目标IoU≥0.5初始覆盖19,151→19,815、净增664项，但没有最终精度收益；OFF12及原参数/BN精确保持。这是改变参考框的候选几何初始化，不能混作纯C重评分收益；ON native300覆盖也使用修正框。停止此冻结头设置，不长训、不延长、不扫LR或扩头。后续恢复关系诊断已由24965完成，见上；未实施decoder适配训练。结果见[c_coarse_boundary_geometry_results_24963_20261217.md](c_coarse_boundary_geometry_results_24963_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_coarse_boundary_geometry_20261217/`；原计划和32图CPU oracle依据保留于[c_coarse_boundary_geometry_plan_20261217.md](c_coarse_boundary_geometry_plan_20261217.md)及`c_coarse_geometry_error_stats_20261217.json`。

前项24962（COMPLETED，31秒）：固定32训练图的1,008个小目标在IoU≥0.5下，full/pool/selected覆盖751/734/724；全有效粗框也无覆盖257项，池截断损失17项，池内筛选损失10项。不扩大池、不重设pool入口；后续缓存中心/尺寸误差分析促成上述24963短验证，没有长训。该几何结果不是AP，不能单独归因bbox head或否定C优化余地。详见[c_encoder_pool_ceiling_results_24962_20261217.md](c_encoder_pool_ceiling_results_24962_20261217.md)，输出`/cluster/home/zzy/D-FINE/output/c_encoder_pool_ceiling_20261217/`。

前项已完成：24961（COMPLETED，3分59秒），切向结构/均值复制两组各200次成功更新、零跳步。structured末点相对原始−0.005667 AP/+0.041618 APs、AP75−0.119533；相对pooled仅+0.013320 AP/+0.003580 APs。原模型冻结、OFF12精确、梯度及原采样计数检查通过，但未达标；不延长、不扩头、不长训。结果见[c_tangent_structure_pair_results_24961_20261217.md](c_tangent_structure_pair_results_24961_20261217.md)，目录`/cluster/home/zzy/D-FINE/output/c_tangent_structure_pair_20261217/`。结论不外推为切向结构永远无用。

24960后的已选固定匹配缓存检查不支持取消粗IoU监督：小目标可恢复且最终类别正确的1,527项中，原VFL压低GT类分数的比例37.13%，未恢复组37.50%；恢复组平均梯度仍推动分数上升。没有启动one-hot目标实验。统计见`c_coarse_target_recoverability_stats_20261217.json`及同名脚本，不外推未选候选或单独归因于G5。

用户授权：持续做必要诊断和短验证；出现明确值得长训练的结果后启动长训练并结束工作。不得为启动长训而把微小、偶然或仅少掉点的差值说成稳定提升。

所有有效实验保留完整新G5+C+Q、300query及DDF关闭。24681至24695的统一短试起点是23934第86轮EMA，AP30.354534/APs20.965211；它不同于归档30.5270 raw。24701改用第59轮结束的raw模型，恢复原优化器、AMP与SyncBN，起点AP28.145178/APs18.906010，用于检查训练中期的响应；不能直接与前述后期指标比较。归档模型与远程final消融分支未修改。下表Δ均为百分点。

| 作业 | 改动/验证 | 末轮ΔAP / ΔAPs | 结论 |
|---|---|---:|---|
| 24681 | 冻结检测器，32维边界证据独立33参数标量头，200步 | +0.00575 / −0.00356，相对同权重OFF | 不长训 |
| 24683 | 加入候选memory，9281参数联合标量头，200步 | +0.06816 / +0.03526，相对OFF | 弱正，未达标 |
| 24684 | 改为9578参数类别感知残差头，200步 | +0.01466 / −0.01016，相对OFF | 不长训 |
| 24685 | 32训练图，未选候选在两种同伴上下文的信息诊断 | 不适用；无更新 | 随机probe在IoU0.5没有新增对应覆盖，不做随机探索训练 |
| 24686 | 24683同设置延长至1200步，约3轮但只更新小头 | +0.03192 / +0.02078，相对OFF | 前200精确复现；更多训练未扩大收益，停止该设置 |
| 24688 | C评分MLP梯度隔离32图诊断 | 不适用；无更新 | C梯度精确保留，native分类梯度明显改变 |
| 24689 | 原native VFL＋只更新C评分MLP的C VFL，完整模型200步配对 | −0.03919 / −0.02700，相对control | AP75正但总AP/APs负，不长训 |
| 24690/24691 | 恢复C边界梯度后的检查及8图数值测量 | 不适用；无更新 | 24690逐元素断言失败后取消；24691测得原梯度重复误差同量级 |
| 24692 | 完整检查重试 | 不适用 | 旧Bash空数组启动失败，模型未运行 |
| 24693 | 有上限的整体相对误差准则，32图重新检查 | 不适用；无更新 | 通过，C梯度保留且没有分类分支泄漏 |
| 24694 | 保留C边界学习、隔离原分类分支，200步配对 | −0.06597 / −0.01133，相对control | 不长训，停止这两个解耦设置 |
| 24695 | 原始384维边界证据＋候选语义的独立质量头，200步 | +0.04104 / +0.01564，相对OFF | 未达标，不继续扩充该冻结头 |
| 24701 | 中期raw恢复原训练状态，原native VFL＋保留边界梯度的独立C VFL，200步配对 | +0.61103 / +0.42873，相对control | 100步AP负，200步相对起点AP仍−0.04356；换seed及恢复EMA确认，不直接长训 |
| 24705 | 同一中期raw/原训练状态，seed1、计划400步，恢复原EMA | 仅200步：raw +0.03954 / +0.15056；EMA +0.01960 / +0.01871 | 第316步日志非有限数值序列化失败，最终TIMEOUT；400步缺失，修复后原设置重跑 |
| 24709 | 24705原协议重跑，仅修复预期非有限梯度范数的日志编码；400步成功、零跳步 | raw +0.61355 / +0.17302；EMA +0.00422 / −0.01230 | raw两组均低于起点、EMA无一致收益，不长训；200步未精确复现24705，首步loss相同但梯度范数已有微差，见[结果](c_midstage_decoupled_confirm_results_24709_20261215.md) |
| 24816 | 冻结检测器，stride4与同源池化stride8证据头，各200步成功、零跳步 | fine −0.02553 / −0.02178；coarse −0.03227 / −0.02044，均相对原始OFF | 两评估点均低于原始参照；fine相对coarse末点AP仅+0.00673、APs负，不延长、不长训，见[结果](c_fine_boundary_information_pair_results_24816_20261217.md) |
| 24960 | 无训练反事实：C只按原encoder主类别对应的校正分数排序，完整548图 | −0.24076 / −0.36087，相对原Cmax | 固定匹配入选项减少458、小目标IoU0.5覆盖减少151；停止此限制、不扫惩罚，见[结果](c_native_class_ranking_results_24960_20261217.md) |
| 24961 | 原C切向样本结构与切向均值复制对照，各36,896参数头、200步；无新增采样 | structured −0.00567 / +0.04162；pooled −0.01899 / +0.03804，均相对原始OFF | 相对新增对照仅微弱优势，未达原始净收益标准；不延长、不扩头、不长训，见[结果](c_tangent_structure_pair_results_24961_20261217.md) |
| 24962 | 固定32图，全encoder有效粗框/原pool1200/selected300只读几何覆盖 | 不适用；小目标IoU0.5覆盖751/734/724 | full也无257项，池截断17项；不扩大池或重设入口，继续缓存误差分析，见[结果](c_encoder_pool_ceiling_results_24962_20261217.md) |
| 24963 | 原C证据1540参数候选几何头，固定原pool匹配L1/GIoU，原模型冻结、200成功零跳步 | +0.00049 / −0.03304，相对原始OFF | 初始小目标覆盖净增664，但最终精度未达标；OFF12精确，不长训、不延长、不扫LR/扩头；仅诊断原decoder恢复关系，见[结果](c_coarse_boundary_geometry_results_24963_20261217.md) |
| 24964 | 几何改善到最终覆盖的只读诊断；padding图缓存身份断言失败 | 不适用；TIMEOUT、无报告 | 保留失败记录，padding单列后由24965重试；不放宽真实图检查 |
| 24965 | 548图几何转化诊断，零更新；真实图精确、4padding单列 | 不重算AP；小目标最终类别/Top300/每类100覆盖@0.5净0、@0.75净+51 | 初始新增924项中82.79%原已最终几何覆盖，损失抵消；停当前几何头路线、不做decoder适配/长训，见[结果](c_coarse_geometry_transfer_results_24964_24965_20261217.md) |
| 24966 | 只训练原C评分20,832参数；原VFL与加0.1合格漏选排序配对，各200成功零跳步 | ranking−control −0.00226 / −0.01297；ranking−源 −0.02868 / −0.02080 | 两点评估均未优于control/源，监督非空且有梯度；停止该loss、不扫权重/延长/长训，见[结果](c_qualified_missed_ranking_pair_results_24966_20261217.md) |
| 24967 | 合格候选交换oracle首次运行，CPU/CUDA索引设备不匹配 | 不适用；30秒FAILED，无报告 | 执行错误不能判断模型；原失败源码保留，设备修复及CUDA回归后24968重试 |
| 24968 | GT辅助交换696候选（587小目标），548图只读oracle，零更新 | 不计算AP；小目标受限覆盖@0.5净+224、@0.75净+49 | 选择空间存在，但非AP/独立召回、未证实可学习；轻量独立评分支路短试待设计，不直接长训，见[结果](c_qualified_swap_oracle_results_24967_24968_20261217.md) |
| 24969 | 原模型全冻、9,281参数独立选择头；代理VFL与加0.1合格漏选排序配对，各200成功零跳步 | ranking−control −0.01911 / −0.02018；ranking−源 −0.00411 / −0.00894；control−源 +0.01501 / +0.01124 | 排序收益未持续，双方OFF12精确；停该头/损失设置，不扩头/扫参/延长/长训，见[结果](c_independent_missed_ranking_pair_results_24969_20261217.md) |
| 24970 | 单候选试放入blind/confirmed，4步64图预检后正常跳过200步 | 不适用；只有初始复现，无训练后AP | 每臂5项几何通过但预算确认0，检查通过/科学信号未通过；丢弃预检更新，停硬确认、不改seed/数据/阈值强行训练，见[结果](c_confirmed_missed_ranking_preflight_results_24970_20261217.md) |
| 24971 | 原始/oracle选择下，固定最终框拆分raw分类分数与LQE标量，548图零更新 | 不计算AP；raw相对最终分数小目标受限覆盖净−17/−69（IoU0.5/0.75） | 218个全局预算失败候选中raw仍排除194，去LQE没有净覆盖收益；不改LQE、不训练，见[结果](c_oracle_score_split_results_24971_20261217.md) |
| 24972 | 原权重零训练、α=1传递C评分特征到query初值，OFF/ON各548图 | ON−OFF −0.116640 AP/−0.143807 APs，AP75+0.061422 | OFF12及548预测/匹配精确，评分/选集/ref/Q证据冻结；停直接传递、不扫α/训练，不外推全部内容重构，见[结果](c_score_content_transfer_results_24972_20261217.md) |
| 24973 | 同9281参数头，多类proxy VFL与全pool类别无关质量VFL，各200成功零跳步 | quality−源+0.007097 AP/+0.026198 APs；quality−class−0.007910/+0.014957 | 初始/末OFF12精确、原状态冻结、梯度有效但未达门槛；停止设置、不延长/扫参/长训，见[结果](c_pool_quality_pair_results_24973_20261217.md) |
| 24975 | 32图硬前向/三tuple梯度与ε±/完整交换对照，零更新 | 不测AP；动态loss方向71.875% vs多数56.25%，但建议换入组small覆盖@.5为0增2失 | 不相交大幅样本主导；不跨位置桥接/长训，仅拟IoU>0局部域200步配对验证AP，见[结果](c_selection_gradient_probe_results_24975_20261217.md) |
| 24976 | 原C20,832参数全poolVFL与局部桥最终任务梯度配对，各200成功零跳步 | task−control+0.000189 AP/+0.000842 APs；task−源−0.026226/−0.006995 | 2,270次active pair、同权桥预测exact，但无明确收益；不延长，logit梯度比例不能当参数比例，见[结果](c_local_selection_gradient_pair_results_24976_20261217.md) |
| 24977 | 原模型全冻、同9281头proxyVFL对照task-only直接梯度，各200成功零跳步 | task−源−0.025687 AP/−0.042516 APs；task−control−0.040695/−0.053758 | 2254次pair、头确实更新、末OFF12精确；停当前surrogate，不延长/扫权重，仅CPU检查已有交换objective，见[结果](c_independent_selection_gradient_pair_results_24977_20261217.md) |
| 24979 | 原模型全冻、同9281头proxyVFL对照实际交换反馈，各200成功零跳步 | feedback−源−0.198746 AP/−0.277530 APs；feedback−control−0.213754/−0.288771 | 2238对/2222有效标签、46覆盖保护、OFF12精确；停止不延长，下一步零训练比较局部与全池动作，见[结果](c_actual_swap_feedback_pair_results_24979_20261217.md) |
| 24980 | 同feedback200头original/global/local零训练548图 | local−源仅+0.002239 AP/+0.003237 APs；global−源−0.198746/−0.277530 | global每图换65.124项，local只122图交换；残差非纯平移，local无实用提升；停global头，见[结果](c_local_action_replay_results_24980_20261217.md) |
| 24981 | 同feedback200头按原C类均值中心化，零训练548图 | centered−源−0.270029 AP/−0.363243 APs；centered−global−0.071283/−0.085714 | 类均值方差比例19.44%、仍每图换57.639项，停此设置不延长；CPU固定proposal补漏潜力窄但非AP上界，见[结果](c_class_center_replay_results_24981_20261217.md) |
| 24982 | 原模型固定32训练图，9个qualified候选逐项独立交换，零更新 | small7/4图，cost7/7下降，预算覆盖@.5新增3/@.75新增1、零丢失 | 非AP/非联合收益；7个small标签同24969blind，不能据此重复200步，见[结果](c_targeted_swap_results_24982_20261217.md) |
| 24983 | 等18497参数local/shuffled邻居头，原proxyVFL，各200成功零跳步 | local−源−0.007543 AP/−0.021626 APs；local−shuffled−0.028171/−0.028180 | 邻距0.141676 vs0.484673、OFF12精确；停止不扩头/扫参/延长，下一步CPU oracle AP，见[结果](c_neighbor_context_pair_results_24983_20261217.md) |
| 24984 | C新增入选query选择性α1内容传递，零训练548图 | ON−源−0.023780 AP/−0.020905 APs，AP75−0.093154 | 实际72112 gate不同于3816固定匹配分析项；非gate入口/原状态精确，停止不扫α，见[结果](c_promoted_content_transfer_results_24984_20261217.md) |
| 24987 | 保留qualified身份、补广资格候选的GT联合oracle，零更新548图 | 相对源+0.244723 AP/+0.294559 APs，AP75+0.068480 | 原12全exact；实际2566交换/2308small，small预算覆盖净+412；非部署或上界，见[结果](c_broader_swap_oracle_results_24987_20261217.md) |
| 24989/24990 | 固定teacher广资格确认，proxyVFL对照加0.1真实scalar rank，200步 | confirmed−源+0.010542 AP/+0.004468 APs；−control−0.004465/−0.006773 | 17extra信号通过、527确认pair、OFF12精确；不优对照，停止不延长；构造失败source保留，见[结果](c_broad_confirmed_pair_results_24989_24990_20261217.md) |
| 24997 | 原C投影图单点，anchor与coarse中心，各200步 | center−源+0.0250 AP/+0.0144 APs，AP75−0.0147 | center相对anchor仅+0.0044/+0.0040，不长训，见[结果](c_peer_prior_20261217.md) |
| 25002 | 固定选集，首层自注意力读取原类别与 C 类别同伴偏置对照，各200步 | boundary−源 +0.000727 / −0.000856 | 两时点 AP/APs 均未优于 native，见[结果](c_peer_prior_20261217.md) |
| 25003 | 24963 冻结几何位移只重采样 C 排名，按面积互换对照 | aligned−源 +0.012328 / +0.007235 | 相对互换 +0.011780 / +0.010534，覆盖−15，见[结果](c_edge_readout_20261217.md) |
| 25005 | 同一组 GT 辅助更准候选，替换原命中者或占用备用位置 | 替换−源 −0.023949 / −0.047770；补充−源 −0.000857 / +0.016174 | 365 项原覆盖分别损失 124、4，见[结果](c_precision_challenge_20261217.md) |
| 25006 | 25005 同一 365 项 GT 干预，拆分参考框、空间输入、memory | 参考框 +0.048284 / +0.080985；框及 Q 证据 +0.049643 / +0.078490；内容 −0.026632 / −0.034964 | 保留原命中者内容，仅作机制诊断，[结果](c_precision_challenge_20261217.md) |
| 25007/25010 | 参考框改动按初始等量响应或实测最终响应估计几何梯度 | response−源 +0.003031 / −0.036075，AP75 −0.034462 | 修正 25007 首步前的模块传参后成功，200 步不长训，[结果](c_reference_response_20261217.md) |
| 25011 | 训练集一次拟合条件启用 24963 修正，面积错配与 GT 事后选择对照 | learned−源 −0.001386 / −0.023460；GT−源 +0.179972 / +0.221450 | 资格与数量不能解释收益，方向信号弱，见[结果](c_reference_response_20261217.md) |
| 25020 | 三类边界输入直接回归最终误差，early 与 split | 最佳 C split +0.007589 / −0.000320 | 更细分辨率无明显增益，[结果](c_terminal_residual_20261217.md) |
| 25038 | 内外方向与无符号幅度对照 | 方向组 +0.019374 / −0.005280，AP75 +0.042403 | 未改善 APs，[结果](c_terminal_residual_20261217.md) |
| 25040 | 24963 位移分别进入首层位置与坐标基准 | attention −0.076229 / −0.131313，coordinate −0.070227 / −0.147249 | 两路位移部分抵消，单独干预均降，[结果](c_terminal_residual_20261217.md) |
| 25045 | 双重叠竞争、等数末位与原粗框竞争 | coarse +0.066687 / +0.078236，AP75 −0.037635 | 确认换出谁有影响，额外几何头无明显优势，[结果](c_redundant_slots_20261217.md) |
| 25046 | 每组保一个备选与按排名保护 | backup +0.015331 / +0.005881 | 缩减替换损失主要收益，原同伴的分数变化重要，[结果](c_redundant_slots_20261217.md) |
| 25047 | 固定补入者，静态独占覆盖风险与实际替换风险 | static +0.082198 / +0.109196，response +0.054852 / +0.080706 | 保留 static 继续研究，[结果](c_redundant_slots_20261217.md) |
| 25048 | 固定移出者，另拟合候选实际命中和独立命中 | unique +0.067578 / +0.121665，AP75 −0.030684 | APs 略高，AP、AP75 未优于 static，[结果](c_redundant_slots_20261217.md) |
| 25049 | 按风险与独立价值确定每图替换量，迁移核对 | 86 轮 joint +0.014585 / +0.028401 | 数量过度压缩，停止动态规则，static 跨时点 AP 和 APs 正，[结果](c_redundant_slots_20261217.md) |
| 25050 | 独立批量 static 推理入口 | +0.082198 / +0.109196 | 成员及次序零差异，12 项精确、撤销恢复，[使用方法](c_redundant_slots_20261217.md#25050-批量推理复核) |
| 25051 | static 保留者与移出者两套边界证据确认，逐边替换 | donor 对 static −0.005684 / +0.007566，AP75 −0.020249 | 停止直接换边，[结果](c_static_precision_20261217.md) |
| 25052 | 按上位者、上位者来源层、全图决定跨层优先的范围 | level 对原始 +0.080382 / +0.115649，AP75 +0.023611 | 固定补入，提高定位，[结果](c_level_selection_20261218.md) |
| 25053 | 第 80、90 轮 EMA 固定 level 规则 | 分别 +0.070423 / +0.061745 和 +0.128142 / +0.123783 | AP75 对同轮 static 均提高，非独立种子，[结果](c_level_selection_20261218.md) |
| 25054 | level 上位者加自身或移出者内容残差，200 步 | donor 对 level +0.007499 / −0.001080，AP75 −0.013275 | 不保留头，[结果](c_level_selection_20261218.md) |
| 25055 | level 批量入口，省掉层内或全部拟合读出的对照 | level 12 项和选集精确，省掉读出 AP75 −0.046957 | 保留分层规则与风险读出，[用法](c_level_selection_20261218.md#25055-结果与入口) |

冻结头类试验预先目标：AP约+0.15且APs约+0.10、两个后期评估点方向一致，再做针对性确认；不是统计显著性声明。完整模型配对还须区分相对control改善与相对起点下降。所有失败与较弱结果均保留，不只选峰值。

后续无训练诊断24747已完成（46秒）：`/cluster/home/zzy/D-FINE/output/c_tangent_contamination_20261215/`，固定32图。755个实际干预小目标匹配候选中，定向屏蔽使正确类排名105.24→110.11、正确且入选数量623→617；随机对照均值107.41、623.33。结果不支持据此增加切向注意力头。详见`c_tangent_contamination_results_24747_20261216.md`。其后的stride4新增信息检查24816也已完成，未达到继续训练条件。

24816已完成：`/cluster/home/zzy/D-FINE/output/c_fine_boundary_information_pair_20261216/`，冻结原第86轮EMA检测器，fine/coarse两臂各16,416参数头均完成200次更新、零跳步。100/200步两组AP、APs均低于原始OFF，原检测器状态及两组OFF的12指标精确保持；头有非零梯度及残差，实际评分与重算评分一致，但没有转化为精度收益。不延长或长训此设置，结论不推广为stride4信息永远无用。详见[c_fine_boundary_information_pair_results_24816_20261217.md](c_fine_boundary_information_pair_results_24816_20261217.md)。

各实验目录均在`/cluster/home/zzy/D-FINE/output/`：`c_quality_rank_head_20261215`、`c_joint_quality_rank_head_20261215`、`c_class_quality_rank_head_20261215`、`c_candidate_exploration_20261215`、`c_joint_quality_extended_20261215`、`c_decoupled_score_pair_20261215`、`c_boundary_decoupled_score_pair_20261215`。具体计划、结果文档同在本目录，以作业号命名便于对应。

补充CPU缓存分组：C开启后10类小目标的粗框几何覆盖均增加；最终类别一致Top300覆盖的得失不随训练频次单调变化。缓存缺少C池分类logits，最终输出类别份额也不能当作C类别预算。因此未采用基于频次的C重加权或类别配额，不因某个尾类下降就另加超参数。

2026-12-17：24960单一无训练反事实已完成（COMPLETED，1分21秒）。原12指标精确复现、冻结及排序不变量通过，但原类别约束使AP30.354534→30.113778、APs20.965211→20.604345。原入选且主类一致的128,442个候选全部保留；共同匹配query最终类别正确数增加25，仍不足以抵消换入换出带来的损失。停止此限制，不扫描惩罚强度；不将结果推广为C所有类别翻转均正确。目录`/cluster/home/zzy/D-FINE/output/c_native_class_ranking_20261217/`，详见[c_native_class_ranking_results_24960_20261217.md](c_native_class_ranking_results_24960_20261217.md)。
