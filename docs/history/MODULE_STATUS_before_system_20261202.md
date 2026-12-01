# 历史快照：不作为当前运行指令

当前入口见 [整体系统说明](../SYSTEM_PRODUCTION.md)。以下仅保留原始决策记录。

# 模块状态与迭代记录

2026-11-29 stable/微小拆除更新验收：公共时序融合修复重复日期、缺席质量、持续跨度、不可观测中断与前后确认。固定4窗学习诊断和三组各3000步训练完成，全部896窗及36个持续序列组审计通过。单期presence研究候选已注册并独立调用，新后端完整计数一致，组合stable F1由50.03%至53.39%，微小拆除命中105至93/849，不晋升事件模型。47项相关代码回归通过。SN7元数据像元间距约3—4.8米，不能作为亚米微小建筑验收；唯一交付记录见[本次更新](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/STABLE_TINY_UPDATE_20261129.md)。

2026-11-28 整体收尾：SCanNet普通/一致性两组10000步完成，独立复算和新后端各1200窗口计数完全一致。新建F1 74.14%/74.60%，拆除55.18%/50.77%，一致性拆除退化，不晋升。SECOND监督语义和几何重叠诊断修复接入；候选专用推理入口、配置及F盘权重归档完成，统一模型注册表登记为validation_candidate。60项代码回归通过，正式基线哈希不变。当前整体结论与使用入口以[整体集成与收尾](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/SYSTEM_INTEGRATION_20261128.md)为准；下方记录为历史实验状态。

2026-11-28 私有末级500→2000步两组续训v4启动。旧CUDA插值反向导致双恢复差异超容差，已在私有FPN验证确定性反向并共同用于两组：原前向逐位一致，CPU梯度参考通过，两组501步重复差异均0。原模型冻结，500步起点指标待正式重放，尚无续训效果结论。见[TEMPORAL_PRIVATE_ENCODER_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRIVATE_ENCODER_20261128.md)。

2026-11-28 私有末级1024窗500步对照完成并审计通过：可训练组相较冻结组拆除F1 22.12%→24.35%，持续漏判44.34%→42.59%，跳变20.34%→19.91%，stable区域误报3784→3134；新建30.98%→30.10%，stable基本持平略降。不晋升，下一步预定两组恢复至2000步的同预算续训，尚未启动。见[TEMPORAL_PRIVATE_ENCODER_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRIVATE_ENCODER_20261128.md)。

2026-11-28 私有末级64窗两组500步完成并审计通过：解冻组TRAIN新建/拆除89.78%/91.86%，验证21.42%/7.60%，优于同期冻结组15.66%/6.45%，但仍低于短训起点，不采用。下一步扩大至原1024窗进行同预算匹配对照，尚未启动；详见[TEMPORAL_PRIVATE_ENCODER_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRIVATE_ENCODER_20261128.md)。

2026-11-28 私有编码器末级对照启动：同64 TRAIN窗，两组各500步，唯一变量为单期私有layer4是否可训练；原student、早期编码器与原变化特征保持冻结，BN运行统计固定。GPU初始输出完全一致、梯度/更新与冻结检查通过；正式短训进行中，尚无效果结论。见[TEMPORAL_PRIVATE_ENCODER_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRIVATE_ENCODER_20261128.md)。

2026-11-28 存在一致性5000步及16检查点审计完成：新建36.75%、拆除22.48%、stable54.06%，跳变20.25%但持续漏判48.49%；共同漏检比例23.54%→24.52%，不采用。本轮及此前区域/片段加权均未获得整体收益，下一步转回私有编码器末级表示能力对照，尚未启动。见[TEMPORAL_PRESENCE_CONSISTENCY_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRESENCE_CONSISTENCY_20261128.md)。

2026-11-28 存在一致性对照v1启动：未加权终点GT替换诊断同样显示presence直接差分误报严重。保持原变化分类权重，仅对两期GT同为背景/建筑的位置增加0.5概率MSE，真实变化与未知不施加该项梯度。CPU作用域检查及GPU双恢复通过（参数差异7.26e-8，源权重未变），从1000步起点至5000步正式进程启动，效果待验证。见[TEMPORAL_PRESENCE_CONSISTENCY_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRESENCE_CONSISTENCY_20261128.md)。

2026-11-28 小片段加权5000步完成且16检查点核验通过：新建35.10%、拆除19.81%、stable53.60%，均低于未加权5000步，不采用。分层回放计数精确复现；小片段命中增加有限且误报增加。候选两期presence直接差分产生大量假变化，已启动未加权模型同口径扩展诊断，继续定位存在分支与状态头错误。见[TEMPORAL_COMPONENT_WEIGHT_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_COMPONENT_WEIGHT_20261128.md)。

2026-11-28 小片段监督对照v2启动：区域加权5000步未改善，896窗口回放及669变化片段分层完成。TRAIN拆除像素中6753/11116来自大于256像素片段。新实验从相同亮度1000步起点至5000步，仅按TRAIN片段大小重分配变化CE权重（0.5–2倍，总标签权重守恒）。GPU恢复差异4.10e-8，源权重不变；正式进程启动，尚无新验证结论。见[TEMPORAL_COMPONENT_WEIGHT_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_COMPONENT_WEIGHT_20261128.md)。

2026-11-28 10:20 用户再次授权继续训练，区域权重 v2 GPU 恢复检查通过（两次第1001步参数差异3.73e-8，源权重不变）。正式进程已启动，从同一亮度增强1000步起点至5000步，只调整TRAIN区域变化正像素CE权重；每250步验证，另设约三小时截止保护。当前结果尚待验证，不晋升。见[TEMPORAL_REGION_WEIGHT_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_REGION_WEIGHT_20261128.md)。

2026-11-28 限时优化收尾：5000步已在截止前完成，新建37.05%、拆除22.35%、stable54.10%、持续漏判46.66%、跳变20.75%。16检查点及优化器/增强计数通过核验，父权重/起始权重未变，不晋升。区域权重方案仅CPU数学验证通过，截止保护阻止GPU/正式训练。完整结论见[TEMPORAL_FINAL_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_FINAL_20261128.md)。

2026-11-28 03:11 固定5000步续训仍在运行。新增TRAIN输入支持量审计：32区各32窗，但拆除正像素66.10%集中于前三个TRAIN区域。验证命中亦高度集中，不能以窗口数量均衡宣称区域泛化；本轮保持采样/权重不变。

2026-11-28 03:04 亮度压力回放完成，增亮新建误报875→57，父模型计数精确一致。固定从1000续训至5000，不再改变结构/损失；两次独立恢复第1001步可训练参数最大差异4.66e-8，通过1e-6容差，源权重及父模型未变。正式续训已启动，每250步完整验证并保留检查点。

2026-11-28 03:00 亮度增强1000次完成：新建29.60%、拆除20.42%、stable53.65%，稳定事件误报5110；持续漏判45.61%、跳变20.08%略恶化，仍不晋升。初始指标一致、原模型不变，启动同条件TRAIN亮度压力测试回放。

2026-11-28 02:53 TRAIN同图亮度诊断完成：完全相同输入两模型无事件，第二期增亮20%时候选出现875新建误报像素、父模型0。启动固定亮度增强1000次对照；仅改训练影像亮度，原损失/GT/验证保持。GPU初检与增强作用域验证通过，见[TEMPORAL_BRIGHTNESS_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_BRIGHTNESS_20261128.md)。

2026-11-28 02:49 同图复核完成，原计数精确复现。拆除GT主要漏成背景，最大误报案例提示屋顶外观及无数据边缘敏感性，但尚无因果结论。启动固定256 TRAIN窗同图/亮度扰动对照，暂不继续盲目增加训练。

2026-11-28 02:47 stable辅助监督1000次完成：新建29.37%、拆除18.73%、stable53.42%，三项较匹配对照改善；持续建筑漏判44.88%、跳变19.94%，稳定建筑事件误报5901，未获整体资格。启动同图错误复核与四状态混淆矩阵审计，原权重不变。

2026-11-28 02:39 分区诊断完成，原指标全部精确复现。presence完整范围F1旧组约35%、修正组约52%，但stable排除区召回仍35.62%。新增原sv范围stable辅助监督单变量对照，真实GPU梯度/冻结初检通过，启动1000次；详见[TEMPORAL_NATIVE_STABLE_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_NATIVE_STABLE_20261128.md)。

2026-11-28 02:35 单期监督范围修正1000次完成，持续建筑漏判77.09%→44.06%，但新建28.05%、拆除17.79%、stable49.16%，事件误报仍多，不晋升。初始指标完全匹配、原模型不变。启动父模型/旧掩膜/修正组的完整已知标签与方向有效/排除区域诊断，尚待结果。

2026-11-28 02:28 单期特征两组1000次完成，训练FPN组新建29.00%、拆除17.26%、stable49.79%、持续建筑漏判77.09%，未晋升。发现presence辅助监督误用方向边界排除掩膜，TRAIN稳定建筑68.41%因此未参与该项监督；只改presence为原已知标签掩膜，GPU初检通过并启动1000次受控训练。详见[TEMPORAL_PRESENCE_MASK_RESULT_20261128.md](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRESENCE_MASK_RESULT_20261128.md)。

2026-11-28 02:09 单期特征对照已启动`work/temporal_presence_features_20261128_v1`，1024 TRAIN窗、正反配对、每组1000次、lr1e-4。控制冻结私有FPN，实验允许学习；两组均学习私有存在头和同500步四状态头，优化器新建。真实GPU初检确认原模型冻结、实验FPN梯度/参数改变、控制FPN不变；两组初始指标完全一致，未知/无效存在标签梯度为零。评估加入单期存在及GT持续建筑链跳变/漏判，不凭stable F1代替链稳定性。

2026-11-28 02:06 固定训练权重概率校正完成，两个检查点原始混淆计数复现一致；统一校正导致严重漏判/stable退化，不采用。下一步测试私有单期FPN冻结/可训练对照并加入一致的presence辅助监督，尚未实现。详见[校正诊断](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_PRIOR_AUDIT_20261128.md)。

2026-11-28 02:02 扩池续训2500步完成：新建23.16%、拆除17.82%、stable48.63%、稳定事件误报5813，未超过同条件小池的整体终点表现，不晋升。下一步做预先固定的训练类别权重概率校正诊断，不从验证集选阈值；尚未实施。见[扩池结论](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_POOL1024_RESULT_20261128.md)。

2026-11-28 01:48 1024窗扩池审计与GPU续训初检通过，启动`work/temporal_reversal_1024_20261128_v1`。32个TRAIN AOI各32唯一记录、原256裁剪保留；实际目标new256/dem202/stable310/ordinary256，54个缺乏唯一有效dem记录的目标回退stable，明确不称严格类别均衡。有效new41798/dem11116/stable1595154，四状态标签零冲突。固定1e-4/原损失权重，从同500步模型继续至2500，但扩池后的新序列从501步开始，不能声称旧样本顺序不变。

2026-11-28 01:44 低学习率2500步完成：新建23.06%、拆除18.00%、stable52.54%、稳定事件误报5028。较高lr终点有取舍，仍不晋升。下一步先审计1024唯一TRAIN窗的扩大覆盖方案，保持正反配对及低lr协议；尚未实施。详见[低lr结论](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_LOW_LR_RESULT_20261128.md)。

2026-11-28 01:34 已启动低学习率单变量续训`work/temporal_reversal_low_lr_20261128_v1`，同500步检查点恢复到2500步，仅lr=3e-4→1e-4。源码差异复核及真实501步检查通过：初始loss一致、最大更新量比0.333335、双次恢复参数零差异、原检查点不变。正式效果待完整验证。

2026-11-28 01:32 固定lr续训2500步完成：新建25.99%、拆除16.81%、stable50.80%，稳定事件误报5951，无整体晋升。全部新增检查点拆除/stable仍低于父模型；下一步同500步起点、同数据顺序只降低lr做对照，尚未启动。详见[续训结果](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_CONTINUATION_RESULT_20261128.md)。

2026-11-28 01:23 已启动成对反转500→2500步续训`work/temporal_reversal_long_20261128_v1`。第501步独立恢复两次后参数差为0、loss一致；恢复AdamW步数/动量、AMP、RNG、确定性样本顺序，旧500步检查点保持。每250步保存独立检查点与SN7完整验证，不自动晋升；启动先核验恢复500步评估计数。

2026-11-28 01:20 成对反转两组完成：正反配对SN7新建/拆除F1为15.40%/24.88%，高于父模型9.84%/23.56%，但stable52.22%低于53.63%，稳定事件误报1224高于39，不晋升。拆除TP仍集中在1/5 AOI。计划保持协议从500步恢复至2500步以检验更新预算，尚未启动；见[反转结果](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_REVERSAL_RESULT_20261128.md)。

2026-11-28 01:09 已启动成对时序反转对照`work/temporal_reversal_20261128_v1`，两组各500次：相同ordered_single模型/损失/权重，每次2原始窗变成4视图，控制组重复AB、实验组AB+BA且交换所有对应标签。4类样本配对检查、两组各2次真实GPU更新和原模型冻结哈希通过。尚无正式效果结论；不会把新增曝光量与反转收益混为一谈。

2026-11-28 01:06 四状态两组各500次完成，有序单期组SN7新建F1 14.69%、拆除0、stable52.32%，不晋升。TRAIN梯度及argmax归因发现明显拆除→新建混淆；下一步优先受控时序反转训练。详见[四状态结论](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_JOINT_STATE_RESULT_20261128.md)。

2026-11-28 00:54 四状态正式对照已启动：`work/temporal_joint_state_20261128_v1`，两组各500次，256窗，所有SN7内部验证；原模型冻结。两组GPU各2次真实更新通过（首步参数最大变化0.00030005），原模型哈希不变；2窗有序特征交换/同图差分检查通过，这不等于学会全局时序反转。固定TRAIN类别权重与四状态CE/Dice监督同时用于两组；新旧二分类实验损失不同，不宣称纯架构比较。训练入口`train_joint_state.py`，08:30截止，不自动晋升。

2026-11-28 四状态TRAIN监督审计完成：256窗共同有效区14096441像素，00/01/10/11计数13678551/8149/5422/404319；与原new/dem/stable标签零不一致，事件正样本未减少。实现独立`joint_state.py`（变化特征对照/加入有序单期特征），8项CPU标签、掩膜、概率和梯度检查通过；真实GPU更新与正式训练尚未开始，不能宣称性能提升。证据`work/temporal_joint_state_audit_20261128_v1`。

2026-11-28 00:49 SN7 256窗两组各500次已完成，零数值异常重试、原student哈希不变。新头验证F1为新建0/拆除2.39%；解码器4.08%/1.50%，且事件误报明显增多，均不晋升。后续转向有序单期特征与联合四状态监督的受控实验，尚未实现；证据与边界见[本轮结论](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_SN7_DIVERSITY_RESULT_20261128.md)。

2026-11-28 00:40 完整开发验证完成：父模型与SECOND256窗候选各11512批。SECOND新建F1 76.71%→76.57%、拆除57.32%→57.35%；SN7新建误报75→1931、拆除14→1132，稳定建筑上的事件误报39→1093。候选不晋升；旧选择门槛仍显示eligible，不能将通过容差解释为提升。启动SN7全部32个TRAIN AOI、256窗的head/decoder各500次对照，目录`work/temporal_sn7_diversity_20261128_v1`；原GT与正式权重不变。下文运行状态均为历史快照。

2026-11-28 夜间实验的分层结果汇总见 `work/temporal_until0900_20261128/实验总览.html`（带快照生成时间）。生成器 `research/temporal_tracking/learnability_20261127/build_overnight_report.py` 分别读取固定监测与完整验证，未完成候选不填分数；父模型完整回放关键指标与既有完整结果一致，候选仍在运行。

2026-11-28 256窗SN7 TRAIN单期存在归因完成：直接存在转移精确率仅约6–7%，不能替代原方向头；原拆除方向召回14.04%，存在转移召回79.80%，显示需要研究有约束的特征融合而非直接并集。详见[归因报告](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_ATTRIBUTION_20261128.md)，全部是TRAIN诊断，不是验证精度。既有完整验证继续运行。

2026-11-28 逐月近景复核已纠正先前缩略图怀疑：新建目标出现完整屋顶、拆除目标屋顶消失的外观变化与标签可相容，不能称已发现错标。SN7 256窗/全部32个TRAIN AOI的对照数据已准备并验证，暂未启动以避免与完整验证争用GPU。详情与历史判断区分见[复核更新](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_SN7_REVIEW_20261128.md)。

2026-11-28 00时段，256窗SECOND两组均完成500次；解码器组固定监测新建F1 75.93%、拆除62.32%，旧模型74.55%/62.84%，尚无整体提升结论。已启动匹配完整开发验证 `work/temporal_second_diversity_fullval_20261128_v1`。用户要求持续推进至09:00，安排与SN7逐月ID复核结果见 [本轮复核](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_SN7_REVIEW_20261128.md)。

2026-11-28 [SN7 错误复核与 SECOND 样本扩展](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_SN7_REVIEW_20261128.md)：前轮四组各500次已完成，训练拟合改善但验证没有整体收益。已回放896个SN7内部验证窗口，查看疑似标注存在转移与影像可见屋顶不一致案例；两个异常窗口原始影像/标签重栅格化与缓存零差异，物理事件仍待核，未改GT。暂缓扩大SN7事件训练，启动256窗SECOND专项对照 `work/temporal_second_diversity_20261128_v1`，各500次、其他设置与前轮一致；当前为启动记录，真实进度见运行回执。

2026-11-27 按决策复核启动[概率诊断与专项可学习性短训](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/learnability_20261127/README.md)，独立目录 `work/temporal_learnability_20261127_v1`。SECOND/SN7 分别对比新方向头与可训练私有解码器，各 32 个固定 TRAIN 窗口、500 次更新；原模型冻结、标签和掩膜不变，先查概率，再比较拟合与开发验证。6 项测试及四组真实 GPU 初检通过，参数更新与冻结哈希已核实。当前为正式运行启动记录，最终成绩待 STATUS/history/RESULTS；不会自动晋升或跳过诊断开始长训。

2026-11-27 已复核有效事件采样两组均正常完成：各 6 轮 / 768 次更新、零 FP32 异常重试，最终均选第 0 轮。完整验证加载的是保留的初始模型；逐轮新权重在监测集上的 SN7 召回有微小改善，但伴随 SECOND 方向退化，均未超过综合起点，不能称为所有新权重完成全验证且完全无效。下一步见[时序模块决策复核](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/TEMPORAL_REASSESSMENT_20261127.md)：先做概率/对象误差诊断、小样本可学习性与专项训练对照，再决定有限解冻和长训。本次仅复核与方案落盘，未启动新训练。下文“有效事件采样启动”为历史快照。

2026-11-27 启动[有效事件采样对照](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/direction_adapter_20261127/VALID_SUPPORT.md)，目录 `work/temporal_valid_event_sampling_20261127_v1`。训练/验证标签审计发现SN7训练new/dem正像素在既有有效区内仅保留约11.77%/2.42%，原dem池614块中241块没有有效dem像素；未放宽掩膜或改写GT。新池按训练有效像素建立，每batch2至少一个有效事件窗，方向训练排除已关闭方向监督的S2Looking，验证仍检查其CD。linear/spatial均使用FP32残差融合并保留原门槛；9项测试和真实GPU初检通过，第一组已开始训练，最终精度待完整验证。

前轮空间精度补训已完整结束：6轮768次更新、零FP32异常重试，所有轮次未超过既有候选，实际入选epoch0；没有新增精度结论。下文“补训已启动”保留为历史快照。

2026-11-27 已修复并启动[空间适配器补训](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/direction_adapter_20261127/SPATIAL_RETRY.md)，目录 `work/temporal_direction_spatial_retry_20261127_v1`。同种子真实GPU复现确认末层参数已更新、非零残差被FP16融合舍入；独立包装仅改为FP32残差相加，旧封存代码不变。固定后的真实GPU复现通过，7项回归/梯度测试通过；正式补训进展以新目录回执为准，尚无新准确率结论。旧线性组完整验证结束，未超过原候选；旧空间组停在初检而非正式训练。两轮融合数值协议不同，不冒称完全同条件的架构对照。

2026-11-27 方向残差适配器对照已结束，目录 `work/temporal_direction_adapter_20261127_v1`。线性组完成6轮768次更新及完整验证，未超过旧候选；空间组在GPU初检发生FP16残差舍入断言，未开始正式训练，修复见本页最新空间补训记录。

2026-11-27 中午按用户要求开始[非有限梯度恢复训练](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/protected_state_20261126/RECOVERY.md)，有效目录 `work/temporal_recovery_20261127_v1`。先补训此前未开始的staged_anchored，再从完整44轮恢复isolated_state；旧失败部分轮次丢弃，未覆盖旧best。非有限AMP更新改为拒绝参数更新并以相同batch/RNG进行FP32重试，若仍失败则结束该worker；两组独立进程避免连带取消。9项安全/截止/冻结测试通过，真实第二组已产生参数更新，最终精度待完整验证。本次用户新授权开始续训，原10:00截止不沿用。

下列10:00限时长训练实际于01:27在第45轮遇非有限梯度退出，仅完成第一组44轮11264次更新；第二组未执行，最终完整验证未执行。完整轮次的内选得分未超过初始候选，best哈希仍与旧候选一致，无新确认增益。

2026-11-27 零时起按用户10:00截止要求启动[限时长训练](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/protected_state_20261126/long_train.py)，有效目录 `work/temporal_long_20261127_v1`。从上一轮各自入选best权重继续，以新AdamW学习率1e-5训练，不冒称优化器恢复；共享变化表示继续冻结。两组分配相等墙钟窗口而非相等实际更新数，最多各96轮×256 batch2；09:00结束训练、09:55结束验证、09:58兜底停止。超时或不完整验证不能入选，保留完整检查点。运行以LIVE_STATUS/history为准，尚无长训练结论。上一轮两组第6轮均通过原门槛，SN7内部验证持续漏判约44.71%，S2Looking CD保持原值；不是独立城市验收。

2026-11-27 将[重叠区几何质量诊断](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/alignment/overlap_quality_20261127/README.md)接入现有SIFT配准结果，分开记录辐射未测、几何位移/残差、显示接边与实际日期状态；屋顶和地面分组必须有独立标注，纹理代理不充当地面控制。保留原几何，未执行自动扭曲或城市场景重镶嵌。11项相关测试通过，并在BANDON训练来源真实影像对运行，输出 `work/overlap_quality_20261127/real_bandon_train_pair`；该样本是跨期诊断，不是同日接边质量验收。

2026-11-26 继续启动[状态隔离与分阶段训练](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/protected_state_20261126/README.md)，输出 `work/temporal_protected_state_20261126_v1`。冻结共享编码器、变化解码器与二值变化头；对比“仅状态分支适配”和“状态预热后开放方向1×1头并约束原头输出”。两组同父权重、同事件窗口和每组6×128 batch预算，继续使用严格事件门槛，未降低验收条件。12项专项测试通过；实际运行与GPU不变性检查以该目录回执为准，尚无准确率结论。

事件平衡v2已完成两组各6轮、768次更新及完整验证，两组均未通过门槛，实际入选为epoch0父模型。平衡组末轮内部监测中漏判58.82%降为41.37%、闪烁18.78%降为18.17%，但S2Looking CD、SECOND拆除与BANDON CD退化而被拒绝。未晋升模型；下列该运行“启动”文字为历史快照。

2026-11-26 晚间启动[事件监督对照](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/event_balance_20261126/README.md)，有效目录为 `work/temporal_event_balance_20261126_v2`。两组共同增加事件窗口采样，其中一组增加正负类别分别归一化的存在及方向监督；增加SN7新建/拆除F1与召回退化拒绝条件。12项监督、稀少事件梯度和恢复测试通过。v1初检遇到本机PyTorch不支持新AMP接口，保留失败日志，v2改用兼容接口。运行进度与真实GPU检查以该目录回执为准；尚无新精度结论。本轮未执行全新初始化、多期新架构或独立城市验收。

v7续训与完整评价已完成，报告生成时的元数据张量错误由独立脚本修复，封存训练源不修改。普通续训在历史TRAIN来源SN7评价子集上，持续漏判56.82%降为42.37%、闪烁20.64%升为21.70%、stable F1 45.12%升为46.57%；拆除召回13.04%降为0（仅299个正类像素）。多期一致性组没有新轮次通过门槛，保留父模型。不能把单项改善视为整体成功，不晋升城市模型；下列“运行中”段落为当时快照。

2026-11-26 日间续训内存故障已恢复，当前有效运行是 `work/temporal_continuation_20261126_v7`，入口为[恢复脚本](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/continuation_20261126/recover.py)，详细边界见[当前运行记录](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/continuation_20261126/ACTIVE_RUN.md)。v6第10轮CPU分配1MiB失败；v7从完整第9轮恢复模型、AdamW及AMP状态，原检查点与失败日志保留。协议修正组已完成12轮、3840次真实更新，多期一致性组已开始。标签张量内存减少约72%，监督值、损失及各输出头梯度相等测试通过；增加提交内存余量门槛、同索引与随机状态重试及后续随机状态存档。旧检查点缺少随机状态，明确两组第10轮共同重置，不声称逐位中途恢复。最终准确率仍待完整评价，不晋升城市模型。

2026-11-26 日间时序续训已启动，入口见[续训协议](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/continuation_20261126/README.md)，实时运行目录为 `work/temporal_continuation_20261126_v6`。两组均严格继承上一轮同一父权重，比较“修正协议”与“修正协议＋GT持续区域的四个月存在一致性约束”，采用相同样本预算和低学习率；S2Looking暂只提供二值变化监督，BANDON验证使用纠正标签，选模同时约束跳变、漏判与变化任务退化。5项监督边界测试通过，真实普通影像对和三段相连区间的GPU反向传播均完成实际参数更新，父权重和BN缓冲未改变；两次失败初检日志保留。当前为运行状态，最终准确率以新完整评价回执为准，旧模型与报告不覆盖，城市冻结模型不晋升。

2026-11-26 日间已启动[时序续训对照](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/continuation_20261126/README.md)：从上一轮相同父权重出发，比较协议修正与增加四个月GT持续建筑一致性损失的两组。S2Looking仅提供二值变化监督，方向标签暂时隔离；BANDON验证使用已纠正编码；选模同时检查跨期跳变、持续建筑漏判及变化检出退化。每组最多12轮，实际训练进展以 `work/temporal_continuation_20261126/LIVE_STATUS.json`、`SMOKE.json` 和逐轮记录为准。已通过5项监督边界测试，启动时尚无新精度结论；本轮是有历史权重暴露的研究续训，未完成官方ChangeMamba复现，冻结城市模型不替换。

2026-11-26 夜间时序训练与完整验收已完成，[最终训练报告](<F:/亚米遥感系统/06_验收与审阅/时序检测训练_20261126/训练报告.html>)、指标CSV、训练曲线、四个月份稳定性案例和全部权重已归档。本轮按原内选规则保留研究候选 `extended_factorized`；S2Looking作者标签的新建F1由0.5893变为0.6088，拆除F1由0.4575变为0.4554。SN7另留历史TRAIN来源AOI评价中的多期跳变率由11.66%变为20.64%，持续建筑按日期漏判率由62.96%变为56.81%；改善与退化并存。BANDON验证0/255编码已在完整重评中纠正并保留旧记录；训练时的旧监测未纳入这些变化正例，多期跳变和漏判也未参与原F1选模。S2Looking等来源的真实时间方向尚未统一，方向指标按作者标签口径解释；本轮未认证城市事件方向、跨城市精度或整栋身份追踪，不晋升冻结模型。下一轮先统一数据协议，再验证GT持续区域的多期一致性训练。

2026-11-25 夜间时序训练已建立独立运行协议，见 [训练入口](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking/overnight_20261125/README.md)。修正 SECOND 的 GT_CD 优先和未变化区域地类监督，增加按源有效区的 stable/新建/拆除对照。真实数据准备、GPU 优化器检查与专项测试通过，正式训练和完整评价以 `work/temporal_20261125` 的实时回执为准；尚无本轮精度结论，冻结城市模型不替换。

本系统面向多城市的亚米级建筑制图与变化监测。西安是已实施的应用与验证案例，各模块的通用职责、城市适配范围和 F 盘归档方式见[模型与城市应用范围](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/MODEL_AND_CITY_SCOPE.md)。

## 项目模块

| 模块 | 代码入口 | 数据与当前状态 |
|---|---|---|
| 影像与日期 | [单期调度](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/applications/single_date/xian_single_date/supervisor.py)、[应用契约](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/application_contract.py)、[输入与有效覆盖](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/coherent_support.py) | 底图、有效范围、格网、实拍日与混合采集由本地清单绑定。重复实际日期归并，跨期配对按相邻有效观测。 |
| 建筑语义与逐栋识别 | [单期 B0](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/applications/single_date/xian_single_date/b0.py)、[建筑基础模型](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/urban_monitor/building_foundation_v2)、[建筑识别研究](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/building_recognition) | B0/Swin-T 为西安应用保留候选基线。WHU 建筑监督与原生分辨率补检分别登记。候选缺失、粘连、碎裂要分别计数。 |
| 外立面 | [模型适配](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/application_models.py)、[2019 全市治理](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/building_governance/xian_2019_citywide_governance) | E3 在应用中供风险诊断。2019 训练与治理脚本另有立面判决和校准。BONAI 与 BANDON 监督的语义及目标域适用性见模型角色文档。 |
| 位移与地面轮廓 | [alignment](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/alignment)、[空间几何](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/application_geometry.py)、[多视角实验](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/building_governance/r13_multiview_geometry) | V2 提供候选位移，西安开发窗以冻结日期位移作为对照。2019 人工图属于参考，拟合结果按参考约束披露。 |
| 分栋与轮廓 | [几何治理研究](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/building_governance) | R21 成对分栋为保留对照。R22 比较多条边缘与空隙切口，R23 续训在 72 个旧开发窗相对 R21 未增加净匹配。 |
| 时序身份 | [应用时序](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/application_temporal.py)、[tracking](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/tracking)、[时序实验](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/research/temporal_tracking) | R4 为应用路径。SpaceNet 7 支持公开时序监督。多期学习式关联及原生屋顶关联保留研究状态。 |
| 建筑状态与变化 | [reconstruction](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/reconstruction)、[resolver](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/resolver)、[变化教师](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/urban_monitor/change) | 观测、身份、Presence 和事件各有证据。参考缺失、影像不可用与未解决对应进入未知状态。公开变化教师和西安关联实验分别验收。 |
| 建筑工地与地表 | [工地模块](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/urban_renewal/construction)、[工地文档](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/CONSTRUCTION_ACTIVITY_V1.md)、[地表状态](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/extensions/surface_state_v1) | 城市更新研究含工地与地表状态实验，数据准入和能力状态见现有模块注册表。 |
| 精确面积、矢量与栅格 | [label_transfer](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/label_transfer.py)、[单期合并](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/applications/single_date/xian_single_date/assemble.py)、[完整应用](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/src/xian_r5/application.py) | 输出包括单期实例、有效覆盖、逐栋面积及网格并集分数。需区分对象面积和与并集。 |
| 审阅与交付 | [Web 审阅](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/web/urrs_review)、[人工审阅流程](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/HUMAN_REVIEW_WORKFLOW.md)、[URRS 案例审阅](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/URRS_TONGZHOU_REVIEW_CONSOLE.md) | 人审纠正、案例图与验收回执作为下次迭代的可追溯证据。 |

公共数据及模型的既有注册表见 [configs/registry](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/configs/registry)、[数据集目录](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/DATASET_CATALOG.md)和[模型目录](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/MODEL_CATALOG.md)。西安应用的 B0/E3/V2/R4 角色与训练边界见[应用模型卡](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/applications/xian_r5/MODEL_AND_DATA_ROLES.md)。F 盘亚米遥感系统的训练集、权重、城市结果与完整运行回执按目录归档，Git 通过本地清单连接这些资产。公开源码支持在该环境中复跑指定阶段，完整的历史训练与全市生产需要各轮权重、影像、配置、标签和派生数据。

## 每次迭代应记录

| 字段 | 内容 |
|---|---|
| 模块和改动 | 对应入口、算法变化、输入输出协议版本、前一基线提交 |
| 资产 | 训练与验证区、实拍日期、数据版本或哈希、权重哈希、配置和本地回执位置 |
| 比较 | 固定对照、评价口径和分母、是否用了 GT 约束、冻结前后指标 |
| 验证与状态 | 测试命令和结果、完整推理的实际覆盖、已知缺口，以及实验、保留对照或发布状态 |

版本提交同时更新 [CHANGELOG](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/CHANGELOG.md)。新增、迁移或删除源码时运行仓库根目录的 `python tools/maintenance/build_code_index.py` 并提交更新后的[文件索引](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/docs/CODE_INDEX.md)。

## 本地归档的复现入口

| 需要复现的工作 | F 盘亚米遥感系统中的入口 |
|---|---|
| 西安多期应用 | 01_源码与应用 / XIAN_R5_APPLICATION / APPLICATION_V1_20261027_01 / MIGRATION_20261123。先取迁移版 YAML 和模型路由清单。 |
| 城市数据与交付 | 总目录中的城市成果索引.csv 按城市、产出批次和实际拍摄日期定位。西安单期三期批次见 02_城市成果 / 西安 / 西安2026-1028。 |
| 早期建筑识别 | 总目录中的建筑轮廓识别专题.md 与建筑轮廓识别资料清单.csv 连接 WHU、RSBuilding 权重、推理入口、参考矢量和早期 TIF。 |
| 2019 训练与治理 | 05_训练记录与模型 / 西安 / 西安2026-1028 / XIAN_R5_2019_CLOUD_GOVERNANCE_TRAIN_20261028_01。 |
| 11 月研究轮次 | 05_训练记录与模型 / 西安 / 西安2026-1111，按 OPTIMIZE_MODEL_20261111_R 前缀和轮次定位。R7–R12 的历史方案、准备记录和未公开资产从此查阅。R13–R23 在 Git 中按任务归档已发布的实验源码。 |
| 权重、配置、曲线的完整性 | 05_训练记录与模型 / 训练轮次完整性.csv 与训练轮次补齐清单_20261123.csv。部分历史记录需按表核查缺件。 |

研究目录使用“轮次 + 任务”命名。脚本名使用“动作 + 对象”，例如 train_roof_model.py、evaluate_building_association.py。早期脚本的全路径可用 Git 的重命名记录查找，现行工具的稳定命令仍从 tools 进入。
