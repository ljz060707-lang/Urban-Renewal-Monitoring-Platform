> 历史实验/继承记录。当前模块选择和运行方式以 [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md) 为准；本文的旧启动命令不适用于新批次。

# stable 与微小拆除专项修复

用户在上一轮收尾后明确要求继续解决这两项问题。本轮独立记录，不改写上一轮完成状态，不把 SECOND 上的变化指标当作 SN7 的稳定建筑证据。

## 已完成的定位

对既有 SN7 1024 个固定 TRAIN 窗口和全部896个内部验证窗口进行只读复核。加载已复算的4500步 control 候选，核对原新建/拆除TP、FP、FN、TN完全一致。模型、标签和缓存哈希保持不变。

验证集上，stable头漏判2,726,143个持续建筑像素。其中只有150,993个像素被两期presence同时正确识别；其余94.46%至少一期未被识别为建筑。这是输出错误的重叠分解，不是因果证明，也不能归因于实例关联算法。

微小拆除定义为旧方向有效掩膜内、8连通且不超过16像素的片段，不等于独立小建筑。验证共有849个像素、240个片段，方向头命中5个像素。两期presence给出正确“前有后无”的像素为105个，方向头仍漏掉其中100个；其他744个漏判像素的presence状态本身就错误，占844个漏判像素的88.15%。因此既要修复上游建筑识别，也要修复事件判别，不能只调方向阈值。

直接以presence状态转移生成事件，会把微小拆除命中提高至105个像素，却产生602,840个拆除误报像素，拆除F1仅0.363%。这是诊断对照，不能部署成“召回提高”的新模型。

证据：`work/temporal_stable_tiny_bottlenecks_20261128_v1/RESULTS.json`，每个AOI、大小分组和状态分区均保留原计数。

## 已启动的针对性对照

新目录 `work/temporal_native_presence_encoder_20261128_v1`：两组从同一个已有presence模型起点开始，分别为仅训练解码器、允许完整编码器及解码器学习。均使用原1024个TRAIN窗口、同一1000次窗口抽样、500次优化更新、原0/1已知presence监督、固定0.5阈值、同一学习率。冻结BN运行统计，不冻结实验组卷积参数。不加入新的伪标签或改动原方向边界屏蔽。

GPU初检已确认：新模型的初始presence输出与旧模型逐位一致；完整编码器首层确实更新，损失和梯度有限。正式每组先完整复算初始presence指标，结束后保存模型、优化器、AMP与随机状态，并重新加载复算。

本轮先回答“完整编码器能否修复单期漏检”，并非宣称仅靠presence相减就能解决事件识别。后续专门复核各AOI、持续建筑漏判、跨期跳变、微小目标命中与误报。需要同时看到上游改善和事件误报受控，才考虑接入正式事件判断；单项或单一区域提升不够。

## 尚未完成

- 两组完整结果及跨AOI、跨期审计。
- 将可信单期存在证据接入原事件判断，并验证小拆除召回与假变化的取舍。
- 必要时的对象级时序证据与可观测性处理。当前实验仍是双期像素任务，没有新增物理身份网络。
- 独立区域验收与正式模型晋升。现有验证集多次参与开发，不能代表新城市泛化。

## 2026-11-29 numerical update repair

V1 decoder-only completed 500 updates and checkpoint replay. The full-encoder arm stopped at a nonfinite-gradient assertion before applying that update. The first smoke test used windows 0 and 1, not the first scheduled batch.

V2 uses work/temporal_native_presence_encoder_20261129_v2. BOTH arms restart from the same baseline with identical numerical rules: initial AMP scale 512, gradient norm clipping at 5, same-batch FP32 retry through existing finite_step on AMP failure, and termination if FP32 also fails. No sample is silently skipped. The actual first scheduled batch passed a GPU update check, and all three finite-update regression tests passed.

V1 evidence and trainer remain preserved. V2 completed both arms, exact checkpoint replay, cross-AOI checks, and persistent-chain checks. No stable or tiny-demolition repair is claimed as complete.

## 500 步对照结果：拒绝替换正式模型

下表的 stable 和拆除由两期 presence 直接组合，仅用于诊断；不是原 stable/方向头成绩，不代表物理身份一致性。微小目标计数是有效标签中的像素，不是建筑栋数。

| 指标 | 起点 | 仅解码器 | 完整编码器 |
|---|---:|---:|---:|
| 第一期建筑 presence F1 | 52.83% | 53.91% | 52.83% |
| 第二期建筑 presence F1 | 52.51% | 53.58% | 52.55% |
| 两期均有建筑的 stable F1 | 50.03% | 51.47% | 49.29% |
| 微小拆除命中像素 / 849 | 105 | 109 | 75 |
| 微小拆除命中片段 / 240 | 50 | 51 | 37 |

两组各完成500次更新，无FP32重试，保存权重后完整验证复算一致。完整编码器没有带来收益；仅解码器小幅提升仍不足以解决问题。不能因为训练成功或损失下降就接入整体模型，也不应继续按同一方案机械延长训练。

下一步应把“建筑确实没识别出来”和“识别出来但事件关系判断错”分开验收。在原始标签和划分不变的条件下，先查训练区与验证区差距以及各区域、目标大小的建筑识别误差，再决定是否需要分辨率/小目标表征改造。事件层需同时考核真实拆除召回和稳定建筑误报；多期可见性与几何质量只能作为证据和拒判条件，不能直接生成新的拆除真值。

## 跨期与跨区域审计已完成

全部896个验证窗口的分区域计数与训练结束复算逐项一致。按照原GT持续建筑掩膜，统计至少3个连续区间，共36个有效序列组。月份只表示数据时间顺序，不冒充精确采集日期。

| 持续建筑序列指标 | 起点 | 仅解码器 | 完整编码器 |
|---|---:|---:|---:|
| 相邻期建筑存在状态跳变率 | 21.06% | 20.21% | 19.46% |
| 持续建筑观测漏判率 | 48.58% | 47.43% | 52.78% |

完整编码器以更高的持续漏判换来较低跳变，不能解释为stable改善。仅解码器在5个验证AOI中有4个stable诊断F1提高、1个下降，整体增益仍很有限。训练区的两期建筑F1在三种模型下均约53%—54%，并没有充分学会训练样本；目前证据不支持把失败单独归因于新区域泛化。

本轮停止这条500步对照，不自动延长、不改变正式默认模型。下一轮应优先做固定少量训练样本的可学习性检查，核对原图、presence标签、空间对齐、尺度与损失；如果连这些样本也学不会，先修学习链路。如果能学会，再用原划分验证小建筑表征与采样覆盖，最后才联训事件头。stable必须同时验收持续存在召回和跳变；微小拆除必须同时验收命中、误报和时间顺序，不能单看总F1或平滑效果。

完整证据：`work/temporal_native_presence_encoder_20261129_v2/RESULTS.json` 和 `work/temporal_native_presence_encoder_audit_20261129_v2/RESULTS.json`。本轮尚未完成事件头修复，也没有独立区域验收结论。
