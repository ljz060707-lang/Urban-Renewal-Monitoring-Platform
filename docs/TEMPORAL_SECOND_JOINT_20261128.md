> 历史实验/继承记录。当前模块选择和运行方式以 [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md) 为准；本文的旧启动命令不适用于新批次。

# SECOND 部分标签监督与跨来源联合训练

## 问题与证据

完整内部 SECOND 验证包含 300 个源记录、1200 个窗口。原有模型新建/拆除 F1 为 0.767092/0.573204；SN7 frozen-layer4 2000 步候选为 0.604172/0.528704。候选降低误报但增加漏检，不能作为整体升级。结果见 `work/temporal_second_full_baseline_20261128_v1/RESULTS.json`。

现有 SECOND 缓存没有可用的单期建筑存在标签和 stable 掩膜。直接使用 SN7 四状态、存在与 stable 损失会没有监督；这不是此前明确为 SN7-only 实验漏读 SECOND。原 SECOND 专项实验采用另一套方向损失。兼容性诊断见 `work/temporal_second_compatibility_20261128_v1/RESULTS.json`。

## 本轮固定方案

- 从 `temporal_private_encoder_continue_20261128_v4/frozen/last.pth` 的 2000 步恢复，包括优化器、AMP 和 RNG，追加 500 步。
- 保留原 SN7 1024 窗口的原顺序，每步两个窗口，原损失不变。
- 每步额外加入两个 SECOND 窗口，取现有 TRAIN 256 窗口收据，固定随机洗牌循环；总损失为 SN7 损失加 0.5 倍 SECOND 部分状态损失。
- SECOND 无新建/拆除时，将“前后均无建筑”和“前后均有建筑”概率相加，只监督无方向事件，不人为推断 stable 或建筑身份持续。新建/拆除按原 valid 与 dv 掩膜监督。时序反转同步交换方向标签。
- 对照为已经完成并重复复现的 `temporal_mixed_small_20261128_v2/control` 2500 步结果。它的初始权重、SN7 顺序、学习率、优化器及步数一致。本实验增加 SECOND 数据和计算量，不是相同算力对照。
- 保持编码器冻结、原 GT、阈值 0.5 和原验证划分；不读取测试集，不修改生产权重。

## 检查与判定

`temporal_second_joint_smoke_20261128_v1/RESULTS.json`：两次相同断点真实更新权重最大差为 0；SN7 损失 1.114780、SECOND 损失 0.786772，合计 1.508166；冻结参数不变。

正式训练首先完整重放 SN7 和 SECOND 初始验证并要求与源结果完全一致；在 2250/2500 步保存 checkpoint，分别评估完整 SN7 TRAIN、SN7 验证及 SECOND 验证，并补测旧对照的完整 SECOND 指标。以两个来源的方向 F1、误报/漏检及 SN7 stable、missing、flicker 的共同变化判断，不只选择一个有利指标。

这些验证集已经被重复使用，属于开发证据，不是新的独立泛化证明。训练完成也不意味着允许替换生产模型。实际运行状态以 `work/temporal_second_joint_20261128_v1/STATUS.json`、进程及最终 `RESULTS.json` 为准。

## 500 步结果与复算

联合训练完成，2250 与 2500 两份 checkpoint 在完整 SN7 和 SECOND 验证上均精确复现；优化器步数、冻结 layer4、样本顺序、源权重与原生产权重检查通过。证据：`work/temporal_second_joint_audit_20261128_v1/RESULTS.json`，表格：同目录 `comparison.html`。

| 完整内部验证指标 | SN7-only 2500 对照 | 联合 2500 |
|---|---:|---:|
| SECOND 新建 F1 | 59.917% | 70.244% |
| SECOND 拆除 F1 | 52.001% | 43.743% |
| SN7 新建 F1 | 37.251% | 34.740% |
| SN7 拆除 F1 | 20.276% | 22.990% |
| SN7 stable F1 | 53.307% | 53.220% |
| 稳定存在漏失率，越低越好 | 44.400% | 45.781% |

SECOND 拆除召回升到 81.001%，但精确率降至 29.962%，误报像素由 610640 增至 2717569。因此不延长此配置，不晋升生产。

## 下一项已固定的对照

按本轮 1000 次 SECOND 原始窗口曝光及反转配对计数，变化像素占 12.646%，采用 `[1,20,20]` 类别权重后占交叉熵加权样本量的 74.328%。这不是梯度占比，也不能单独证明误报原因；Dice 仍是另一项损失。证据为 `work/temporal_second_loss_mass_20261128_v1/RESULTS.json`，仅使用 TRAIN。

v2 从相同 2000 步源重新开始，只将 SECOND 交叉熵类别权重改为 `[1,1,1]`，Dice、SN7 损失、整体 SECOND 系数 0.5、数据曝光、优化器恢复、500 步预算均保持不变。检验是否能减少误报并保留跨来源效果，不调整验证阈值。真实更新 smoke 两次完全一致，冻结参数未变。正式状态见 `work/temporal_second_joint_20261128_v2/STATUS.json`；尚未有 v2 最终效果结论。

## v2 训练完成：权重复算中

v2 已完成固定 500 步。训练端完整验证：SECOND 新建 F1 74.725%、拆除 F1 58.265%；拆除误报像素由 v1 的 2717569 降至 724722，精确率由 29.962% 升至 55.060%，召回率由 81.001% 降至 61.866%。取消类别放大有效改变了精确率与召回率的取舍。

SN7 新建/拆除/stable F1 为 33.252%/23.845%/52.978%，稳定存在漏失率 45.790%，闪烁率 20.907%。相比 SN7-only 对照，新建下降、拆除改善、stable 略降，仍不足以认定整体升级。SECOND 新建仍低于原生产父模型 76.709%，拆除略高于父模型 57.320%。

已启动 `audit_second_joint_unweighted.py`，分别重载 2250/2500 权重精确复算两个完整验证集，并核对两组初始化与曝光收据一致。此处记录的是训练端结果，最终审计状态以 `work/temporal_second_joint_audit_20261128_v2/RESULTS.json` 为准。尚不具备晋升生产的证据；下一步需要针对跨来源特征共享与遗忘取舍作诊断，不自动延长相同配置。

## v2 复算通过；模块交换诊断已启动

v2 两份 checkpoint 的完整 SN7/SECOND 验证已全部精确复现，优化器步数、冻结 layer4、源权重及与 v1 相同的初始化和曝光均核对通过。完整对照表见 `work/temporal_second_joint_audit_20261128_v2/comparison.html`。

下一项为 `audit_cross_source_blocks.py`：将 SN7-only 2500 与联合 v2 2500 的联合状态判断 head、单期特征栈（private_single FPN 与 presence head）分别交换，补测两个非原始组合在两个完整内部验证集上的表现。原始两组作为对角对照。无优化器更新、无源路由、无阈值选择、不改 GT 或源权重。

该检查定位对模块变化的敏感性；交换后权重并未共同训练，因此不能把组合结果当成冻结模块训练有效的证明，也不能直接用于生产。presence 与时序 presence 指标应仅随特征栈变化，脚本对此进行精确检查。实际状态见 `work/temporal_cross_source_blocks_20261128_v1/STATUS.json`。

## 模块交换完成与 v3 梯度流向对照

交换诊断已完成，源权重未变，presence 与时序 presence 指标不随联合判断 head 改变的检查通过。

| 判断 head / 单期特征栈 | SECOND 新建 F1 | SECOND 拆除 F1 | SN7 新建 F1 | SN7 拆除 F1 | SN7 stable F1 |
|---|---:|---:|---:|---:|---:|
| 对照 / 对照 | 59.917% | 52.001% | 37.251% | 20.276% | 53.307% |
| 联合 / 联合 | 74.725% | 58.265% | 33.252% | 23.845% | 52.978% |
| 对照 / 联合 | 67.427% | 55.899% | 36.045% | 22.343% | 53.555% |
| 联合 / 对照 | 71.568% | 56.568% | 35.344% | 23.259% | 52.645% |

两部分都参与跨来源取舍，不能简单归结为共享特征单独损坏。下一组 v3 直接测试阻断 SECOND 对 private_single FPN 参数的梯度，保留 SECOND 对 head 的梯度及 SN7 对全部原可训练参数的梯度。SECOND 的 presence 输出不在其损失中，本来就不提供该 head 的梯度。未按数据源路由推理，也未改变 forward、损失、训练曝光、初始化、优化器恢复或步数。

`second_head_route.py` 的真实数据检查证明：SECOND forward 相同，其 FPN 梯度不存在、head 梯度非零；SN7 FPN 梯度非零。v3 两次真实更新差为 0，初始两项损失与 v2 相同，冻结参数不变。证据在 `work/temporal_second_joint_smoke_20261128_v3/`。

正式 v3 从同一 2000 步源追加固定 500 步。此干预只阻止直接 SECOND 特征梯度；head 改变仍可能通过后续 SN7 更新间接影响特征，不能预先声称 stable 被完全保护。结果以 `work/temporal_second_joint_20261128_v3/RESULTS.json` 为准；启动时尚无最终效果结论。

## v3 固定步数完成，复算中

训练端最终指标：SECOND 新建/拆除 F1 为 74.240%/57.356%，SN7 新建/拆除/stable F1 为 32.458%/24.009%/53.859%，稳定存在漏失率 44.828%、闪烁率 20.688%。

对比 v2，stable、漏失及闪烁改善，SN7 新建以及 SECOND 两项方向 F1 下降；不能声称整体优于 v2。2250 步 SN7 新建 F1 曾达 37.459%，但固定 2500 步没有维持，保留两份 checkpoint 而不以中期有利结果代替终点。当前复算运行于 `work/temporal_second_joint_audit_20261128_v3`。

本结果不支持直接延长 v3。下一步可补齐“SECOND 只更新特征、不直接更新判断 head”的互补对照；与原 SN7-only、SECOND 更新两部分、SECOND 只更新 head 一起形成完整的两模块梯度流向比较。该项在此处仅是后续决策，尚未启动或产生效果证据。

## v3 审计通过；v4 互补对照启动

v3 的 2250/2500 checkpoint 在两个完整内部验证集上精确复现，源权重、优化器步数、冻结 layer4、与 v2 初始化及曝光一致性全部通过，见 `work/temporal_second_joint_audit_20261128_v3/RESULTS.json`。

v4 正式检验互补路径：SECOND 只向 private_single FPN 传梯度，对判断 head 的参数梯度关闭；经过固定 head 的输入梯度仍正常回传到特征。SN7 同时训练 head 和 FPN。原父模型、private layer4、数据、GT、损失、阈值、源 2000 步断点及追加 500 步预算均不改变。不按数据集选择推理模型。

`work/temporal_second_joint_smoke_20261128_v4/ROUTE_CHECK_0.json` 证明 SECOND forward 完全一致、head 梯度不存在、FPN 梯度非零；SN7 两部分梯度非零。两次真实更新权重最大差为 0，冻结参数不变。v4 与 v2/v3 初始损失相同。

训练脚本为 `train_second_joint_feature_route.py`，复算脚本为 `audit_second_joint_feature_route.py`。实际运行见 `work/temporal_second_joint_20261128_v4/STATUS.json`。本项启动时尚无效果结论；最终须将四种路径合并比较，避免继续只追逐单一有利指标。

## v4 完成固定训练，四路径待汇总

v4 2500 步训练端完整验证：SECOND 新建/拆除 F1 71.981%/56.932%；SN7 新建/拆除/stable F1 33.868%/22.598%/52.966%。并未同时改善各项指标，完整权重复算已启动于 `work/temporal_second_joint_audit_20261128_v4`。

至此四种预定梯度路径都已完成固定训练。应在 v4 审计通过后汇总共同的初始化、曝光与终点评价，重新检查整体时序任务的数据覆盖和模型方案；没有新证据前，不继续启动微小梯度流向变体。生产权重仍未替换。

## 四路径审计与数据覆盖汇总完成

v4 两份 checkpoint 的完整验证已精确复现。四路径最终对照见 `work/temporal_second_routes_review_20261128_v1/comparison.html`；在两来源方向 F1、SN7 stable F1、时序漏失与闪烁这七项指标上，没有一组支配另一组，不能称为整体升级。

近期 SECOND 固定 256 窗口对应 256/2668 对源影像（9.595%）；SN7 1024 窗口对应 1024/1520 个缓存、375/380 对源影像。近期这些增量实验没有使用 S2Looking 的 3500 对源影像和 BANDON 的 1689 对源影像。该统计不代表原父模型没训练过它们，也不把缓存或影像对当作独立地域。

原始缓存抽查与实际加载器检查分别保存在 `temporal_source_coverage_20261128_v1` 和 `temporal_effective_source_masks_20261128_v1`。每来源固定抽查8个 TRAIN 缓存，不是全量掩膜审计。BANDON 原始 dv 为0，但运行时以 valid 且原GT无变化构造负例；抽查中产生1604314个可用于四状态监督的像素及301375个共同可见屋顶 stable 正像素。S2Looking 原始方向掩膜有值，但运行时因时间方向未统一而归零；只能保留已有二值变化能力。不得误用原始缓存绕过这些规则。

下一步优先核对并利用已有数据的有效监督，扩大独立来源覆盖，而不是继续梯度路径微调。BANDON 的屋顶存在/共同可见屋顶并不等于物理建筑身份连续；验证仍须使用已有的标签编码修正。扩大数据是否改善指标仍需受控训练证明。
