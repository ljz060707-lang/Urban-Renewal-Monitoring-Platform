# 2026-11-25 夜间时序变化训练

目标为北京时间 2026-11-26 08:00 前完成真实公开数据训练、对照评价、中文报告、曲线和案例。对应用户要求是改善 stable、新建、拆除；结果以实际验证为准。运行目标保持在会话中，文件仅记录执行协议。

## 数据和监督

- SECOND 原 Train 2968 对，building ID=5 沿用已有人工核验。GT_CD 优先；原生0表示未变化且没有逐期地类监督，语义损失忽略它。保持7通道和1..6类别编号，不猜测其他类别名称。
- 未在查找范围内定位原 SECOND 开发清单，因此在原 Train 内使用固定哈希划分300对内选。历史模型可能接触过这些训练来源，不能称独立测试或场景隔离验证。公共 Test 不读。
- S2Looking 原 train/val，label1为新建，label2为拆除，方向冲突像素忽略。
- BANDON 按作者仓库提交791363e9f586e323ee37ead183373769911e589b的原train/val清单配对。单期屋顶类别1用于存在性，原变化GT用于二值头，原未变化且两期共同屋顶区域用于stable。正式对照阶段，原GT明确未变化的有效区为新建、拆除提供负监督；变化区域缺少方向标注，仍关闭其方向损失。斜视角屋顶差分不作方向正例，不猜测新建拆除。屋顶共同区域也不代表已确认的地面轮廓或完整物理身份。缓存读取时effective_masks统一这一监督约定，因此早期dv=0的缓存也按正式协议计算损失和评价。
- SN7 沿用历史 SPACENET7_V8_SPLIT.csv 的42个 TRAIN AOI，按既有哈希次序分32训练、5内选、5评价，其余原分组不读。历史训练来源的再次分组不构成从未暴露的独立测试。
- SN7 每隔一个月及末月原生影像，按实际相邻入选观测配对。原生标注栅格化，保持 canonical ID。事件损失排除1像素边缘和重叠不同ID，stable监督保留共同有效覆盖及同ID重叠。alpha仅为数据有效范围，不能认证云/阴影。presence与标注进入/退出不等于独立确认的物理新建/拆除。
- 原始来源只读；512原生块缓存到本仓库 work/temporal_20261125。训练随机256裁剪；评价对原生块逐256窗口覆盖，不只取中心。

## 算法与比较

baseline沿用融合后共用解码器，增加stable和逐期存在性输出以建立同监督对照。factorized增加共享参数的逐期语义FPN、存在性分支与事件一致性约束。factorized_scan再加入上一轮轻量交错扫描。它们借鉴公开研究的分工思想，不是完整ChangeMask/ChangeMamba复现，也不直接宣称最优。

共同编码器为已核验SHA前缀b627a593的torchvision ResNet34 ImageNet权重；所有变化头seed=20261125。同一基线初始化文件保留完整SHA256；新增分支及无法匹配的键记录在每轮INITIALIZATION.json。与历史Full20的直接权重对照尚未完成，不能把新基线分数写成历史模型退化或增益。

为利用数据准备期间的GPU空闲时间，另用当时已缓存的1509个SECOND Train影像对快照完成共同2000步预热；内部验证路径排除。实际记录见WARMSTART_PROTOCOL.json和WARMSTART_HISTORY.json。原始initial.pth保留，三版本从同一个initial_second.pth开始。预热为共同初始化阶段，不用其损失冒充验证精度。

后续又加入固定的34769个SECOND/S2Looking/BANDON训练缓存块快照，进行4000步共同多源预热；有完成回执时三个版本统一改用initial_joint.pth，优先于initial_second.pth。该预热不使用验证或测试。缓存块数量不等于原始影像对数量。

三版本均使用AdamW lr=1e-4、weight_decay=1e-4、batch4、AMP、梯度裁剪5。每个抽样轮2048裁剪，源权重SECOND/S2Looking/SN7/BANDON=0.25/0.35/0.15/0.25。30轮上限，每版还有显式时间截止；实际步数写入报告。共同时间交换、旋转翻转、独立轻微亮度增强。二值头使用带有效区的BCE+Dice，地类CE仅在有GT处计算，候选另加存在性/方向一致性和新建拆除互斥。固定0.5阈值。

先以每源固定24个原生块的全部256窗口内选checkpoint，再在完整validation和预留SN7评价组报告。报告分源分任务precision/recall/F1/IoU、分母、stable建筑事件误报率。未标注任务不填零分冒充评价。

## 执行

环境 C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe，PYTHONPATH=src。

```powershell
python research/temporal_tracking/overnight_20261125/prepare.py
python research/temporal_tracking/overnight_20261125/prepare_bandon.py
python research/temporal_tracking/overnight_20261125/train.py --initialize --smoke
python research/temporal_tracking/overnight_20261125/supervise.py
```

prepare与supervise各只启动一个实例，禁止两个准备进程写同一缓存，禁止两个训练进程争用GPU。supervise等待PREPARED.json并顺序启动训练，预留45分钟作完整评价。失败记录错误后停止，不因等待超时自动重新发起训练。

工作根包含PROTOCOL.json、LABEL_AUDIT.json、初始权重及哈希、GPU_SMOKE.json、训练和调度日志、逐轮history.json、best/last权重、FULL_EVALUATION.json、report/训练报告.html与md、曲线PNG、指标CSV、案例图和概率。最终复制到F盘按模块训练目录和验收目录。

截至准备阶段，真实SECOND前后期与GT已读通，三版真实样本GPU优化器检查已通过。此事实不代表正式对照训练已经结束或获得精度提升。监督掩码、适配器、报告GT范围与推理契约等专项检查分别保存实际测试结果。

最终报告给出入选权重的predict_pair.py命令。该入口严格加载对应结构，检查影像尺寸/CRS/格网，输出原始概率、有效区及来源记录。已用真实SECOND训练影像和共同预热权重跑通。它供AOI研究验证，不替代整市调度。实际日期相同或先后反向会拒绝，日期缺失保留UNDATED_RESEARCH_PAIR。

EXTENSION_PLAN.json启用额外预算阶段。三组同预算训练完成后，report.py的--evaluate入口先按固定内选分数选出一组，调用extend_best.py从其最佳权重重新设定优化器继续训练。配对对照原文件不改，续训另存在work/temporal_20261125/extended。上限90抽样轮，最晚06:45停止，预留75分钟完整评价；若剩余训练窗口小于45分钟则不启动。所有完整评价在该阶段结束后执行。额外阶段不是同预算结构对照，报告单独标注。EXTENSION_STATUS.json提供实际GPU所有者PID；该PID存活时禁止重复启动。

## 11月26日验证编码复核

BANDON 作者训练清单的 `labels_unch0ch1ig255` 使用0/1及忽略值255；验证清单的 `labels` 使用0/255二值变化。初始准备代码将验证255当作忽略值，导致验证变化正例未参与原始内选。实际核对了全部202个验证标签文件；另从5个不同影像对的原始变化和逐期屋顶标签独立重建了20个窗口，与纠正后的读取结果完全一致。[问题记录](https://github.com/fitzpchao/BANDON/issues/3)与[Open-CD验证配置](https://github.com/likyoo/open-cd/blob/main/configs/_base_/datasets/bandon.py)支持这一编码差异。

`bandon_validation_correction.py` 在独立目录重建3232个验证块的监督，保留30,265,347个变化正例。训练数据、原缓存和当时的选模记录保留。`report.py --final` 先对四组最佳权重重算完整BANDON验证并重画全部案例，再生成报告。旧评价另存 `FULL_EVALUATION_ORIGINAL_CACHE.json`；纠正后的GT及来源核验保存在 `bandon_validation_correction`，最终复制到模型归档的 `diagnostics`。

本轮曲线和任务峰值表沿用原始监测口径，完整指标表与案例采用纠正标签，报告明确区分。下一轮须在新的工作目录重建正确的验证缓存和内选基准，再开展同预算训练；本轮固定内选结果不能证明找到了最优版本。这里的网络仍一次输入两期，多期稳定性是串联日期对后的单独验收，尚未训练整条长序列或整栋身份追踪。

训练已于06:45正常截止，续训共37,459次迭代，最后一轮因截止时间只完成部分批次。最佳与末轮权重分开保存。最终指标和交付是否完成，以 `REPORT_STATUS.json`、`DELIVERY_VERIFICATION.json` 和 `POST_DELIVERY_AUDIT.json` 的实际结果为准。

案例复核还发现输入顺序限制：[S2Looking原论文图2](https://arxiv.org/pdf/2107.09244)中Image1示例为2020、Image2为2017；标签1/2分别为新建/拆除。本轮按Image1、Image2作为输入A、B，与其他来源混合训练，未完成全部来源的真实时序统一。S2方向指标仍按作者标签口径报告，不能证明模型接收真实较早、较晚影像时的物理事件方向正确。案例改标输入A、B；模型交接与推理回执均保留 `unqualified_mixed_source_order`。下一轮需先统一顺序和方向语义、重建验证基准，再重新预热训练。本轮训练记录保留，避免把数据口径问题解释成已经解决的算法增益。

`temporal_gallery.py` 另按GT预选三个相连区间中持续建筑面积最大的256窗口，固定展示2018-11、2019-01、2019-03、2019-05四个来源合成月。选择不使用模型预测。最终重评时对四组同一入选权重分别记录存在性概率，重算此案例的漏判和跳变，与原时序统计函数核对；全量验证指标另报。图中绿为持续GT区域被判存在，红为漏判，灰为不评价；来源月不冒称精确拍摄日，约4米案例不冒称亚米级精度。
