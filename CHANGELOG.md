# 2026-12-02 通用系统贯通与案例隔离

- 统一 system 入口和固定 B0/E3/V2 权重，抽出通用几何与 R4 规则；城市批次不反写全局参数。
- 317 个已结束/失败实验源文件经校验归档后退出当前树，保留有效数值修复与负结果。
- 完成三期六景真实回放、封存续跑和回归修复；详见 docs/validation/system_20261202/ACCEPTANCE.md。
- 全域西安生产另建批次，按用户指定的 18/19/20 标签交付。

# 2026-11-29 stable与微小拆除专项

- 修复公共时序融合的同日重复、缺席质量约束、持续时间约束和不可观测中断；确认事件保留前后证据区间。
- 新增原始症状回归及CLI实测，最终47项回归通过，保留旧版失败与新版通过回执。
- 完成固定4窗可学习性与三组各3000步对照，全部896窗及持续序列独立复算；单期presence改善，微小拆除未改善。
- 新增完整权重可独立调用的SN7单期presence后端与研究候选注册，完整计数复现；未知像元保留NaN，不输出事件或身份。
- 37个开发AOI源栅格元数据检查显示像元间距约3—4.8米；正式事件及城市权重保留，完整结果见 `docs/STABLE_TINY_UPDATE_20261129.md`。

# 2026-11-28 整体模型接入与固定终点收尾

- 接入SECOND变化区语义修正及重叠区几何诊断，保留原始标签和源几何。
- 完成SCanNet两组10000步训练、恢复验证、独立复算及专用后端完整验证；拆除存在退化，候选不晋升。
- 新增哈希绑定的模型配置、统一注册项、候选推理入口及F盘归档，保留正式权重；60项代码回归通过。
- 完整结果、能力限制及使用方法见 `docs/SYSTEM_INTEGRATION_20261128.md`。

# 2026-11-28 SN7 错误复核与样本多样性训练

- 完成5000步终点与16检查点收尾核验，新增限时最终报告。总体资格仍未达成，生产模型不变。区域事件权重仅准备并通过CPU数学测试，GPU/正式训练被截止保护拦下，不列为已训练成果。

- 增加续训学习曲线PNG/SVG与输入SHA回执，仅绘制已完成检查点；分开展示训练/验证、跨期漏判/跳变、稳定事件误报，标明纵轴差异和对数轴。

- 增加续训AOI异质性汇总，要求区域混淆计数精确加总回总体；1250步拆除命中约99.82%集中于一个区域，明确泛化证据限制。恢复初检措辞更正为容差内一致。

- 亮度压力回放确认合成新建误报875→57；新增固定5000步续训，完整恢复参数/优化器/RNG/样本顺序/增强计数，经独立重复更新初检后启动。

- 固定亮度增强1000步完成，事件/stable F1小幅提升，跨期指标略退化；保留全部结果并启动同条件TRAIN压力测试，未晋升。

- TRAIN同图亮度扰动定位候选新建误报敏感性；启动固定幅度亮度增强对照，验证仅训练输入改变、标签/验证不变、数值重试复用同批。

- 完成stable监督终点同图审阅和旧计数精确回放；新增TRAIN同图与固定亮度扰动诊断，以检查外观变化误报，不更改GT。

- stable原标签辅助监督完成1000次，较匹配对照三项F1改善但未达到整体资格；新增父模型/候选同图错误图及混淆矩阵复核，不替换正式模型。

- 分区复核完成并精确复现旧指标：旧presence掩膜造成全范围存在F1退化，修正后恢复至约52%，stable排除区仍低召回。新增预先固定的原sv范围stable辅助监督对照。

- 单期已知标签掩膜修正1000次完成，持续建筑漏判显著低于匹配控制，但未获整体改进。新增分区评价并要求精确复现原指标；诊断口径不覆盖旧验收指标。

- 单期FPN对照完成但未达整体资格。只读审计定位presence监督误交方向边界掩膜，新增原已知标签范围单变量训练；保留原GT和旧验证口径，增加已知/未知标签梯度初检。

- 新评估入口的父模型事件/stable及持续建筑链计数与既有完整验证一致；总览分别展示四状态和单期存在/跨期链指标。

- 实现并启动私有单期FPN冻结/可训练对照，加入相同presence监督。梯度、冻结哈希、初始等价及未知标签屏蔽验证通过；每组1000次并评估时序链。

- 完成固定类别权重概率校正对照与原计数复现；无整体收益，不采用。准备私有单期FPN可学习性与建筑存在监督对照。

- 1024窗续训2500步完成，终点没有保持早期整体收益。冻结本轮结果，准备固定训练权重的概率校正诊断，避免继续盲目加训练量。

- 总览加入256/1024训练池同更新步数比较，注明扩池后的样本顺序变化与54个拆除目标回退。

- 准备1024唯一TRAIN窗并保留原256裁剪；显式记录54个dem目标回退stable，标签零冲突。双次GPU恢复第501步参数零差异，启动扩池低lr对照。

- 低学习率单变量对照完成，终点stable/拆除相对高lr改善但仍无整体晋升。停止在同256窗上继续调lr，准备更大唯一TRAIN池审计。

- 总览增加相同步数的学习率对照表，仅展示完成验证的检查点，保留未晋升标记。

- 启动同检查点/同顺序/同预算的1e-4低学习率续训。源码差异与真实GPU更新验证仅改变学习率，原检查点和父模型保留。

- 500→2500步续训结束，完整保存8个检查点；新建提高但拆除/stable未整体改善，记录单变量低学习率对照依据，正式权重保持。

- 实验总览加入续训各250步检查点的完整SN7验证轨迹，与父模型及恢复500步并列，避免只报单项最佳。

- 实现固定协议500→2500步续训；双次第501步复现参数零差异，原检查点不变。启动独立续训目录，每250步留存可审阅检查点。

- 成对时序反转对照完成，恢复拆除识别并改善两项事件F1，但stable与误报仍不满足整体晋升；保存逐AOI限制，准备固定协议断点续训。

- 实验总览加入相同4视图预算的成对反转对照，展示最近完整验证和完成状态。

- 针对拆除→新建混淆实现成对时序反转，保持稳定/有效掩膜。通过真实GPU初检，启动相同4视图预算的重复控制/正反配对各500次对照。

- 四状态两组训练完成，加入单期特征仅改善新建，拆除未解决。新增全256 TRAIN窗梯度归因，区分标签权重质量与实际logit梯度，记录拆除→新建方向混淆；不晋升。

- 总览接入四状态两组最新完整验证快照，明确中间/最终结果；新评估入口父模型的new/dem/stable/稳定建筑事件误报四项混淆计数与此前完整验证一致。

- 四状态训练入口实现并通过两组真实GPU更新、冻结哈希与有序特征初检，启动各500次正式对照；同时监督稳定状态，保持父模型与GT不变。

- 新增TRAIN四状态标注审计、独立特征对照模型及8项CPU约束检查；零标注映射差异，未改变GT。尚待真实GPU初检与正式对照。

- SN7多区域两组各500次完成，均未胜过保留模型；记录TRAIN也存在大量误报，下一步拟测试有序单期特征与四状态联合监督，尚不宣称实现或收益。

- SECOND256窗候选完成匹配全来源开发验证；整体无收益且SN7事件误报增加，不晋升。00:40启动准备好的SN7 32 AOI/256窗两组对照，继续保留原GT和父模型。
- 实验总览补充SN7新建/拆除及稳定建筑事件误报像素和误报率，明确不是建筑对象数；增加SN7当前训练进度入口。

- 新增夜间实验快照汇总，明确划分固定监测与完整验证；完整候选未完成时保留空值，不冒用训练拟合或父模型分数。

- 256窗存在归因已完成，双GT控制零不一致；保存逐AOI结果并明确简单存在转移会增加误报，后续融合假设尚待验证。

- CPU完成8个固定TRAIN窗的同图/时序交换诊断，未发现同图事件误报；新增256窗单期存在GT替代归因，明确诊断上限不能算模型精度。

- 新增相邻月份对象近景面板，纠正缩略图导致的标签错误怀疑；保持视觉证据与物理事件认证的区别。
- 准备SN7 256窗/32个TRAIN AOI均衡对照及08:30截止入口；256唯一记录、各AOI8窗、4种惰性裁剪张量检查通过。尚未占用GPU开始新训。

- 256窗两组完成；解码器在固定监测子集新建小幅改善、拆除略退，启动父模型/候选的匹配完整validation回放。新增SN7对象逐月ID与alpha覆盖追溯，保留事件语义待核状态；登记09:00持续工作截止。

- 新增SN7逐窗错误与案例图、原始TIF/GeoJSON回放；两个异常窗口6类缓存数组与源数据均零差异，事件语义待核，不改GT或删除验证难例。
- 启动SECOND 32→256窗对照，保持500次更新和既有模型/损失/验证协议；惰性加载与原固定裁剪逐张量一致，SN7扩展事件训练暂缓。

# 2026-11-27 时序可学习性专项短训

- 新增独立概率直方图/AP诊断和 SECOND/SN7 分来源的新方向头/私有解码器对照，固定训练窗口与源哈希、每100次训练和验证记录、原模型逐张量冻结校验。
- 6项测试及四组各2次真实GPU更新通过，独立参数对比确认更新；正式四组各500次后台短训启动，不读取独立留出影像、不自动晋升。

# 2026-11-27 时序实验决策复核

- 核对有效事件采样两组的全部逐轮日志、完整结果及监督代码，补齐完成状态；区分监测集的新权重结果与第 0 轮 best 的完整验证。
- 新增 `docs/TEMPORAL_REASSESSMENT_20261127.md`，记录数据有效范围、模型冻结限制、概率/小样本诊断与专项训练决策顺序；核验官方 ChangeMamba、SCanNet 与 SpaceNet 7 来源。本次未新训或替换权重。

# 2026-11-27 方向残差适配器

- 新增冻结原模型的方向残差对照及独立进程；4项初检通过。线性组完整验证无新入选，空间组初检失败，后续由独立补训版本修复。

# Changelog

## 2026-11-26 · 日间续训内存故障恢复

- 保留v6失败记录，从第9轮完整检查点恢复模型、优化器及AMP；协议组完成12轮，多期一致性组继续运行。
- 精简CPU标签存储，增加2GiB提交内存余量门槛、同索引和随机状态的分配失败重试、后续随机状态检查点；8项测试通过。
- 旧检查点未保存随机状态，两组第10轮统一重置并记录限制；活动运行转为v7，封存代码、父权重与旧报告不覆盖。

## 2026-11-26 · 时序协议修正与四个月一致性续训

- 新增同父权重的两组受控续训，隔离S2Looking方向监督，使用纠正后的BANDON验证标签，将持续建筑漏判与跨期跳变纳入选模。
- 新增仅在GT持续建筑有效区域上的四个月存在一致性损失、监督边界测试、真实GPU梯度初检和自动评价归档；既有源码快照、权重、城市成果和报告不覆盖。
- 当前启动运行位于 `work/temporal_continuation_20261126_v6`，保留cuDNN与AMP初检失败记录；尚不报告本轮准确率改善。

## 2026-11-26 · 四个月一致性续训启动

- 新增同父权重的协议修正与多期存在一致性续训对照；S2Looking方向监督隔离，BANDON采用纠正后的验证编码。
- 用真实变化F1、持续建筑漏判与跨期跳变共同选模，加入四个月训练链的GT持续区域约束；真实变化区不受该稳定约束。
- 5项监督边界测试通过；自动训练、完整评价、曲线和固定案例报告在独立目录生成。启动状态不代表准确率已经提升，上一轮封存报告和城市模型保留。

## 2026-11-26 · 时序公开数据训练与验收

- 完成三组同预算时序对照及额外续训，保留共同初始化、逐轮记录、最佳/末轮权重与代码来源。
- 完成四组全范围验证、BANDON验证编码重评、固定GT的四个月份存在性案例、独立HTML报告与归档权重实际推理核验。
- 如实保留S2Looking输入时序未统一、原BANDON内选口径缺口和稳定性指标取舍；当前为研究候选，城市冻结模型不替换。
- 详细指标与边界见[最终训练报告](<F:/亚米遥感系统/06_验收与审阅/时序检测训练_20261126/训练报告.html>)。

## 2026-11-24 · 新工作区继承

- 新增整体模型继承入口，连接 D 盘代码与 F 盘模块资产、原始参数、训练轮次和城市批次。
- 固定 B0/E3/V2/R4 与 R21 的当前角色，继承 11 月 24 日分栋诊断和未晋升选择器结论。
- 在本地保存参数原文、逐项台账、资产现址及哈希核验，并以另存清单绑定新源码；历史记录保留。

## 2026-11-23 · 亚米遥感源码整理

- 将历史案例复盘并入 research，具体写出研究轮次所解决的任务。
- 增加模块状态、核心入口和可更新的逐文件索引。
- 将生成的测试运行输出和包元数据从现行目录树移除，历史版本可按原提交查阅。

## V2 multi-teacher architecture

- Added explicit teacher registry and dataset × head supervision routing.
- Added checkpoint bootstrap merge with tensor-level provenance checks.
- Added partial fusion, tiled GeoTIFF inference, alignment, vectorization, preview and MUDI-ready features.
- SECOND mapping pending now preserves semantic supervision while blocking directional labels.
- Added unified development test-read guard and train-only V2 hard-example mining.
- Added `urban-renewal-preflight` and `urban-renewal-infer`.
- Verified one GPU Quick run without reading test data; V2 Full remains intentionally unrun.

## 0.5.1 - Training-readiness hardening

- Added public and personal preflight commands, Windows paths/configuration and helper scripts.
- Isolated validation from test, made quick mode sample-bounded, and skip unsupervised public stages explicitly.
- Added external personal `--data-root` support and deterministic GeoPackage `buildings` layer selection.

## 0.5.0 - 2026-07-19

- Added independent S2Looking, SECOND and DSIFN adapters with a unified missing-supervision-aware index.
- Added MultiTask Siamese U-Net with shared ResNet34 encoder and binary, directional, semantic and uncertainty heads.
- Added masked multi-task losses, dataset-balanced sampling, synchronized pair augmentation and staged binary/semantic/directional training.
- Added strict CUDA gates, AMP, GradScaler, gradient clipping, bounded auto-batch, DDP, resume and deduplicated best/last/epoch checkpoints.
- Added per-dataset metrics, predictions, error sets, plots, static training dashboard and offline review UI.
- Added optional Gradio review, correction precedence, review-aware retraining and local AOI candidate labels/fine-tuning schedule.
- Added double-teacher fusion, joint review and rejected-object exclusion from student fusion labels.
- Preserved all v0.4 building-instance commands and tests.
- Actual local evidence: 113 base tests passed; 3 train smoke tests passed; synthetic CPU three-stage demo completed. GPU smoke and real public-data training were not completed because the active Torch build is CPU-only and dataset paths are absent.

## 0.4.0 - 2026-07-19

- Added `python run.py all --aoi <aoi_id>` and the `doctor`, `prepare`, `train`, `evaluate`, `predict`, `track`, and `demo` commands.
- Added automatic image/label discovery, date parsing, manifest generation and optional per-AOI `project.yaml`.
- Added geometry-only Ground Truth normalization, field aliases, make-valid, clipping, rejection/filter reports and stable object IDs.
- Added automatic local UTM analysis grids, aligned working copies, spatial block holdout and deterministic train/val COCO with RLE holes.
- Added real Mask R-CNN CPU/CUDA training, AMP, gradient clipping, best/last/epoch checkpoints, resume, early stopping and validation inference.
- Added tiled full-image inference with checkpoint hashes, raw/regularized/WGS84 outputs and polygon NMS.
- Fixed reviewed state priority and rejected-object exclusion in student export.
- Replaced unbounded tracking/lineage comparisons with spatial-index candidate generation and bidirectional ambiguity margins.
- Added full observation statuses, configurable structured confidence, preflight, stage hashes, cache reuse and safe `latest.json` updates.
- Added a network-free one-epoch CPU demo; final validation is 90 base tests plus one real Torch CPU training smoke.

## 0.3.0 - 2026-07-18

- Added schema, CRS, coordinate-encoding and provenance contracts.
- Added local UTM selection, alignment diagnostics and quality-mask composition.
- Added shape similarity, ambiguity, deterministic IDs and connected-component lineage.
- Preserved MultiPolygon, courtyard and L-shaped geometry during regularization.
- Added reviewer provenance, MMU exclusions, GeoTIFF tags and honest evaluation states.
- Added CPU-only isolated smoke workflow and expanded tests from 6 to 51.

## 0.2.0

- Robust tracking edition with off-nadir buffers, short-gap repair, lineage candidates, review UI and fractional student labels.
# 2026-11-25 夜间时序训练候选

- SECOND 优先采用提供的二值 GT；缺省时按原生 change-only 编码推导，保留同类变化；未变化0不作为逐期地类监督。
- 新增真实 SECOND / S2Looking / SN7 准备、三版本对照训练、完整评价和中文曲线/案例报告入口。新分组的历史暴露、有效像素和物理事件边界写入协议。
- 适配器、忽略区、空监督、多期闪烁、BANDON未变化负监督、报告GT范围、推理契约与消融初始化专项测试19项通过；正式精度以完成后的评价回执为准。
# 2026-11-26 事件监督实验

- 新增独立事件采样与正负像素平衡监督对照，保留旧运行、权重和原始缓存；选模增加SN7事件召回/F1拒绝条件，记录有效事件像素暴露。
- 12项专项测试通过；v1 AMP接口初检失败后另建v2，训练结果以实时回执为准。本轮未执行新初始化或新多期架构，不晋升生产模型。
# 2026-11-26 状态隔离与分阶段实验

- 针对事件监督对照的跨数据集退化，新增冻结变化表示、单期状态适配及方向头分阶段教师约束的对照入口；原始缓存、旧代码与权重保留。
- 监督及冻结不变性等12项测试通过；有效运行 `work/temporal_protected_state_20261126_v1`，结果以回执为准，不替换城市模型。
# 2026-11-27 接边几何诊断与限时长训练

- SIFT配准新增整体偏移、局部残差和屋顶/地面相对偏移的候选诊断；辐射、几何、羽化与实际日期分开溯源。修正匹配图按固定256像素缩放的错误。真实BANDON训练影像对诊断可运行，未自动纠正源影像。
- 从通过门槛的状态隔离候选开始截止10:00的长训练；09:00训练截止、09:55评价截止、09:58兜底停止，保持原选模门槛。11项相关测试通过，最终指标待新回执，未晋升城市模型。
# 2026-11-27 非有限梯度恢复训练

- 新增AMP异常拒绝更新、同batch与RNG的FP32重算及两组独立worker；恢复完整44轮检查点并优先补训未执行组。9项相关测试通过，真实训练已启动，最终指标待完整验证。
- 保留原始失败代码、日志与best，不沿用已过期的10:00截止；两组历史训练量不同，不当作公平消融。
# 2026-11-27 有效事件采样

- 审计SN7/SECOND训练及验证标签，发现旧SN7事件池含有原标签为正但有效区已无事件像素的块；保留原GT和边界排除规则。
- 新增按有效像素建立事件池、每batch有效事件约束及统一FP32的方向残差对照。9项专项测试和真实GPU初检通过，最终精度待完整验证，不晋升城市模型。
