# 亚米遥感系统完整交接：工作区索引、运行逻辑、真实进度与待解决问题

> **后续更新（12月4日约02:00）**：本文保留12月3日晚历史快照。48827条补检坐标现已实际迁移修复，B0指纹一致；守护服务已配置启用，六次隔离小样区已结束，3次通过工程审计并回传、3次受阻。视觉模型把道路等疑似地表判成屋顶的问题尚未解决，主生产未恢复，600个人工校准样本已准备。请接续 [V2方案](REMOTE_SENSING_RECOVERY_PLAN_V2_20261204.md) 和 [实际执行记录](validation/recovery_v2_20261204/ACCEPTANCE.md)，不要继续把下文“补检全为零支持”当当前状态。

> 给第一次接触项目的技术人员或其他 AI 阅读。无需先读聊天记录。
>
> 编制跨越2026-12-03晚至12-04凌晨，UTC+8；文件名按本轮12月3日生产快照保留。云端状态主要核查于12月3日23:46—23:50；数据库在只读事务内统计。文档提交前代码基线为 `b992c00`，上一次生产后端发布为 `1966fb3`。
>
> **最重要的结论：系统已有可运行的完整处理链，但本次西安全域交付尚未完成；当前存在补检对象坐标错误、云实例重启后未自动恢复、逐片段视觉复审过重三个直接堵点。不能照着旧进度页继续认为它正在正常生产，也不能把增加 GPU 当成唯一解决办法。**

## 阅读路线与文档范围

本文覆盖 VS Code“亚米遥感系统”双目录工作区：D 盘源码仓库、F 盘遥感数据和成果，以及对应云端西安生产批次。它不包含用户机器上的经济地理论文、教学作业、政策数据库等其他独立工作区。

建议先读第 1、2、8、9、12、13 节；需要接手实现，再读模块、参数、数据结构和操作章节。本文区分四类信息：**本次实查事实、历史验证记录、代码已实现但本批次未执行、建议但尚未实现**。文件夹存在、测试通过、模型能够加载、全流程完成、独立精度合格，分别是不同状态。

目录：

1. 项目到底要做什么
2. 当前状态一页说明
3. 工作区和资产索引
4. 各子项目、模块和历史研究路线
5. 模型、权重、参数与监督资料
6. 两套入口及其重要差别
7. 实际全域生产链逐步解释
8. 当前西安输入、运行环境与进度
9. 新发现的补检坐标错误
10. 对象、身份、三态、面积和交付数据结构
11. 历次训练和提速尝试究竟获得了什么
12. 当前现实堵点及优先级
13. 三天目标的计算与改造选择
14. 建议其他 AI 重点审查的问题
15. 接手检查、恢复与验证方法
16. 最终交付清单和验收边界
17. 权威文档索引及历史矛盾辨别
18. 可直接复制给其他 AI 的任务说明
19. 自动盘点附录

## 1. 项目到底要做什么

### 1.1 总体目标

建设一个面向多城市的亚米遥感建筑识别、几何治理、时序变化和面积输出系统。给定同一区域多期影像，系统应输出每一期有哪些建筑、其可见轮廓和面积，并判断相邻两期哪些建筑持续存在、哪些新建、哪些拆除。

“三大模块”是职责划分，不是一个已经联合训练完成的端到端大模型：

- **M1 建筑识别**：从每一期 RGB 遥感影像提取可见屋顶概率、掩膜和候选轮廓。
- **M2 几何治理**：处理把外立面当屋顶、屋顶位置偏移、跨景/跨期几何差异、分割碎片及粘连问题。
- **M3 时序识别**：关联同一建筑的多期观测，区分持续存在、新建、拆除，处理漏检、分合、视角和阴影造成的伪变化。

数据检查、影像补洞、视觉复审、面积计算、产物导出、哈希校验和状态调度围绕这三部分工作。视觉语言模型是辅助审查器，不是前三个模型的训练标签来源或自动真值。

### 1.2 当前生产任务

使用西安三期亚米底图，按用户明确要求记为 **18、19、20 三期**，实际获取日期保留为来源资料，本批次不因实际日期台账争议改变比较顺序。

需要交付：

1. 三期各自的建筑面积、建筑掩膜及轮廓 TIF。
2. 18→19、19→20 两个间隔的 stable / addition / demolition 三态 TIF 和分类面积。
3. 可关联到每个保留对象的外立面、位置、来源、时序及复审记录。
4. 全域治理、导出和本机完整回传；不能只有样区、截图或未经治理的旧候选 TIF。

用户要求尽量不遗漏真实建筑、对不确定目标继续补证和视觉复审、最终业务结果没有 UNKNOWN；同时最新希望约三天完成。目前仅授权使用现有云实例，尚未提供新 GPU。不能将“禁止 UNKNOWN”解释为把疑难对象统一标为 stable，也不能把“尽量完整”的目标写成已经证实零漏检。

### 1.3 城市应用不能污染通用系统

西安是当前生产案例，北京南站、北京通州、深圳、南京等是其他历史应用或验证区域。西安输入日期、地理位置、参考数据、适配参数和验证指标，不是全国通用模型参数。旧目录里的“最终”“最佳”“正式”字样不是当前模型选择依据。

当前 release 的资格仍是 `research_candidate`，`national_accuracy_qualified=false`。这一标记不妨碍实际计算和交付最有依据的结果，但不能据此声称已有全国独立精度认证。

## 2. 当前状态一页说明

以下是本次实查结果，优先于此前“运行中”的历史消息。

| 项目 | 真实状态 |
|---|---|
| 云硬件 | 单张 NVIDIA A10，查询显存总量 24564 MiB；历史配置为 16 逻辑 CPU、约 58 GiB 内存 |
| 最近开机 | `2026-12-03 22:35:21`，由 `uptime -s` 取得；重启原因未查明 |
| 原生产进程 | PID 370295、370296 均不存在；进程搜索未见全域生产任务 |
| GPU | 本次查验 0% 利用率、0 MiB 显存使用；不是仍在满载生产 |
| 进度文件 | 仍写 `RUNNING_object_review`，最后业务更新约 22:33；该状态已过期 |
| 全域阶段 | coverage_repair、preflight、supplement、objects 已登记完成；object_review 未完成 |
| 数据库对象总量 | 885,695 条跨三期候选观测，不是独立建筑栋数 |
| 无需初轮视觉复审的自动通过对象 | 322,764 条 |
| 已初轮视觉复审对象 | 15,007 条，含仍需几何修复的 2,215 条；不是最终通过量 |
| 尚待初轮视觉复审 | 547,924 条，其中 B0 499,097、补检 48,827 |
| V2 全域治理 | 所有 885,695 条 `aligned=0`；尚未执行本批次全域位移阶段 |
| 全域事件 | `events` 表 0 条；不能声称本批次三态已完成 |
| 补检对象错误 | 48,827 条补检对象全部 `stats.pixels=0`；经纬度被错当像素坐标，详见第 9 节 |
| 最终交付 | 云端 `final_delivery_ready=false`；本机 `LOCAL_DELIVERY.json` 不存在 |
| 同卡提速 | 1000 样本回放、32 真对象对照后上线；端到端约 +10.2%，不是数倍提升 |
| 原流程时间 | 恢复到此前约 1050 对象/小时后，仅待审对象仍约 22 天；后续另计，停机时不存在有效完成倒计时 |

“已初轮视觉复审 15,007”由对象表中的几何修复标志分组核算：12,792 无需修复、2,215 待修复。`reviews` 表有 15,335 条记录，因为一个对象可有上下文再审等多条调用记录；这不是 15,335 栋建筑。

本文编制只读取生产数据，进行隔离的坐标行为复现并写交接文件；**未重启云生产、未修改云数据库、未删除候选、未更改模型权重或复审阈值**。恢复运行前应优先处理已确认的坐标问题。

## 3. 工作区和资产索引

### 3.1 唯一当前代码根与旧入口

| 用途 | 位置 | 如何使用 |
|---|---|---|
| 当前源码、Git | `D:\Codex\Urban-Renewal-Monitoring-Platform` | 所有新代码、文档、Git 提交从这里进行 |
| 数据与资产 | `F:\亚米遥感系统` | 大影像、权重、训练归档、城市成果，不整体提交 Git |
| 双目录工作区 | `D:\Codex\亚米遥感系统.code-workspace` | VS Code 显示“代码与 Git”和“数据、权重与城市成果” |
| 用户对话环境的旧 cwd | `D:\Codex\projects\Documents-Codex\2026-07-18\urban-renewal-phase1-starter-v0-2` | 历史代码目录，不是本轮主仓库；先读其 `WORKSPACE_SUCCESSOR.md` |
| 更早历史路径 | `C:\Users\ljz52\Documents\Codex\2026-07-18\urban-renewal-phase1-starter-v0-2` | 历史回执可能出现，只做溯源 |
| Git 远端 | `https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform.git` | 文档和源码；本机大资产不能从 clone 自动获得 |

VS Code 配置关闭跟随符号链接，并排除城市成果、输入、训练集、权重、历史归档的常规搜索和文件监听。因此 IDE 搜索不到大资产，不等于文件不存在。F 盘有兼容联接和硬链接；同一实体可能有多个路径，不能按路径数量计算数据量。

### 3.2 当前仓库一级目录

| 目录 | 职责 | 当前生产是否直接使用 |
|---|---|---|
| `src/urban_monitor/submeter` | 当前亚米识别、治理、关联、全域调度、视觉复审和导出核心 | 是 |
| `src/urban_monitor/temporal` | 公共时序状态引擎、状态与转移契约 | 独立接口；不等于当前全域三态的直接实现 |
| `src/urban_monitor/change` | 公共变化数据适配、训练、评估、SCanNet/presence 后端 | 研究/候选工具；当前西安全域没有直接采用新训练事件权重 |
| `src/urban_monitor/datasets`、`contracts`、`providers`、`safety` | 数据、输出契约及读取边界 | 按具体入口调用 |
| `src/urban_monitor/surface_state` | 空地、施工、建筑等地表状态研究接口 | 不应误当已成熟三态建筑生产模型 |
| `src/urban_monitor/building_foundation_v2` | 建筑基础模型相关研究实现 | 查对应配置；不是按目录名自动启用 |
| `src/urban_renewal` | 较早城市更新平台：construction、core、geometry、inference、models、pipelines、review、temporal、tracking 等 | 历史/并存系统，须区别当前 submeter 主链 |
| `src/xian_r5` | 早期西安多期应用及兼容接口 | 共用实现已迁入 submeter；不能当另一套默认模型 |
| `applications/cases` | 通用批次模板、西安批次说明与旧案例适配 | 城市绑定层 |
| `applications/single_date` | 单期识别、分块调度、拼接、原始资产绑定 | 早期及上游生产实现，读相应回执 |
| `applications/xian_r5` | 分类字典、模型数据角色、实现映射及合成集成测试 | 契约/历史应用资料 |
| `configs/system` | 固定 release 与通用选择 | 是；不得由城市参数静默覆盖 |
| `configs/registry` | 模型、数据集和其他模块登记 | 权重选择重要依据；部分数据路径/状态存在历史滞后 |
| `configs/temporal` | 公共规则及保留 presence 候选配置 | 按独立接口使用 |
| `configs/urrs`、`label_maps`、`ontology`、`datasets` | 历史/通用任务配置与标签映射 | 不能全部混入当前批次 |
| `tools` | CLI 包装、云端打包、回传、基准测试、GIS 输出与维护 | 由明确脚本和清单调用 |
| `research` | 分模块研究与历史复现 | 禁止生产入口自动搜索并选取其中“最新”权重 |
| `work` | 本机运行工作目录、日志、暂存和候选实验 | 不是模型注册表，也不是生产完成依据 |
| `outputs`、`reports`、`data` | 历史/工具产物和索引 | 逐批次看 manifest，不与 F 盘当前输出混称 |
| `docs` | 当前说明、实验结论、验收及历史记录 | 需看日期与本文的优先级说明 |
| `tests` | 行为、契约、回归与部分烟测 | 测试通过不等于真实影像精度通过 |
| `external` | 第三方依赖或固定源码 | 不自动在线更新 |
| `extensions/surface_state_v1` | 地表状态扩展 | 历史/实验扩展，非本批次必需能力 |
| `web/urrs_review` | 城市更新审阅前端 | 与当前静态生产进度 HTML 不同 |
| `experiments` | 实验规划；目前有变化消融计划 | 计划不等于已完成训练 |
| `.codegraph` | 代码关系索引 | 理解代码时优先使用；排除 work/外部大资产等 |
| `.pytest-*`、`__pycache__` | 测试与解释器缓存 | 不作为项目产物或模型版本 |

逐文件的现有导航为 [CODE_INDEX.md](CODE_INDEX.md)。CodeGraph 是辅助索引，结果若命中旧同名函数，应核对完整路径；不能把 fuzzy 搜索返回的历史案例脚本当当前实现。

### 3.3 F 盘资产一级和二级目录

| 根目录 | 主要内容 | 关键提醒 |
|---|---|---|
| `01_源码与应用` | `源码`、`XIAN_R5_APPLICATION`、地图预览依赖 | 存量代码资产；新修改以 D 盘仓库为准 |
| `02_城市成果` | 西安、北京南站、深圳、通用入口新批次 | 每个批次独立，不反向写通用参数 |
| `03_城市输入影像与参考` | 西安、北京南站、北京亦庄、北京通州、南京江北、深圳、其他城市原始影像、公共空间参考 | 影像、有效区、参考几何分别绑定 |
| `04_训练集与标注` | 公共数据集、北京南站、西安本地参考与开发样本 | GT、训练参考、人工核验和城市推理输入不能混用 |
| `05_训练记录与模型` | 按模块管理、通用系统绑定、外部模型及依赖、早期通用实验、西安历史模型 | 当前权重由固定哈希选择，不按修改时间选择 |
| `06_验收与审阅` | 工作区继承、三大模块复核、时序训练/续训、系统贯通、工程验收及城市审阅 | 验收范围要看具体回执 |
| `07_历史归档` | 原封存包、西安旧目录散件 | 可溯源，不自动回退生产 |
| `08_报告与合作` | 西安报告、合作研究 | 报告叙述不替代运行状态 |
| `90_兼容路径与未分组资料` | 原目录兼容映射与未归类资产 | 不应作为新生产默认入口 |

资产根的 `从这里开始.md`、`模型与城市应用范围.md`、`目录迁移清单.csv`、`城市成果索引.csv` 是查旧路径的入口。根目录 `CURRENT_PROGRESS.json`、`PROCESS_RECEIPT.json` 是早期 SpaceNet7 身份审计历史文件，**不是当前云任务进度**。

按模块模型目录：

```text
05_训练记录与模型/按模块管理/
  01_建筑识别/
  02_外立面治理/
  03_位移与配准/
  04_分栋与轮廓/
  05_时序身份追踪/
  06_变化识别/
  07_联合训练待细分/
  时序检测/
    SCanNet_SECOND_20261128/
    SN7_stable_tiny_20261129/
  模块模型资产索引.csv
  历史权重待核清单.csv
```

历史冻结文件有同卷硬链接。覆盖一个路径可能同时改变另一入口的同一实体，因此更新权重应另建版本，不原地覆盖。

### 3.4 各城市案例的现址

| 地点 | 已观察到的产出批次目录 | 解释 |
|---|---|---|
| 西安 | `西安2026-0906/0915/0916/0917/1028/1029/1104/1124/1202`（实际目录名各自带完整年月）、`西安日期待核` | 多轮历史候选、栅格、审阅和冻结结果；不能混作本次最终产品 |
| 西安当前 | `西安三期全域生产_20261202` | 本文当前任务，重点看 `06_全自动全域交付` |
| 北京南站 | `北京南站2026-0807`、`0808`、`0812`、`0819` 对应完整日期目录 | 早期应用、标注/审阅和输出，状态以批次回执为准 |
| 深圳 | `深圳2026-0826` | 独立历史案例 |
| 通用入口试跑 | `通用入口新批次/xian` | 通用接口试跑，不等于本次全域生产 |
| 北京亦庄/通州、南京江北等 | 输入目录和仓库相应审阅/工具 | 输入或研究资料存在，不意味着当前完整城市产品已经交付 |

## 4. 各子项目、模块和历史研究路线

### 4.1 当前三大模块的代码地图

| 功能 | 主要文件/目录 | 读代码要回答的问题 |
|---|---|---|
| 通用应用与清单 | `submeter/application.py`、`application_contract.py`、`application_models.py`、`application_geometry.py`、`application_temporal.py` | 输入是什么、哪些操作只是计划、哪些实际推理 |
| 全图 B0 推理 | `raster_inference.py`、`raster_production.py` | 固定预处理、滑窗、重叠融合、有效区和多尺度证据 |
| 原始对象化 | `raster_objects.py` | 全局连通、跨块拼接、孔洞与像元面积守恒 |
| E3 全图证据 | `facade_refinement.py` | 四方向推理及风险/差异证据 |
| 输入补洞 | `coverage_repair.py` | 同一期真实瓦片、VRT 依赖、局部重算、重建对象 |
| 全域治理 | `full_delivery.py` | 每个阶段、对象状态、坐标、面积与导出逻辑 |
| 全域调度 | `full_orchestrator.py` | 顺序依赖、子进程、重试、续跑、完成回执 |
| V2 位移 | `raster_alignment.py`、`full_delivery.alignment` | 固定模型协议、完整实例上下文、位移应用和不可测情况 |
| 规则身份关联 | `tracking/rules.py` | 距离、IoU、形状、面积、邻域及竞争匹配 |
| 分合组关联 | `temporal_groups.py` | 跨期重叠和已有 R4 链接如何合并，何时生成三态 |
| 辅助复审 | `visual_review.py` | 图像、提示词、解析、低置信再审、几何修复和缺失期恢复 |
| 同卡并发 | `visual_workers.py`、`visual_review_queue.py` | 状态隔离、验证凭据、缓存、失败回退和落库顺序 |
| 面积聚合 | `label_transfer.py`；全域导出在 `full_delivery.py` | 米制面积、像元并集、重叠优先级、NoData |
| 本机回传 | `tools/mirror_full_delivery.py` | 状态镜像、证据卸载、文件哈希、最终本机完成条件 |
| 公共时序确认 | `temporal/state_engine.py` | 日期、质量、连续观测和事件确认；不是全域规则三态的同义词 |

### 4.2 研究路线如何与当前系统对应

这些名称用于解释历史，不意味着都在当前执行。部分目录因保留非源码资料或空目录仍存在，即使对应退役代码已删除。

| 路线 | 主要位置 | 当前理解 |
|---|---|---|
| R13 多视角几何 | `research/building_governance/r13_multiview_geometry` | 几何研究，对不上证据不能当全域地面投影恢复 |
| R14 原生屋顶身份关联 | `research/temporal_tracking/r14_native_roof_association` | 学习式身份候选研究，未替换当前 R4 |
| R15 解码器精修 | `research/building_recognition/r15_native_refiner` | 识别候选研究，B0 仍保留 |
| R16 原生窗口屋顶 | `research/building_recognition/r16_native_roi_roof` | 局部细化研究 |
| R17 独立补检 | `research/building_recognition/r17_independent_roof_proposals` | 独立候选研究；不要与当前同一 B0 多尺度补检混称 |
| R18 细节发现 | `research/building_recognition/r18_native_detail_discovery` | 小目标研究，未据此宣称召回问题解决 |
| R19 LOFT | `research/building_governance/r19_loft_native` | 位置/几何候选研究 |
| R20 分栋、配准和变化诊断 | `research/building_governance/r20_split_alignment_change_diagnostics` | 诊断路线 |
| R21 成对分栋 | `research/building_governance/r21_pairwise_roofs` | 保留研究对照，不是默认全域分栋模型 |
| R22/R23 切口与选择器 | 同一父目录下 `r22_edge_gap_cuts`、`r23_cut_selector_retraining` | 未晋升；已退役部分源码，不因目录仍在而恢复 |
| 西安 2019 治理 | `research/building_governance/xian_2019_citywide_governance` | 历史开发与冻结来源，明确机器绑定时才读固定依赖 |
| 全序列学习关联 | `research/temporal_tracking/xian_r5_learned_fullspan_association_20261027` | 训练/部署候选研究，不代表已获得 physical_id |
| 部署候选一致性 | `research/temporal_tracking/xian_r5_deployment_candidate_alignment_20261027` | 训练候选和生产候选差异研究 |
| ChangeMamba 借鉴 | `research/temporal_tracking/interleaved_scan` | 前后期交错、双向门控递推的轻量实验；不是官方 MambaSCD 复现 |
| 11月25—28日续训路线 | `research/temporal_tracking` 的 overnight、continuation、event_balance、protected_state、direction_adapter、learnability 等；对应 `work/temporal_*` | 以终点报告和退役清单为准，不能读旧 HTML 当仍在训练 |
| 重叠区质量 | `research/alignment/overlap_quality_20261127` | 匀色、几何、视差和羽化分开诊断 |
| 历史西安案例 | `research/historical_xian_reviews` | 图件与历史证据复盘，不自动覆盖新成果 |

### 4.3 并存但不是当前西安主链的项目

**Full20 公共变化检测**：多源孪生 ResNet34 U-Net，输出变化、新建、拆除、两期语义及不确定性。是非默认验证候选，历史北京通州推理结果属于候选变化对象。`V2_ARCHITECTURE.md` 的“V2”指这一变化检测架构，**不是**位置模块的 V2 M_CORR。

**Surface State / Construction Activity / URRS**：研究空地、施工、建筑、地块生命周期及审阅前端。`configs/registry/modules.yaml` 中 `construction_activity_v1` 仍是 experimental candidate；历史文档记录 UCS/URS 图像标签配对不足、正式训练受阻、施工 MTI 未入选。本文没有重新验收这些旧模块或重跑其训练。它们不是西安 stable/addition/demolition 成功的前置条件，不宜为了这次生产把整套施工识别研发也串进来。

**CodeGraph 与 mattpocock/skills**：前者用于代码定位和调用关系；后者的接口设计/行为测试原则曾用于整理。它们不是遥感模型，也不会提高影像精度。用户曾要求利用这些工具，但不能把工具接入当作核心模型已优化。

## 5. 模型、权重、参数与监督资料

### 5.1 当前固定模型

release：`configs/system/release.yaml`，ID `urban_submeter_20261201`。模型注册：`configs/registry/models.yaml`。

| 模型 | 架构/职责 | 当前角色 | 固定权重 SHA256 |
|---|---|---|---|
| B0 | 原始 RSBuilding FoundationEncoderDecoder，Swin-T；可见屋顶 | 当前识别保留基线 | `f71c0c0807e33ef422511e9b24766dbe89e7215d0837ea21d0ffa2d8d185cfa7` |
| E3 step120 | B0 相关结构加独立 64→1 facade head；sigmoid 立面风险 | 通用入口诊断；当前全域扩展执行剔除后复审 | `edd60b9fa93b8f8229c64e3349e72cb49803dc600ac3a6263b7b69af368e100c` |
| V2 M_CORR step3634 | Native-support CostVolume CorrespondencePredictor | 完整实例参考格网位移 | `00d668cb8838aed8537db451c54bed887ccfeb578d1f9c07031b21b5823d65e5` |
| R4 RuleTracker | 距离/重叠/形状/邻域规则 | 当前候选身份关联 | 没有学习权重 |
| Qwen2.5-VL-7B-Instruct | 视觉语言模型 | 本地云端辅助复审 | 以整个模型文件清单回执绑定；见下文 |

三个权重分别在：

```text
F:/亚米遥感系统/05_训练记录与模型/按模块管理/01_建筑识别/B0_retained/checkpoint.pth
F:/亚米遥感系统/05_训练记录与模型/按模块管理/02_外立面治理/E3_step120/checkpoint.pth
F:/亚米遥感系统/05_训练记录与模型/按模块管理/03_位移与配准/V2_step3634/checkpoint.pth
```

机器绑定：`F:/亚米遥感系统/05_训练记录与模型/通用系统绑定/urban_submeter_20261201/MODEL_ROUTING.json` 和 `WEIGHT_PROVENANCE.json`。冻结模型的工厂依赖有历史路径，通过明确清单和哈希使用；不能泛化为生产会搜索整个 research/work。

云端视觉模型回执 SHA256：`aed053603ce506af461d202cf148104b001ed714cf38061bd4b4de9527e76fae`，这是回执文件的哈希，不是单个权重分片的哈希。回执内部逐文件列出模型哈希。

### 5.2 非默认候选与退役模型

| 候选 | 状态/原因 |
|---|---|
| Full20 `full20_multisource_v2` | validation_candidate，非当前生产默认；历史最佳指标 new_pr_auc≈0.78463，不能当本次城市准确率 |
| SN7 `sn7_native_presence_detail_20261129` | 仅 SN7 尺度单期 presence，非默认；不输出物理身份或可证拆除 |
| 两组 SCanNet SECOND | 11月28日曾作为可调用候选验收；12月2日未晋升 checkpoint 的配置退出当前选择表，固定资产留档，适配器保留 |
| 旧 DSIFN/S2Looking 教师 | 历史训练来源，退出当前默认选择表 |
| 后续识别/立面/位移失败试验 | 未获得保留基线的整体收益，不因训练更多步而替换 B0/E3/V2 |

Full20 权重哈希 `70040ca0e688537fd63479589690d5be5eefef859f39763c6b45a09852bc2621`；SN7 presence 哈希 `7b344d1ee130d08ce42b319766e136ce561b643bb8ca430753d3c08c85915616`。本次从注册表核对选择与哈希文字，未重新对所有大权重执行全文件哈希扫描；历史继承和生产 preflight 有逐项验证记录。

### 5.3 当前云端实际参数

下表来自已解析的当前运行清单，不是从旧训练配置猜测：

| 参数 | 当前值 | 含义/限制 |
|---|---:|---|
| metric_crs | EPSG:32649 | 西安当前批次米制面积/匹配投影 |
| epoch_policy | USER_NOMINAL_18_19_20 | 按名义三期生产 |
| facade_threshold | 0.5 | E3 剔除阈值，清理时保留 `e3<=0.5` |
| tiny_pixels | 64 | 小片段复审门槛，单位为像素面积，不是 64 平方米，也不是最小面积删除阈值 |
| supplement_native | 0.35 | 原生屋顶补检条件 |
| supplement_context | 0.8 | 两种上下文概率都要达到的补检条件 |
| association_overlap | 0.2 | 交集面积 / 较小对象面积严格大于该值时建立重叠关联 |
| max_recovery_rounds | 12 | 本批次缺失期恢复最大轮数；代码默认 3 不等于该批次实际值 |
| visual_workers | 8 | 单张 A10 上 8 路独立单图请求，不是 8 卡或图像 batch=8 |
| 对象语义争议 | roof<0.75 或 context2<0.5 | 当前写在代码里的入队条件，未做本城市独立概率校准 |
| 立面争议 | removed_fraction>0.05 或 disagreement>0.15 | 触发复审 |
| 大型/粘连 | 任一边长>1024 像素 | 触发复审 |
| 对象随机抽查 | oid 的固定 SHA256 模100等于0 | 约1%，可复现 |
| 初轮低置信 | confidence<0.7 | 改用三期上下文再问；自报 confidence 不是校准概率 |
| 几何候选阈值 | roof∈{0.5,0.35}，facade∈{0.15,0.3,0.5} | 共六组候选，来自实际局部重新推理 |
| 最终原生上下文复查 | 接受/排除按对应 0.8 置信条件 | 仍可能留下待修复标记 |

公共时序引擎默认值另存 `configs/temporal/default_rules.yaml`：至少2次独立观测、最短180天、最大间隔550天、概率门槛0.55；存在允许 usable/unknown_quality，缺席只允许 usable。**这些不是本批次名义18/19/20全域三态的直接拒判规则。**

R4 当前规则还包含半径 `min(180m,max(25m,2.5×对象尺度))`、距离/IoU/面积/形状/邻域评分等。完整逻辑以 `tracking/rules.py` 为准，不把其中一两个常数误当完整关联协议。

### 5.4 训练集和标注索引

公共数据现址：`F:/亚米遥感系统/04_训练集与标注/公共数据集`。

| 数据 | 目前可提供的监督 | 不应推断出的能力 |
|---|---|---|
| SECOND | 两期语义变化、二值变化；正确标签映射后可构造方向变化监督 | 未变化区域缺少完整语义，不能一律训练为背景或据此取得完整 stable 建筑监督 |
| S2Looking | 建筑新建/拆除方向变化资料 | 不能自动解决任意城市的同栋身份和高楼几何 |
| DSIFN | 二值地表变化 | 不等于建筑新建/拆除或 stable 身份 |
| WHU Building | 单期建筑掩膜/边界 | 不直接提供完整事件时序监督 |
| SN7 / SpaceNet7 | 多期建筑、持续轨迹等研究资料 | 本轮使用影像约3—4.8m，不是亚米小建筑验收集 |
| BANDON | 已有城市/语义变化相关研究资料 | 本文未重新审核全部标签与训练协议，不自动当完整 stable GT |
| FUSU、OpenWUSU512、TSCD、URS、CWLD、train 等目录 | 实际目录存在，可从对应数据审计/适配器继续查 | 目录存在不等于标签已核验、划分可用、任务语义一致 |
| 西安本地参考与开发样本 | 特定区域人工参考、开发核验 | 参考拟合与独立 GT 验收必须分开 |
| 北京南站标注 | 独立地点的相关监督和审阅资料 | 不能直接视为全国测试集 |

历史注册计数：DSIFN Train/Val 3600/340；S2Looking 3500/500；SECOND内部开发划分2668/300；WHU4736/1036。它们是注册划分计数，不是本次重新遍历全部影像的统计。SECOND/WHU 的独立 Test 保留隔离；旧 DSIFN、S2Looking 已使用 Test 不再拿来做新的独立泛化结论。

`configs/registry/datasets.yaml` 仍有 `D:/Data Set/...` 旧路径及 RSBuilding assets blocked 旧状态；与当前 B0 已能推理不是同一状态。这是需要清理的索引滞后，接手时应核对 F 盘现址和实际 manifest，不能按旧 catalog 判定系统完全不可用。

### 5.5 初始参数与完整历史来源在哪里

继承包：`F:/亚米遥感系统/06_验收与审阅/工作区继承_20261124`，包含：

- `参数原文快照/`、`参数原文快照索引.csv`、`参数逐项台账.csv`。
- `代码基线文件SHA256.csv`、`冻结权重与运行依赖SHA256.csv`。
- `模块资产现址核验.csv`、`历史权重待核清单.csv`、训练轮次完整性与补齐清单。
- `real_multiepoch.workspace.yaml`、当时 validate/plan 回执。

历史继承记录为828条资产长度核对、3个权重及447项依赖共450项哈希一致、208项配置原文、134456个展开记录值。最后一个数是结构化台账字段数量，**不是模型参数量**。本文不重复粘贴全部原始台账，也没有重新认证每一轮历史训练；需要精确初始学习率、优化器和采样序列时，按具体 run 对应原文读取，不能用当前推理阈值替代训练参数。

## 6. 两套入口及其重要差别

### 6.1 通用候选应用入口

```text
python run.py system status
python run.py system validate --batch CITY_BATCH.yaml
python run.py system plan --batch CITY_BATCH.yaml
python run.py system run --batch CITY_BATCH.yaml
python run.py system resume --batch CITY_BATCH.yaml
```

由通用 release 和城市 YAML 编译运行。默认保留研究候选边界：E3 诊断、不默认做 roof-minus-facade，V2 位移候选，实际观测日期与可观测性规则保留不确定性。默认资源上限等是小范围运行配置，不等于当前云端全图限制。

validate/plan 只验证清单和计划，不生成城市推理结果。旧 README 的 demo/all/change-all 或旧 xian_r5 integration 命令不能替代当前入口。

### 6.2 全域治理扩展入口

```text
python run.py system full-plan --manifest FULL_DELIVERY.json
python run.py system full-run --manifest FULL_DELIVERY.json
python run.py system full-status --manifest FULL_DELIVERY.json
```

它接续已封存的全图证据，实际执行 E3 剔除、视觉修复、V2、R4、恢复、导出和审计。云端直接运行 `urban_monitor.submeter.full_orchestrator`，Linux 文件锁负责同一输出目录的单写者控制。

当前全域扩展使用同一组 B0/E3/V2 固定权重，但执行策略比通用候选入口更积极。此区别解释了为什么某些文档写“E3只诊断”，而全域代码却实际剔除。应明确记录每个批次实际调用的接口，不能从一个接口的说明推断另一个接口已经做了什么。

### 6.3 不能混为一谈的三种时序能力

1. **像素变化模型**：Full20/SCanNet 等，训练产生变化或两期语义分数。
2. **对象规则与三态生产**：本批次使用 R4、跨期重叠分组、图像复审、漏检恢复形成对象三态。
3. **公共证据确认器**：TemporalStateEngine 消费合格的时间/质量/状态概率，按次数和跨度确认事件。

本批次不是“把11月训练的最佳 SCanNet 和 SN7 权重全接上后生产”。这些新权重未取得足够整体收益，当前实际三态依赖的仍是建筑识别、几何、规则关联和视觉复审。读到历史 stable F1 时必须先问它属于哪一种能力。

## 7. 实际全域生产链逐步解释

```mermaid
flowchart TD
    A[三期源影像与固定模型] --> B[全图B0/E3/多尺度证据]
    B --> C[同一期补洞与证据封存]
    C --> D[全有效区补检与候选对象化]
    D --> E[E3逐对象剔除及初轮复审]
    E --> F[局部重新推理和几何复审]
    F --> G[V2逐对象位移]
    G --> H[非建筑地面残差审计]
    H --> I[R4与跨期分合组关联]
    I --> J[三态候选与事件复审]
    J --> K{发现漏检或误检}
    K -->|是| L[缺失期补检/几何修复/重新关联]
    L --> E
    K -->|否| M[三期建筑与两间隔三态导出]
    M --> N[完整性/类别/面积/哈希检查]
    N --> O[云端DELIVERY.json]
    O --> P[本机下载与逐文件校验]
    P --> Q[LOCAL_DELIVERY.json]
```

### 7.1 上游证据生产

大图分区计算 B0 屋顶概率、原生掩膜、有效区、context2/context4 概率、E3 风险。分区计算需保持全局滑窗坐标和融合规则，不能每个大块独立切割后制造边缝。

多尺度上下文来自相关模型与不同上下文，不能描述为几个真正独立模型投票。上下文有助于排除水边植被，但历史样区也出现密集屋顶粘连，因此不能直接用粗尺度掩膜替代原生轮廓。

### 7.2 coverage_repair 与 preflight

2020存在 `[92672,86528,4096,4096]` 全黑空洞，旧有效区误标有效。已从同一期补充目录找回256张真实瓦片，保留原图，生成VRT覆盖；补洞和1024像元上下文重新执行B0、多尺度和E3，再重新对象化。

preflight 核对源文件、格网、固定权重/依赖、视觉模型、代码及补洞来源哈希。VRT 自身很小，底层依赖必须一起绑定，不能只校验 VRT 文本。

### 7.3 supplement 与 objects

对原候选膨胀16像元以外的有效区，以原生≥0.35且两档上下文都≥0.8提出补检候选；原候选之外全域扫描是一种补漏措施，不能证明没有共同漏检。

对象化保留原始几何 `raw`。E3在每个对象内取风险，剔除高风险像元得到 `clean`，保留所有剩余片段和统计。没有按最小面积直接删除建筑的规则。

但当前补检对象坐标转换有错误，详见第9节。这意味着“supplement/objects已登记完成”不是这部分结果正确的证明。

### 7.4 object_review

触发原因包括补检、小片段、语义不一致、立面争议、完全剔除、大型/粘连和固定随机抽查。普通无触发对象自动通过，不是所有885695条都做VLM。

视觉图包含原图和标注图；黄线为原候选、青线为清理候选。单期图板768×410；底图窗口会限制尺寸并按显示面板缩放，小裁片放大。输入来自源影像，但**不意味着任意大对象都以原始1:1像素显示**，这也是精细轮廓判断的局限。

视觉processor设置 `min_pixels=256×28×28`、`max_pixels=1536×28×28`；生成 `max_new_tokens=512`、`do_sample=False`，证据JPEG质量95，保存后的同一JPEG再载入作为模型输入。固定生成不代表无错误；缩短回答、改变图像分辨率、批量padding或更换推理引擎都可能改变判断，需要单独验收。

Qwen判断 roof_only、facade_only、roof_and_facade、nonbuilding、indeterminate，以及屋顶是否完整；低置信再看三期上下文。每次请求保存模型回执哈希、实际JPEG哈希、提示词和完整回答。语义类别和轮廓完整性都不合格时，要进入几何修复，不能只把一个状态字段改成已审。

### 7.5 geometry_proposals 与 geometry_review

对几何不合格对象做局部B0四方向推理，构造六种屋顶/立面阈值组合，限制与原对象的空间关系并排除其他对象已占有几何，再逐一复审。仍失败时用原生候选与更大三期上下文复查。没有用VLM自由输出的坐标框直接当精确建筑轮廓。

当前已有2215个对象需要这一步，而且初轮复审还远未完成；不能把初轮预计时间当完整交付时间。

### 7.6 alignment 与 registration

V2读取完整实例上下文，输入缩放为模型协议，使用分数掩膜避免极小屋顶在缩放中消失；预测参考格网总位移后平移轮廓，记录dx/dy和面积。无法得到支持位移时保留源位置、明确记录未测得，不伪造有效零位移。

registration 在4096像元块上读取降采样影像，排除建筑邻域，SIFT匹配非建筑地面并记录位移/残差。**该阶段当前是审计，不自动施加第二套地面校正**，以避免与V2总位移重复叠加。因此“位移治理已接入”不能解释成所有局部正射几何问题都会自动修好。

### 7.7 tracking、events 与 event_review

R4在米制几何上按距离、重叠、形状、面积及邻域竞争建立候选track。随后将跨期重叠超过阈值的对象与R4链接组成组：两期都有为stable，只有后期为addition，只有前期为demolition。

组标签只是初始候选。所有新建/拆除、分合组、小stable、非重叠R4连接、轨迹冲突和固定抽查进入视觉复审。视角差异、阴影、颜色变化、位移、边缝和分割边界改变都不能单独证明拆建。

当前事件几何优先取后期存在对象的并集；若只有前期则取前期并集。因此三态面积是**该状态对象组的覆盖面积**，不是自动计算“新增屋顶部分面积”或“消失部分面积”。同一stable建筑扩建的面积如何另列，需要产品定义进一步明确。

另一个待审查的实现边界：事件初审置信低于0.7时会扩大上下文再审，但第二次回答后代码直接记录其选择并置reviewed=1，没有再次依据低置信强制升级处理。终验核对的是状态枚举与对象守恒等，不是独立的低置信事件精度门槛。因此“所有事件已经复审”也不能被理解为“所有困难事件已可靠解决”。

### 7.8 recovery 与循环

如果复审认为某期漏了真实屋顶，登记缺失期恢复任务，执行该期局部B0实际推理，加入可支持几何，再复审、位移和重新关联两个间隔。误检排除也需要重建事件，不能留下引用已删除对象的事件。

最大12轮是有限尝试预算，不保证收敛。达到预算仍存在几何/恢复矛盾时，不应签发最终完成回执。

### 7.9 export、audit 与本机回传

导出三期建筑mask/outline、两间隔三态及边界、建筑和事件GPKG、面积CSV、对象库和复审证据。审核对象是否在适用间隔恰好出现一次、复审/修复/位移是否完成、恢复是否闭合、类别是否合法、栅格网格和哈希是否一致。

云端 `DELIVERY.json` 只表示云端处理完成。Windows 回传器下载清单文件，逐个验证字节数和SHA256，全部通过才写 `LOCAL_DELIVERY.json`。不能只看到几个TIF下载成功就释放实例。

## 8. 当前西安输入、运行环境与进度

### 8.1 影像规模

源根：`F:/亚米遥感系统/03_城市输入影像与参考/西安/亚米市区底图`。

| 标签 | 源相对路径 | 原始SHA256 |
|---|---|---|
| 2018 | `xa180429_combined/xa180429_zoom_20.tif` | `350e601ff330f8d1c64ec00bdddc90fe4ff3f989ff2104306be5174cc2e23cbb` |
| 2019 | `xa190101_combined/xa190101_zoom_20.tif` | `73537c0696a13cd0c9264bab18ac71b0191082c118b21a7a76a067ada9ea61b0` |
| 2020 | `xa201231_combined/xa201231_zoom_20.tif` | `93319a5d921a48a607f0e86e1ba77e7ce40462de8990ca87b9baddf18011a9c0` |

每期154880×101120=15,661,465,600像元，约156.61亿像元；三期约469.84亿像元。不是几张小图。全域指这些底图的有效覆盖，不能直接写成整个西安市行政面积。源格网为地理坐标，矢量面积使用EPSG:32649；真实GSD和覆盖随格网/纬度计算。

2020当前生产源已是 `outputs/full_delivery_v6/source_repair/2020/source.vrt`，不是未经补洞的原始2020文件。对应 evidence、facade、objects 也由 `REPAIRED_MANIFEST.json` 指向重算产物。

### 8.2 云端目录和解释器

实例ID：`i-0jlgaxnwtjq9qpyxdj24`。操作账号root，公网连接信息保存在本机运维配置；交接正文不包含私钥内容。

```text
/root/urban-production/xian_full_20261202/
  inputs/                    三期输入及参考
  evidence/                  封存的B0、多尺度、有效区、原对象
  models/                    B0/E3固定运行包
  alignment/                 V2固定运行包
  visual_model/              Qwen模型文件
  runtime/bin/python         几何与遥感计算环境
  review_runtime/bin/python  视觉模型环境
  auto_source_v7/            原冻结源码
  auto_source_v9/            已通过并发验收的新执行源码
  source_repair_inputs/      真实补洞输入和来源
  logs/VISUAL_RUNTIME_READY.json
  outputs/facade_refinement/
  outputs/full_delivery_smoke_v3/
  outputs/speed_workers_20261203/
  outputs/full_delivery_v6/   当前全域数据库、状态和未来产品
```

视觉环境历史已核对为PyTorch2.6、Transformers4.51.3、BF16、SDPA。几何环境本次复现读取Rasterio1.4.4。当前磁盘394G，已用约357G，可用约21G；`df`同时显示95%占用，数值受文件系统保留块影响。需关注几何候选、证据及大TIF增长。

### 8.3 当前清单的正确顺序

最初清单 `FULL_DELIVERY_V6.json` 已被受控运行升级接续。**重启时不要随便仍用旧清单**，否则与现有输出身份不匹配。

当前调度器入口清单：

```text
/root/urban-production/xian_full_20261202/outputs/full_delivery_v6/runtime_upgrades/20261203T121300Z/MANIFEST.json
```

其身份哈希：

```text
346abb6a0dc827f4edd11dde48b72b45f464c3666cea889d1d2bc73338a4f56e
```

完成coverage_repair后，实际阶段使用输出中的 `REPAIRED_MANIFEST.json`；当前解析清单哈希：

```text
daf12487c400d7bde7b46d36f7ce6123fe0db2dc39e5ef6e1d207743d6453215
```

`LATEST_RUNTIME_UPGRADE.json` 指向当前升级；状态记录是历史事实，不保证其PID今天仍活着。`source_root` 为auto_source_v9；release_path仍显式指向auto_source_v7的冻结release文件，这是有意保持版本绑定，不应擅自改成“最新”。

### 8.4 本机当前成果位置

```text
F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/
  00_生产清单/
  01_单期建筑/
  02_间隔变化/
  03_质量与视觉复核/
  04_日志与回执/
  05_全流程治理/
  06_全自动全域交付/
```

当前关注最后一层的 `全自动生产进度.html`、`PIPELINE.json`、`CURRENT.json`、`VISUAL_SPEED_PROGRESS.json`、未来的 `LOCAL_DELIVERY.json`。前面的原生建筑TIF已存在，不代表全域治理后的最终产品。

本机回传配置在仓库 `work/full_auto/MIRROR.json`；其包含连接配置，不应把私钥或访问凭据复制给外部AI。源码 `tools/mirror_full_delivery.py` 可阅读，配置路径由本机操作者使用。

### 8.5 本次直接发现的运行状态缺陷

实例22:35重启后，原调度器没有恢复。进度页读取旧JSON并显示当前页面刷新时间，容易让人把“页面刚刷新”误认作“任务正在执行”。`full_orchestrator.py` 的异常处理能捕获进程内错误，但不能在整机重启时自己继续运行；目前也未见存活的外部自动恢复服务。

需要补足：开机恢复服务、单写者锁、PID/命令/启动时间核对、heartbeat超时、boot_id、进度不增长检测，以及准确显示 stopped/stale/failed。不能只检查JSON的stage字段。

## 9. 新发现的补检坐标错误：必须先修

### 9.1 数据契约

`full_delivery.Job` 的对象库要求 `raw/clean/geom` 使用**源图像素边缘坐标**。只在输出/面积计算时通过源影像affine转换到地理坐标，再到米制坐标。

B0对象从GPKG读取后执行 `pixel_transform(..., ~j.aff)`，符合该契约。补检对象走另一分支：

```python
band = rasterio.band(s, 1)
for q, v in shapes(band, mask=band, connectivity=8,
                   transform=Affine.identity()):
    if v == 1:
        yield ..., 'SUPPLEMENT', make_valid(shape(q))
```

代码以为显式identity会得到像素坐标。但是云端Rasterio1.4.4对Band输入读取数据集transform，结果仍是地理坐标；随后未转换就写入像素坐标链。

### 9.2 两种独立证据

**真实库证据**：取样补检对象UID249841，raw bounds为 `[109.0126749873,34.4325175881,109.0127044916,34.4325256348]`，显然是西安经纬度量级；该对象统计 `pixels=0`、`raw_area_m2≈1.53e-11`。其他样本同样异常。

只读聚合：

| 期次 | 补检对象数 | stats.pixels=0 | 已复审 |
|---|---:|---:|---:|
| 2018 | 18,289 | 18,289 | 0 |
| 2019 | 15,866 | 15,866 | 0 |
| 2020 | 14,672 | 14,672 | 0 |
| 合计 | 48,827 | 48,827 | 0 |

**同环境最小复现**：在内存建立3×3栅格，中心像元为1，transform=`Affine(0.1,0,108,0,-0.1,35)`：

```text
预期像素bounds：       [1, 1, 2, 2]
shapes(Band,identity)：[108.1, 34.8, 108.2, 34.9]
shapes(array,identity)：[1, 1, 2, 2]
```

该复现不读写生产影像，不修改生产库。原始输出保存在本机 `work/handoff_20261203/SUPPLEMENT_COORDINATE_PROBE.txt`；核心结果已完整写在本文，外部AI无需拿到整个数据库才能理解错误。

### 9.3 影响与修复范围

这些对象被错误识别成“极小、语义不一致、完全剔除”；`facade_applied=true`不代表有效像元真的被处理。随后若送视觉模型，会截取错误位置的影像。先前统计“小于1平方米的待审片段”包含这批错误面积，**不能全部解读为真实小建筑或正常分割噪声**。

该错误影响补检分支；不能据此认定全部B0几何也错。48,827条尚未复审、全域事件未生成，为局部迁移修复提供条件。已生成的supplement栅格与其矢量对象要分别验证，不能因为矢量错就删除所有源证据。

建议修复顺序，尚未执行：

1. 备份数据库和运行清单，记录补检uid/oid/epoch与现有引用；使用SQLite一致性备份，运行时不要只复制主文件而遗漏WAL。
2. 明确Band输出坐标，再按补检栅格transform的逆变换得到像素坐标；或者用可控分块数组显式polygonize。避免将几十亿像元整图读入内存。
3. 对整像元对象验证roundtrip、栅格化像元支持、面积、孔洞、8连通、跨块边界和三期坐标一致性。
4. 按来源重建这48,827条的raw/clean/geom/meta与空间索引，保持可追溯身份，清除仅由错误坐标产生的状态；不要删除已经有效的B0复审成果。
5. 加入“有效候选却零像元支持”的拒收/诊断检查，然后重新统计复审队列和三天预算。

补检候选修正后可能仍需要复审，数量未必减少。**修坐标是准确性修复，不是可以直接把48,827条从任务中删掉的加速方案。**

## 10. 对象、身份、三态、面积和交付数据结构

### 10.1 SQLite主表

数据库：云端 `outputs/full_delivery_v6/governance.sqlite`，WAL模式，synchronous FULL。

| 表/字段 | 含义 |
|---|---|
| objects.uid | 本批次对象唯一整数ID，不是已认证的物理建筑永久ID |
| epoch / oid / origin | 期次、原候选ID、B0或SUPPLEMENT等来源 |
| raw | 原始候选几何WKB，像素坐标 |
| clean | 立面清理/修复后几何WKB，像素坐标 |
| geom | 当前治理后几何，应用V2后可能与clean不同 |
| meta | 统计、复审原因、模型回答、几何修复、位移和面积等JSON |
| reviewed | 此对象初轮处理状态；1不必然表示做过VLM，更不等于最终精度合格 |
| aligned | 是否完成该对象的位移阶段处理；无支持位移时也需要明确处理记录 |
| retained | 是否作为建筑保留；误检应有排除证据 |
| object_index/event_index | R-tree空间索引，几何变更需同步 |
| events | interval、state、before_ids、after_ids、geom、meta、reviewed |
| reviews | kind、target、response、image_sha、model_sha、created；一对象可多条 |
| progress | 断点键值，不是最终交付证书 |
| geometry_proposals | 每个待修对象的候选几何和方案 |
| r4 | 对象uid到候选track的关联 |
| recovery | 缺失期恢复任务及状态，进入对应阶段才有实际内容 |

### 10.2 三态定义和容易误解的地方

- stable：同一个关联组在前后两期均有受支持的建筑存在证据；不等于“影像没变化”，也不等于“两个时期都没识别出建筑”。
- addition：前期没有、后期有；前期缺图或漏检不能直接当缺席。
- demolition：前期有、后期没有；阴影、视角、位置偏移、分割缺口不能直接当拆除。

当前分合组能减少分割碎片引起的假变化，但不提供已认证的physical_id。同一位置拆旧建新、部分扩建、建筑合并或相邻屋顶混连，仍可能需要更精确的产品定义和证据。

### 10.3 栅格编码

三态：0=背景，1=stable，2=addition，3=demolition，255=无共同覆盖。无数据不是UNKNOWN业务建筑，更不能涂成stable。建筑mask：1=建筑，0=背景，255=无覆盖。

空间重叠时单波段只能显示一个类别：当前覆盖顺序为stable、demolition、addition，后者覆盖前者，并记录原始重叠像元数。这是表示策略，不是证明物理冲突已解决。

### 10.4 面积口径

栅格统计按有效覆盖内像元并集计算，地理坐标格网逐行计算椭球像元面积。矢量统计投影到EPSG:32649算平面面积。分别保留，允许因栅格化而有可解释差异；不能把经纬度平方当平方米。

这些是可见屋顶/治理几何覆盖面积，不是楼面面积。没有相机模型、DSM/高度或足够几何证据时，不能宣称恢复了真实地面基底或建筑物理表面积。平移不改变像素平面几何面积；投影后的微小差异需按计算口径解释。

## 11. 历次训练和提速尝试究竟获得了什么

### 11.1 11月28日：监督修复与SCanNet

修正SECOND标签解释：变化区非零语义不能扩展成未变化区完整语义；同类变化仍保留二值变化监督。这是实质的数据监督修复。

普通/一致性两组各10000步，独立重载和新后端各1200窗口复算一致：

| 指标 | 普通组 | 一致性组 |
|---|---:|---:|
| 新建F1 | 74.1426% | 74.5997% |
| 拆除F1 | 55.1810% | 50.7684% |

一致性组拆除下降约4.41个百分点，因此没有替换保留路线。9000步曾有主机内存分配失败，恢复完整训练状态后补齐验证；不能把旧失败日志当现在仍在训练。

这些是重复使用的内部开发验证，不是西安全域建筑准确率。与论文官方宣传结果的差距涉及架构、监督范围、裁剪/分辨率、初始化、训练预算、划分和指标，不应只怪“步数少”或直接横比不同F1。

ChangeMamba启发的interleaved_scan是在孪生ResNet34 U-Net上加双向门控递推，不是官方MambaSCD。后续采用完整SCanNet对照也没有得到拆除的稳定整体收益。外部仓库可以作为研究对照，不是拷贝模型名称就获得其论文精度。

### 11.2 11月29日：stable和微小拆除

错误分解发现stable漏判与至少一期presence错误高度重叠，微小拆除也是如此；这是诊断关联，不是已证明的因果分解。

修复公共状态引擎的重复日累计、缺席质量门槛、不可观测期拼接、最长间隔和最短跨度不生效问题。代码回归通过不应折算为城市F1提升。

原生、细节残差、BN统计更新三组各3000步；896内部窗口、36持续序列审计：

| 指标 | 起点 | 原生 | 细节残差 | BN更新 |
|---|---:|---:|---:|---:|
| presence组合stable F1 | 50.03% | 53.20% | 53.39% | 52.05% |
| 微小拆除命中像素/849 | 105 | 92 | 93 | 87 |

细节残差仅保留单期presence候选，没有晋升事件模型。105→93是微小拆除像素命中，不是105栋→93栋。SN7本轮影像约3—4.8米像元，不能用该结果证明亚米小建筑召回。

### 11.3 12月1—2日：工程整理与治理贯通

提取通用核心、固定release、分离城市案例和全局参数；从当前工作树删除317项已退役源码/配置/专属测试，清单在 `docs/validation/system_20261202/RETIREMENT.json`。历史源码通过Git/归档保留，不能由生产入口自动回退。

之后核查发现旧全域结果只有原生候选与风险图，实际E3剔除和V2治理未做，因此增加全域治理扩展和视觉修复链。这是工程补齐，不是已有成品精度自动提高。

### 11.4 12月3日：补洞、概率解码和视觉提速

已修复2020缺图、uint8概率需要除255、微小目标显示和轮廓遮挡等问题；真实样区第三版走通恢复、导出、审计。样区通过不等于全域通过。

普通图像batch=2/4/8初测吞吐1.54/2.14/2.55倍，但32样本出现8/8/11处判定路径变化，包括拆除与stable差异。未部署。没有独立GT时，这只证明结果改变，不能自动证明哪一组更准确。

后来改成共享不可变权重、模型包装/processor/请求状态/CUDA stream隔离的单图并发。初筛2/4/8路约+12%/+16%/+16%；8路1000回放零判定路径差异；32真实待处理对象串行148.3986秒、并发134.6708秒，**端到端1.10194倍**。20:13已受控部署，固定模型与几何决策保持一致。

21项相关本机测试、云端切换/失败恢复隔离测试通过。这些验证支持本次部署一致性，不是全国独立精度证明，也没有验证整机重启自动恢复；本次重启停机暴露了后一项缺口。

## 12. 当前现实堵点及优先级

| 优先级 | 问题 | 已知事实 | 下一步应该验证/处理 |
|---|---|---|---|
| P0 | 补检坐标错误 | 48827条全为零像元支持，Band行为已复现 | 修坐标契约、局部重建、回归和队列重算 |
| P0 | 重启后任务停止而页面仍显示运行 | 原PID不存在、boot时间更新、GPU空闲 | 正确恢复及开机守护、过期状态识别 |
| P1 | 视觉复审量失控 | 547924条待审，约1050条/小时 | 校准入队、归并上下文、对象级证据复用 |
| P1 | 无全流程实测耗时 | 仅小样区贯通，仍无全域V2/事件/导出时间 | 分层样区测完整链、外推GPU/CPU/I/O预算 |
| P1 | 补检不一定覆盖真漏检 | 依赖原B0和同模型上下文、原候选膨胀外才扫描 | 独立漏检抽查、邻近漏建/粘连专项 |
| P1 | 外立面/几何修复难闭合 | 当前2215初审对象待修；VLM曾误接受高层立面 | 独立轮廓检查、候选质量与复审误差评估 |
| P1 | stable/微小拆除仍未获可靠验收 | 训练对照无稳定整体提升、当前城市无独立事件GT | 亚米尺度分层人工/GT验收及上游presence诊断 |
| P1 | 事件二次低置信未强制升级 | 再审后直接落三态，reviewed不等于高可信 | 明确疑难证据升级与独立复核策略 |
| P1 | 状态与面积产品定义不足 | stable用后期组几何，表示优先级可覆盖重叠 | 明确部分扩建/同地重建/分合的输出规则 |
| P2 | 单卡阶段串行、部分逐对象计算 | VLM初轮并发；几何/事件仍较串行；V2逐对象 | 有测量依据后做批量读取、同区域共享和流水线 |
| P2 | GPU之外的瓶颈 | 大图随机读、crop、JSON生成、FULL同步写盘 | 分段profile，不能仅看GPU利用率 |
| P2 | 云磁盘余量紧张 | 约21G可用，证据/候选/导出仍将增长 | 增长率和导出空间预算、验证后卸载证据 |
| P2 | 多入口与文档过期 | 老入口诊断/新入口实际治理；旧PID与旧source路径 | 统一当前指针和能力/执行状态说明 |

### 12.1 复审数量为什么这么大

当前只读快照中：

| 复审原因组合 | 数量 |
|---|---:|
| 仅semantic_disagreement | 282070 |
| tiny + semantic_disagreement | 119657 |
| 仅facade_disagreement | 71264 |
| omission_candidate + tiny + semantic_disagreement + fully_filtered | 48353 |
| 上一类再加random_audit | 474 |

仅语义争议就占待审约一半。当前条件是roof低或context2低任一即可入队，不是经验证的错误概率模型。历史实查有roof≈0.865、context≈0.097、面积≈51.37m²的候选；需要判断是上下文尺度影响还是实际误检，不能仅据高roof分直接放行。

面积分组：<1m² 114866条，1—5m² 65653，5—20m² 76044，≥20m² 291361。**<1m²中包含48827条错误坐标补检对象**。修正前不得用该分布估计真实建筑大小，也不得据此设计删除阈值。

### 12.2 为什么更多训练、更多复审不必然更准确

模型学习的标签可能只覆盖变化区；图像尺度可能不足以分辨目标；候选图几何可能错误；多个证据可能来自同一模型、误差高度相关；VLM还可能依赖轮廓提示或误认墙面。加训练步数、重复问同一模型、把所有片段都审一遍，都不能替代正确标签、坐标、目标定义和独立验收。

### 12.3 目前什么可以叫“全自动”

代码能串联阶段、失败重试、从对象断点续跑、做有限恢复循环和校验回传。但仍依赖环境可用、运行器存活、有效候选/几何，以及有限规则能解决冲突。当前缺少整机重启自恢复与可靠停滞检测；不能称作无人值守生产运维已经完全闭合。

## 13. 三天目标的计算与改造选择

### 13.1 当前路径的时间账

并发上线后此前约7655秒处理2240对象，约1053对象/小时。按547924剩余量计算：

```text
547924 / 1053 ≈ 520 小时 ≈ 21.7 天
```

这仅为初轮对象复审，假设持续运行且后续对象复杂度类似；不含几何修复、V2、关联、事件复审、恢复、导出、传输。当前已经停机，不能把该值当确定完成日期。

若72小时中预留24小时给后续环节，48小时仅能处理约5.05万次同等复杂度任务。这意味着单卡目标需减少约九成昂贵初轮处理量，且还要验证后续是否真能在24小时完成。这个比例是预算约束，不是已证明可以无损做到的优化收益。

此前“8卡约2.8天”是初轮对象复审的理想线性外推，不包含其他阶段、数据复制、I/O、全局合并或验证，不能当全流程工期承诺。

### 13.2 建议优先做的简化

1. 先修错误坐标和进程恢复，避免让GPU处理无效证据。
2. 全域B0、E3、覆盖和位移治理保留，复用已封存证据，不重新训练/重算整城。
3. 将能够可靠确认的同栋碎片组织成复审任务，保留每个源片段身份和几何；相邻并不自动同栋。
4. 用三期联合证据安排真正疑难对象，避免同一目标在对象、几何、事件阶段重复解释相同内容；证据或轮廓改变时仍需重新验证。
5. 在独立分层样区验证“哪些可以自动通过”，保留随机漏检审计和小建筑专项；不能只以新旧答案一致代替GT正确性。
6. 测量整个链条再决定并行：邻域缓存、分块读、请求准备流水线、V2批处理、CPU几何与I/O、分区导出和后期全局校验。

这些是建议，当前没有部署新的分层放行规则或跨期联合复审后端。当前已上线的只有经过验证的8路独立请求。

### 13.3 增开算力的适用条件

如果可验证的减少复审不足以满足时间，应计算新增GPU能解决的部分。多机不能直接共同写一个SQLite文件；需要独立任务分片、不可变输入、结果回执、单写者合并、跨分区对象/事件去重和全局验收。

可以优先扩展互相独立的疑点审查任务，但全局关联、数据复制、磁盘和导出不必然线性加速。当前没有新实例，也未采购；请其他AI给出带工作量与瓶颈依据的方案，而不是“上8张卡即可”。

### 13.4 推荐时间预算，但不是承诺

- 前6小时：P0修复与回归、代表性样区全链计时、误差/复审调用量评估。
- 随后42小时：仅使用验证通过的策略执行主要全域治理和三态。
- 最后24小时：疑难修复、产品导出、面积/对象守恒、回传及核验。

若第一阶段证明单卡不满足，应立即给出真实差距及资源/期限选择，不能用未知改stable、跳过治理或降低有效分辨率来伪装按时完成。

## 14. 建议其他 AI 重点审查的问题

请围绕具体代码和证据回答，而不是泛泛推荐新的大模型：

1. **坐标契约**：如何修复Band polygonize坐标错误，并对像素、地理、米制三类几何建立可执行边界？怎么只修补检对象而不破坏B0已完成证据？
2. **完整性**：全域补检使用原候选16像元膨胀排除，有没有漏掉靠近已有建筑的小建筑？哪些独立检查能衡量共同漏检？
3. **入队校准**：context2<0.5是不是过宽？分辨率/尺度改变如何影响分数？如何用独立审阅样本决定自动通过，而不通过调阈值掩盖错误？
4. **对象粒度**：怎样先组合相关碎片/跨期候选，再做一次有效联合复审，同时不合并相邻不同建筑或掩盖部分拆除？
5. **视觉证据分辨率**：大目标在378像素面板里是否足以判断外立面和边界？是否需要可分块、可放大、逐部位验证的证据？
6. **VLM能力**：自报置信是否可靠？高层立面、阴影、小屋顶的复审误差怎么校准？是否可以用更便宜的专用判别器承担一部分任务，如何证明有效？
7. **位移语义**：参考影像质量和V2训练域是否足以支持当前位移？地面残差只审计不校正是否满足用户“全流程治理”的期望？
8. **时序定义**：同地拆旧建新、部分扩建、粘连分离如何表示？stable面积和新增面积要不要分对象组覆盖与真实新增部分两类？
9. **计算复杂度**：初审/修复/位移/关联/事件/导出各自实测调用量、秒数和内存是多少？哪项优化真正改变总时长？
10. **运维**：如何用systemd或等效机制实现重启恢复、单写者、heartbeat与boot_id一致性，同时避免双实例写库？
11. **验收**：缺少全城GT时，如何做空间分层随机样本、困难样本、事件方向和小目标的独立复核，给出带置信区间的误差估计？
12. **三天可行性**：在单A10下哪些工作必须做、哪些可复用、哪些可以并行？若做不到，需要多少额外有效吞吐而不是多少名义显卡？

希望输出：问题优先级、证据、最小修改、迁移方式、质量验证、速度预算、无法保证的范围。请分开“已证实bug”“待验证假设”“可选研究方向”。

## 15. 接手检查、恢复与验证方法

### 15.1 先做只读检查

本机：

```powershell
Set-Location 'D:\Codex\Urban-Renewal-Monitoring-Platform'
git status --short
git log -5 --oneline
Get-Content -Encoding UTF8 'docs/REMOTE_SENSING_WORKSPACE_HANDOFF_20261203.md'
Get-Content -Encoding UTF8 'configs/system/release.yaml'
```

云端SSH连接后，只读检查示例：

```bash
date -Iseconds
uptime -s
nvidia-smi
df -h /
pgrep -af 'urban_monitor.submeter.full_orchestrator|urban_monitor.submeter.full_delivery'
cat /root/urban-production/xian_full_20261202/outputs/full_delivery_v6/PIPELINE.json
cat /root/urban-production/xian_full_20261202/outputs/full_delivery_v6/CURRENT.json
cat /root/urban-production/xian_full_20261202/outputs/full_delivery_v6/LATEST_RUNTIME_UPGRADE.json
```

同时核对状态时间戳、当前boot时间、进程命令行和实际对象计数增长。`pgrep`输出可能包含检查命令本身，不能误当工作器。

只读SQLite示例，不需要sqlite3命令行工具：

```python
import sqlite3
p = '/root/urban-production/xian_full_20261202/outputs/full_delivery_v6/governance.sqlite'
db = sqlite3.connect('file:' + p + '?mode=ro', uri=True)
print(db.execute('select origin,reviewed,count(*) from objects group by origin,reviewed').fetchall())
print(db.execute('select aligned,count(*) from objects group by aligned').fetchall())
print(db.execute('select count(*) from events').fetchone())
print(db.execute("select epoch,count(*),sum(json_extract(meta,'$.stats.pixels')=0) from objects where origin='SUPPLEMENT' group by epoch").fetchall())
```

### 15.2 恢复入口和不能直接做的事

当前调度器的准确调用形式如下，用于定位恢复点；**不要在坐标修复方案与数据库备份未准备好时盲目运行**：

```bash
PYTHONPATH=/root/urban-production/xian_full_20261202/auto_source_v9/src \
/root/urban-production/xian_full_20261202/runtime/bin/python \
  -m urban_monitor.submeter.full_orchestrator \
  --manifest /root/urban-production/xian_full_20261202/outputs/full_delivery_v6/runtime_upgrades/20261203T121300Z/MANIFEST.json
```

若修复改变源码，必须创建新的受控源码/清单和迁移记录，不能原地改auto_source_v9导致封存哈希失效，也不能简单关闭哈希校验。旧 `upgrade_visual_workers.py` 限定的是视觉后端三文件变更，不适合直接拿来批准full_delivery坐标修复；需独立处理迁移允许范围。

已有阶段完成标记会使`objects`整阶段跳过。因此只改代码再重启，不会自动修复库中已有错误对象；必须有数据迁移/重建步骤。

### 15.3 测试与验证的合理范围

本机解释器：`C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe`。

既有相关测试入口可从 `tests/` 中按full、visual、coverage、probability、temporal等名称定位。本机已有项目依赖目录 `work/system-test-deps`；运行命令需按当前环境核对，不要随意切到历史`.venv-gpu`。

坐标修复至少需要：有真实非单位transform的Rasterio Band复现、像素roundtrip、补检有效支持、8连通和孔洞、三期不同源路径、稳定uid或映射、受影响对象单独重建、旧B0成果不变。速度改造则需要真实端到端样区、任务复杂度分层、决策与几何/面积对照、独立精度样本。

本次交接文档没有执行新模型训练，也没有把新发现的坐标测试加入正式测试集；最小复现已运行并记录，下一次实现修复时应转为回归。

### 15.4 凭据和数据传递

其他AI若只是给建议，本文已包含理解架构和堵点所需信息。需要继续看代码时，先提供文档索引和目标文件，不要上传整个F盘或私钥。需要复核影像时，选择有来源/坐标的代表性裁片、原始与治理轮廓及对应元数据；不能仅给最终彩色叠加图。

## 16. 最终交付清单和验收边界

### 16.1 当前代码预定的产品名称

```text
products/
  2018/buildings_2018.tif
  2018/buildings_2018_outline.tif
  2018/buildings_2018_AREA.json
  2019/buildings_2019.tif
  2019/buildings_2019_outline.tif
  2019/buildings_2019_AREA.json
  2020/buildings_2020.tif
  2020/buildings_2020_outline.tif
  2020/buildings_2020_AREA.json
  2018_2019/states_2018_2019.tif
  2018_2019/states_2018_2019_outline.tif
  2018_2019/states_2018_2019_AREA.json
  2019_2020/states_2019_2020.tif
  2019_2020/states_2019_2020_outline.tif
  2019_2020/states_2019_2020_AREA.json
  buildings.gpkg
  events.gpkg
  area_summary.csv
  PRODUCTS.json
```

另需governance.sqlite、visual_evidence、tracking、registration记录、源/模型/运行清单、补洞来源、云端和本机交付回执。上表是**预定输出结构，不是本次全域已生成文件清单**。

### 16.2 自动审核检查什么

- 对象与事件无未处理复审项，所有对象完成位移阶段处理。
- 保留对象无待修几何，缺失期恢复无未闭合状态。
- 每个保留对象在每个适用间隔恰好出现一次，事件不能丢对象或重复算对象。
- 三态编码合法，背景与无共同覆盖单列。
- 三期加两间隔共五组主栅格齐全；格网、尺寸、CRS和哈希一致。
- 文件清单回传，长度及SHA256逐项通过。

### 16.3 自动审核还不能证明什么

对象守恒只保证已有候选没有被流程漏掉，不能证明未被任何模型检测到的真实建筑不存在。类别字段合法不代表类别正确。哈希正确不代表屋顶边界正确。VLM给出高置信不等于独立GT确认。最终还需要代表性影像复核和目标尺度精度评估。

因此可以同时追求“每条输出都有明确状态”和“如实记录证据强弱”，但不能用全量字段填满来宣称绝对精准、零遗漏。最终是否释放云实例，应以产品与证据已校验回传为前提。

## 17. 权威文档索引及历史矛盾辨别

### 17.1 推荐查阅顺序

| 文档/清单 | 用途 |
|---|---|
| 本文 | 从零理解、当前堵点、最新只读状态及未实现建议 |
| [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md) | 通用release、模块边界、城市隔离 |
| [FULL_AREA_AUTOMATION.md](FULL_AREA_AUTOMATION.md) | 当前全域扩展的处理/导出规则 |
| [MODULE_STATUS.md](MODULE_STATUS.md) | 当前默认/候选资格 |
| [MODEL_AND_CITY_SCOPE.md](MODEL_AND_CITY_SCOPE.md) | 多城市与资产分层 |
| [UPDATES_20261128_20261203.md](UPDATES_20261128_20261203.md) | 11月28日以后更新摘要 |
| [XIAN_72H_REVIEW_PLAN_20261203.md](XIAN_72H_REVIEW_PLAN_20261203.md) | 22:22时的三天预算；晚间新发现以本文为准 |
| [WORKSPACE_INHERITANCE.md](WORKSPACE_INHERITANCE.md) | 历史资产、初始配置和冻结继承 |
| [SYSTEM_INTEGRATION_20261128.md](SYSTEM_INTEGRATION_20261128.md) | SCanNet终点与选择决定 |
| [STABLE_TINY_UPDATE_20261129.md](STABLE_TINY_UPDATE_20261129.md) | presence、stable和小拆除负结果 |
| [validation/system_20261202/ACCEPTANCE.md](validation/system_20261202/ACCEPTANCE.md) | 系统整理工程验证 |
| [validation/system_20261202/GOVERNANCE_EXECUTION_AUDIT.md](validation/system_20261202/GOVERNANCE_EXECUTION_AUDIT.md) | 旧成果未执行实际治理的核查 |
| [validation/full_automation_20261203/ACCEPTANCE.md](validation/full_automation_20261203/ACCEPTANCE.md) | 全域扩展工程和样区验证 |
| [validation/visual_speed_20261203/ACCEPTANCE.md](validation/visual_speed_20261203/ACCEPTANCE.md) | 被拒绝的图像batch提速 |
| [validation/visual_workers_20261203/ACCEPTANCE.md](validation/visual_workers_20261203/ACCEPTANCE.md) | 独立请求并发部署验证 |
| [CODE_INDEX.md](CODE_INDEX.md) | 源码/配置/文档逐文件索引 |
| `docs/history/` | 退役注册、旧README、旧模块状态 |
| `F:/亚米遥感系统/城市成果索引.csv` | 所有已登记城市批次、现址、旧址、日期和资格 |
| `F:/亚米遥感系统/05_训练记录与模型/按模块管理/模块模型资产索引.csv` | 历史模块资产和规范现址 |

### 17.2 必须主动识别的文档冲突

1. `applications/cases/xian/production_20261202.md` 记录早期“E3/V2尚未执行”；当前对象化已做初步E3，但V2仍未开始。应按阶段和时间解释，而不是删除历史事实。
2. `full_automation_20261203.md` 的旧入口仍写FULL_DELIVERY_V6/auto_source_v7；当前并发升级入口见LATEST_RUNTIME_UPGRADE，执行源码为v9。
3. 22:22报告写生产运行中；23:46实查发现22:35重启、任务未恢复。静态报告不是实时状态。
4. 22:22报告将小于1m²待审量作为片段规模诊断；本次发现其中全部补检对象面积错误，需要重算。
5. 通用release写E3诊断、cloud_enabled=false、时间/像素小上限；全域扩展使用独立manifest运行云生产，不能只读release就说云端没治理代码。
6. 11月28日SCanNet已登记候选；12月2日未晋升checkpoint配置已退出当前默认选择表。历史“接入”不等于当前生产选用。
7. `research/README.md`与某些旧子项目README列有已退役路线；当前路由、Git跟踪文件和退役清单优先，目录存在不等于激活。
8. `docs/PROJECT_REGISTRY_ACCEPTANCE.md`是7月注册验收，含当时CUDA/RSBuilding受阻状态；不能拿它覆盖12月已成功运行的冻结B0。

### 17.3 本次证据留存与未完成事项

本机只读快照：`work/handoff_20261203/CLOUD_SNAPSHOT.json`，包括云清单、解析清单、PID/boot核查、数据库统计和已通过并发pilot。坐标复现：同目录 `SUPPLEMENT_COORDINATE_PROBE.txt`。快照不是持续监控程序，后续进度须重新查验。

本次整理没有重新逐张审阅全部训练资料、重算所有权重哈希或复验全部历史精度，也没有修复坐标、重启生产或完成三天方案。它的成果是把可核验的现实、已知错误、项目边界和接手入口整理清楚，避免下一位AI从错误状态继续推断。

## 18. 可直接复制给其他 AI 的任务说明

> 我们正在建设多城市亚米遥感建筑治理与三态变化系统，目前用固定B0屋顶模型、E3立面模型、V2参考格网位移模型、R4规则关联与Qwen2.5-VL辅助复审，处理西安18/19/20三期影像。每期154880×101120像元，单张A10；要交付三期建筑面积/轮廓TIF、两间隔stable/addition/demolition面积/TIF及完整治理证据，希望约三天完成。
>
> 当前不是重新训练阶段。全图证据和初步对象处理已做，885695条候选中547924待初轮复审，V2全域尚未执行、事件表为空、最终交付未完成。同卡8路独立请求经1000回放和32真实对象对照，实际端到端仅提速10.2%，约1050对象/小时，当前路径仅初轮就约22天。
>
> 新核查有两个P0：云实例22:35重启后原进程未恢复，进度JSON仍假显运行；48827个补检对象因Rasterio Band polygonize返回地理坐标而误按像素坐标处理，全部零像元支持、面积错误，且尚未复审。必须先修复并重建受影响对象，不能直接删掉它们。
>
> 请阅读全文后，给出有证据的优先级与最小改造：坐标/数据迁移、自动恢复、复审粒度与入队校准、三期证据复用、完整链性能预算和独立质量验证。不能简单建议多训练、更换大模型、将未知归stable、按面积删小建筑，或假设加8卡可线性三天交付。请明确哪些是已证实错误、哪些待实测、哪些只是研究建议。保留已完成的有效成果和固定模型来源，城市参数不要改成全国默认。

## 19. 自动盘点附录

以下附录由本次本机目录/索引扫描生成，补充可定位项目和资产入口。目录存在与文件数量只表示盘点状态，不授予模型生产资格。训练目录内的所有大文件没有重新读取或哈希。

<!-- INVENTORY_APPENDIX -->

### 19.1 研究子目录及当前Git跟踪文件数量

数量不含work日志、缓存和F盘大资产；0表示当前Git没有跟踪该目录内文件，不能据空目录恢复退役代码。


| 目录 | 跟踪文件 | 其中Python文件 |
|---|---|---|
| `research/alignment/overlap_quality_20261127` | 2 | 1 |
| `research/building_governance/r13_multiview_geometry` | 5 | 5 |
| `research/building_governance/r19_loft_native` | 3 | 3 |
| `research/building_governance/r20_split_alignment_change_diagnostics` | 7 | 7 |
| `research/building_governance/r21_pairwise_roofs` | 11 | 11 |
| `research/building_governance/r22_edge_gap_cuts` | 0 | 0 |
| `research/building_governance/r23_cut_selector_retraining` | 0 | 0 |
| `research/building_governance/xian_2019_citywide_governance` | 22 | 22 |
| `research/building_governance/xian_split_and_coverage_diagnostic` | 4 | 3 |
| `research/building_recognition/r15_native_refiner` | 12 | 12 |
| `research/building_recognition/r16_native_roi_roof` | 13 | 13 |
| `research/building_recognition/r17_independent_roof_proposals` | 9 | 9 |
| `research/building_recognition/r18_native_detail_discovery` | 5 | 5 |
| `research/historical_xian_reviews` | 29 | 29 |
| `research/temporal_tracking/continuation_20261126` | 0 | 0 |
| `research/temporal_tracking/direction_adapter_20261127` | 0 | 0 |
| `research/temporal_tracking/event_balance_20261126` | 0 | 0 |
| `research/temporal_tracking/interleaved_scan` | 2 | 1 |
| `research/temporal_tracking/learnability_20261127` | 0 | 0 |
| `research/temporal_tracking/overnight_20261125` | 0 | 0 |
| `research/temporal_tracking/protected_state_20261126` | 0 | 0 |
| `research/temporal_tracking/r14_native_roof_association` | 26 | 26 |
| `research/temporal_tracking/xian_r5_deployment_candidate_alignment_20261027` | 14 | 14 |
| `research/temporal_tracking/xian_r5_learned_fullspan_association_20261027` | 22 | 22 |

### 19.2 按模块管理的实际版本目录

根：`F:/亚米遥感系统/05_训练记录与模型/按模块管理`。下列是实际目录名；名称中的省略号如存在也是目录原名，不能据名称推断训练内容。当前选用仍仅以正文列出的release与固定哈希为准。


| 模块 | 版本/分组目录 |
|---|---|
| 01_建筑识别 | `B0_retained` |
| 01_建筑识别 | `B0_应用基线` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R10_01` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R15_NATIVE_REFINER_01` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R16_NATIVE_ROI_ROOF_01` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R17_INDEPENDENT_ROOF_PROPOSALS_01` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R18_NATIVE_DETAIL_DISCOVERY_01` |
| 01_建筑识别 | `OPTIMIZE_MODEL_20261111_R8_01` |
| 01_建筑识别 | `RSBuilding_公开预训练` |
| 01_建筑识别 | `历史训练版本` |
| 02_外立面治理 | `2019西安适配_20261028` |
| 02_外立面治理 | `E3_step120` |
| 02_外立面治理 | `E3_风险诊断` |
| 02_外立面治理 | `OPTIMIZE_MODEL_20261111_R8_01` |
| 02_外立面治理 | `OPTIMIZE_MODEL_20261111_R9_01` |
| 02_外立面治理 | `历史训练版本` |
| 03_位移与配准 | `2019西安适配_20261028` |
| 03_位移与配准 | `OPTIMIZE_MODEL_20261111_R19_LOFT_NATIVE_01` |
| 03_位移与配准 | `OPTIMIZE_MODEL_20261111_R8_01` |
| 03_位移与配准 | `V2_step3634` |
| 03_位移与配准 | `V2_候选位移` |
| 03_位移与配准 | `历史训练版本` |
| 04_分栋与轮廓 | `20261124_分栋收益与误拆独立训练` |
| 04_分栋与轮廓 | `20261124_多城市实例迁移` |
| 04_分栋与轮廓 | `20261124_轻量选择器_未晋升` |
| 04_分栋与轮廓 | `OPTIMIZE_MODEL_20261111_R21_PAIRWISE_ROOFS_01` |
| 04_分栋与轮廓 | `OPTIMIZE_MODEL_20261111_R22_EDGE_GAP_CUTS_01` |
| 04_分栋与轮廓 | `OPTIMIZE_MODEL_20261111_R23_FINAL_01` |
| 04_分栋与轮廓 | `OPTIMIZE_MODEL_20261111_R9_01` |
| 05_时序身份追踪 | `20261027_时序权重回收` |
| 05_时序身份追踪 | `OPTIMIZE_MODEL_20261111_R14_NATIVE_TEMPORAL_01` |
| 05_时序身份追踪 | `历史训练版本` |
| 06_变化识别 | `OPTIMIZE_MODEL_20261111_R20_ROUTE_DIAGNOSIS_01` |
| 06_变化识别 | `TEMPORAL_20261125_OVERNIGHT` |
| 06_变化识别 | `TEMPORAL_CONTINUATION_20261126` |
| 06_变化识别 | `历史训练版本` |
| 07_联合训练待细分 | （没有下级目录） |
| 时序检测 | `SCanNet_SECOND_20261128` |
| 时序检测 | `SN7_stable_tiny_20261129` |

### 19.3 资产根城市成果索引的全部登记项

来源：`F:/亚米遥感系统/城市成果索引.csv`，按文件原记录转述，不重新认证历史结论；旧索引不包括全部12月新增成果，当前批次见正文。表中资格保留旧记录的原意，不能因目录名含“正式”自行晋级。


| 序号 | 城市 | 批次日期 | F资产根下现址/原索引描述 | 原索引资格 |
|---|---|---|---|---|
| 1 | 西安 | 2026-09-06 | `02_城市成果\西安\西安2026-0906\02_产出\XIAN_THREE_EPOCH_STABILIZED_20260906_103051` | 候选/条件完成：CONDITIONAL_REFERENCE_AUDIT_COMPLETE；XIAN_STABILIZED_FINAL_ACCEPTED=false；training_started=false |
| 2 | 西安 | 2026-09-15 | `02_城市成果\西安\西安2026-0915\02_产出\未裁剪建筑轮廓TIF_20260915` | 候选：scientific_status=CANDIDATE_NOT_GROUND_TRUTH |
| 3 | 西安 | 2026-09-16 | `02_城市成果\西安\西安2026-0916\02_产出\西安_三期建筑追踪与三态最终正式候选版_20260916` | 候选/阻塞：BLOCKED_FAIL_CLOSED；READY_FOR_FINAL_PRODUCTION=NO；CANDIDATE_NOT_GROUND_TRUTH |
| 4 | 西安 | 2026-09-17 | `02_城市成果\西安\西安2026-0917\02_产出\西安_当前最佳候选交付_20260917` | 候选：scientific_status=CANDIDATE_NOT_GROUND_TRUTH；产品门禁PASS |
| 5 | 西安 | 2026-10-28 | `02_城市成果\西安\西安2026-1028\02_产出\XIAN_R5_2019_GOVERNANCE_20261028_01` | 诊断完成/候选：COMPLETE_DIAGNOSTIC（非最终科学成果） |
| 6 | 西安 | 2026-10-28 | `02_城市成果\西安\西安2026-1028\02_产出\XIAN_R5_SINGLE_DATE_20261028_01` | 部分完成：PARTIAL_COMPLETE_WITH_BLOCKERS；scientific_accuracy=REFERENCE_CONSISTENCY_ONLY |
| 7 | 西安 | 2026-10-29 | `02_城市成果\西安\西安2026-1029\02_产出\XIAN_R5_2019_GOVERNANCE_REPAIR_20261029_01` | 部分修复：PARTIAL_REPAIR_WITH_EXPLICIT_REMAINING_BLOCKERS |
| 8 | 西安 | 2026-11-04 | `02_城市成果\西安\西安2026-1104\02_产出\IMAGE_STORY_90IOU_20261104` | 候选演示：intermediate_status=REFERENCE_INVERSE_TRANSLATION_DEMONSTRATION_NOT_MODEL_OUTPUT；not_independent_accuracy=true |
| 9 | 西安 | 2026-11-04 | `02_城市成果\西安\西安2026-1104\02_产出\XIAN_CITY_PURPLE_20261104` | 展示图层（回读QA通过；产出物未标注候选/正式） |
| 10 | 西安 | 日期待核 | `02_城市成果\西安\西安日期待核\02_产出\西安_R4_城市级建筑变化最终候选版` | 候选：BEST_DEVELOPMENT_CANDIDATE_NOT_GROUND_TRUTH；FULL_XIAN=NO |
| 11 | 北京南站 | 2026-08-07 | `02_城市成果\北京南站\北京南站2026-0807\02_产出\beijing_nanzhan_building_fusion_20260807_154330` | 未晋级：final_status=building_local_GT_insufficient_for_promotion |
| 12 | 北京南站 | 2026-08-07 | `02_城市成果\北京南站\北京南站2026-0807\02_产出\beijing_nanzhan_building_fusion_20260807_155407` | 未晋级：final_status=building_local_GT_insufficient_for_promotion |
| 13 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_172252` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级） |
| 14 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_172640` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级；本目录无总回执，按同批同族回执口径） |
| 15 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_173802` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级；本目录无总回执，按同批同族回执口径） |
| 16 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_174126` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级；本目录无总回执，按同批同族回执口径） |
| 17 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_174426` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级；本目录无总回执，按同批同族回执口径） |
| 18 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_174803` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级） |
| 19 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v6_20260808_175744` | 候选：candidate_not_ground_truth；inference_ready=false（B0保留，B1未晋级） |
| 20 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_183240` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true（本目录无总回执，按同批同族回执口径） |
| 21 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_183357` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true（本目录无总回执，按同批同族回执口径） |
| 22 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_194639` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true（本目录无总回执，按同批同族回执口径） |
| 23 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_194817` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true（本目录无总回执，按同批同族回执口径） |
| 24 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_195027` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true |
| 25 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_195527` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true |
| 26 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_195904` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true |
| 27 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_200041` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true |
| 28 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\beijing_nanzhan_mature_v7_20260808_200543` | 候选：model_candidate_with_GT_calibrated_building；event_gt_status=candidate_not_ground_truth；inference_ready=true |
| 29 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\nanzhan_v6_b0b1_20260808_170944` | 开发过程：无回执状态，不可判定候选/正式 |
| 30 | 北京南站 | 2026-08-08 | `02_城市成果\北京南站\北京南站2026-0808\02_产出\nanzhan_v6_b0b1_20260808_171027` | 候选开发记录：status=success；scientific_status未标注，按GT校准诊断记录处理 |
| 31 | 北京南站 | 2026-08-12 | `02_城市成果\北京南站\北京南站2026-0812\02_产出\beijing_nanzhan_application_optimization_20260812_011900` | 开发试验：无候选/正式标记，仅四套方案对比数据 |
| 32 | 北京南站 | 2026-08-12 | `02_城市成果\北京南站\北京南站2026-0812\02_产出\beijing_nanzhan_redevelopment_case_redraw_20260812_095635` | 候选：scientific_status=candidate_not_ground_truth（图示为模型候选证据，非GT） |
| 33 | 北京南站 | 2026-08-19 | `02_城市成果\北京南站\北京南站2026-0819\02_产出\nanzhan_shadow_application_v8r7_20260819_125106` | 影子诊断：SHADOW/DIAGNOSTIC APPLICATION，非正式外验证、非训练/调参、非候选/冠军；scientific_status=candidate_not_ground_truth |
| 34 | 深圳 | 2026-08-26 | `02_城市成果\深圳\深圳2026-0826\02_产出\shenzhen_four_epoch_final_20260826_045656` | 无成果/流程中断：几何推理因存储不足中断（仅2017-12-20期2条带/59）、sparse几何两次失败（ArrayMemoryError/GEOSException）、fast preview等待共同四期条带 |
| 35 | 北京通州 | 不适用（无城市成果） | `03_城市输入影像与参考\北京通州\beijing_tongzhou` | 不适用 |
| 36 | 北京亦庄 | 不适用（无城市成果） | `03_城市输入影像与参考\北京亦庄\beijing_yizhuang` | 不适用 |
| 37 | 南京江北 | 不适用（无城市成果） | `03_城市输入影像与参考\南京江北\nanjing_jiangbei` | 不适用 |
| 38 | 西安 | 2026-11-24 | `02_城市成果\西安\西安2026-1124\02_产出\分栋与零覆盖诊断` | 研究诊断，未晋升 |

### 19.4 训练集、城市输入二级索引

只盘点目录，不打开独立Test影像或标签。部分目录是旧数据/压缩包/元数据的分组，不等于可直接训练。


| 父目录 | 直接子目录 |
|---|---|
| 04_训练集与标注/公共数据集 | BANDON |
| 04_训练集与标注/公共数据集 | CWLD |
| 04_训练集与标注/公共数据集 | DSIFN-Dataset |
| 04_训练集与标注/公共数据集 | FUSU |
| 04_训练集与标注/公共数据集 | OpenWUSU512 |
| 04_训练集与标注/公共数据集 | S2Looking |
| 04_训练集与标注/公共数据集 | SECOND |
| 04_训练集与标注/公共数据集 | SN7_buildings_train |
| 04_训练集与标注/公共数据集 | SpaceNet7 |
| 04_训练集与标注/公共数据集 | SpaceNet7 Train CSV |
| 04_训练集与标注/公共数据集 | train |
| 04_训练集与标注/公共数据集 | TSCD |
| 04_训练集与标注/公共数据集 | URS |
| 04_训练集与标注/公共数据集 | WHU_Building |
| 03_城市输入影像与参考 | 公共空间参考 |
| 03_城市输入影像与参考 | 其他城市原始影像 |
| 03_城市输入影像与参考 | 北京亦庄 |
| 03_城市输入影像与参考 | 北京南站 |
| 03_城市输入影像与参考 | 北京通州 |
| 03_城市输入影像与参考 | 南京江北 |
| 03_城市输入影像与参考 | 深圳 |
| 03_城市输入影像与参考 | 西安 |

### 19.5 其他代码资产与辅助入口

以下为本次查看到的实际目录边界，不代表它们在运行：

| 位置 | 本次观察与用途 |
|---|---|
| F:/亚米遥感系统/01_源码与应用/源码/urban-renewal-phase1-starter-v0-2 | 有.git、src、tools、work等历史内容；新代码以D盘当前仓库为准。 |
| F:/亚米遥感系统/01_源码与应用/源码/remote-sensing-google-earth-engine-gee | 本次顶层仅见.agents、.codex、.git、outputs、work，未见README；不认定为完整可运行主项目。 |
| F:/亚米遥感系统/01_源码与应用/XIAN_R5_APPLICATION/APPLICATION_V1_20261027_01 | 历史冻结应用包，按当时清单追溯。 |
| D:/Data Set | 本次顶层有CRPD、GEID_MISSING_TASKS、XIAN_Z20_2018-02-05、_automation、_pipeline；不能假定旧registry列出的全部公共数据目录仍在此处。 |
| E:/Data Set | 本次顶层只见CRPD；不能作为当前遥感训练集默认根。 |
| tools/benchmark_visual_workers.py | 单图并发初筛和1000回放。 |
| tools/pilot_visual_workers.py | 同一批真实对象的旧串行/新并发隔离对照。 |
| tools/promote_visual_workers.py | 等待验证、真实pilot和受控切换。 |
| tools/upgrade_visual_workers.py | 限定变更范围的运行清单升级；不直接适用坐标修复。 |
| tools/test_visual_upgrade_transaction.py | 切换及失败恢复的隔离进程验证。 |
| tools/mirror_full_delivery.py | Windows回传、证据卸载与最终本机校验。 |
| work/full_auto | 本机打包、监视配置与日志；不作为公开模型默认来源。 |
| work/handoff_20261203 | 本次只读云快照、最小复现、文档盘点脚本。 |

### 19.6 本次快照文件哈希

这些文件保存于本机，不要求外部AI读取它们；关键发现已在正文完整转述。


| 文件 | 字节 | SHA256 |
|---|---|---|
| CLOUD_SNAPSHOT.json | 112192 | c46441d9a5f3e4ad7aed2054835cf964f4aac077deeeb41845e7a86ff4d89089 |
| SUPPLEMENT_COORDINATE_PROBE.txt | 270 | 4fa1943807ec862a7750079df98c16c2347f6df9be73b39b3f0b1898339130bb |
