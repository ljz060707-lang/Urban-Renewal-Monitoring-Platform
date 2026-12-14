# 亚米遥感系统与西安三期生产交接（历史快照）

新生产使用 [F 盘工作区与默认 API 流程](F_DEPLOYMENT.md)。本文保留当时的批次、数据及判断背景。

核对日期 2026-12-08（UTC+8）。面向第一次接手项目的 AI。本文件以本机回执、清单、台账和实际产品为准。各历史文档中的“当前”只代表它们记录时的状态。

## 1. 从哪里开始

| 要找的东西 | 当前入口 |
|---|---|
| 在 VS Code 打开完整工程 | [亚米遥感系统.code-workspace](<D:/Codex/亚米遥感系统.code-workspace>)，包含“代码与 Git”和“数据、权重与城市成果” |
| 通用系统代码和 Git | [Urban-Renewal-Monitoring-Platform](<D:/Codex/Urban-Renewal-Monitoring-Platform>)，本地 `main` 的 HEAD 与本地 `origin/main` 跟踪引用均为 `e343aa974edad84fcacdee54ee8f5fea75682847` |
| 通用系统版本和模型入口 | [release.yaml](<D:/Codex/Urban-Renewal-Monitoring-Platform/configs/system/release.yaml>) 固定 `urban_submeter_20261201`，[模型注册表](<D:/Codex/Urban-Renewal-Monitoring-Platform/configs/registry/models.yaml>) 管理现行与保留候选，[MODEL_ROUTING.json](<F:/亚米遥感系统/05_训练记录与模型/通用系统绑定/urban_submeter_20261201/MODEL_ROUTING.json>) 绑定本机权重和依赖 |
| 西安这次应该打开的成果 | [生产进度.html](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/生产进度.html>)，机器读取 [CURRENT_DELIVERY.json](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/CURRENT_DELIVERY.json>)，当前指向 `16_街区批量立面复核_v67` |
| 查当前版本的文件清单和证据 | [v67 DELIVERY.json](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/16_街区批量立面复核_v67/DELIVERY.json>)，[v67 验收回执](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/16_街区批量立面复核_v67/review_facade_strips/INDEPENDENT_QA.json>) |
| 查原始全域生产和数据库 | [06_全自动全域交付](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/06_全自动全域交付>)，看 `LOCAL_DELIVERY.json`、`REPAIRED_MANIFEST.json`、`governance.sqlite` |
| 继续立面复审 | [v67 本地工作目录](<D:/Codex/Urban-Renewal-Monitoring-Platform/work/xian_v67_facade_20261207>)，以正式交付中的累计 `EVIDENCE.sqlite` 计算待办 |
| 追溯从旧项目继承了什么 | [WORKSPACE_INHERITANCE.md](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/WORKSPACE_INHERITANCE.md>)、[继承核验包](<F:/亚米遥感系统/06_验收与审阅/工作区继承_20261124>) |

`urban_submeter_20261201` 是可复用系统版本，`auto_source_v12` 是西安原始云生产的封存源码目录，`v67` 是当前城市成果版本。三者的更新各自有回执。v67 的本地发布脚本和审计材料随城市产品保存，续做时用该版本的交付清单和证据定位。

本地工程当前有两处既有未提交修改，分别是 `docs/FULL_AREA_AUTOMATION.md` 和 `src/urban_monitor/submeter/full_delivery.py`。代码差异涉及立面细条审计／剔除、窗口处理和并行对齐等。接手时先看 `git status` 和差异，再按目标任务选择固定提交或现有工作树。本文件是此次新增的交接文档，通用代码改动仍是接手前的本地状态。项目远端登记为 [Urban-Renewal-Monitoring-Platform](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform)。上述 Git 同步关系指本机跟踪引用。

旧聊天的 cwd `D:/Codex/projects/Documents-Codex/2026-07-18/urban-renewal-phase1-starter-v0-2` 只用于追溯，可从 [WORKSPACE_SUCCESSOR.md](<D:/Codex/projects/Documents-Codex/2026-07-18/urban-renewal-phase1-starter-v0-2/WORKSPACE_SUCCESSOR.md>) 转到当前工程。F 盘 `工程代码` 是历史兼容连接。代码仓库有 `.codegraph/`，定位通用调用和改代码前优先使用 CodeGraph。`work` 下的本次城市脚本需按下面的路径直接查看。

## 2. 资产地图

| 位置 | 内容及用途 |
|---|---|
| [F:/亚米遥感系统](<F:/亚米遥感系统>) | 大文件、模型、案例、审阅证据与历史归档根。IDE 的搜索设置会排除大目录，直接按路径访问 |
| [01_源码与应用](<F:/亚米遥感系统/01_源码与应用>) | F 盘历史源码、早期西安 R5 应用及地图预览依赖 |
| [02_城市成果](<F:/亚米遥感系统/02_城市成果>) | 西安、北京南站、深圳、通用入口新批次各有目录。各城市成果及参数应各自绑定 |
| [03_城市输入影像与参考](<F:/亚米遥感系统/03_城市输入影像与参考>) | 各城市原图、参考、瓦片、补图、GEID 和来源清单 |
| [04_训练集与标注](<F:/亚米遥感系统/04_训练集与标注>) | 公共数据集、北京南站和西安本地参考与开发样本。公共集含 WHU Building、BANDON、SECOND、S2Looking、SpaceNet7、CWLD、FUSU、TSCD 等 |
| [05_训练记录与模型](<F:/亚米遥感系统/05_训练记录与模型>) | 按建筑、立面、位移、分栋、追踪、变化管理；通用绑定和研究权重都在这里 |
| [06_验收与审阅](<F:/亚米遥感系统/06_验收与审阅>) | `工作区继承_20261124`、`三大模块复核_20261124`、`时序检测训练_20261126`、`时序续训_20261126`、`系统贯通_20261202`、`修复恢复_20261204`、`西安三期客户端视觉复审` |
| `07_交付成果`、`07_历史归档`、`08_报告与合作`、`90_兼容路径与未分组资料` | 专题交付、冻结归档、报告和历史兼容层。本次西安活动交付以城市目录的当前指针为准 |
| [城市成果索引.csv](<F:/亚米遥感系统/城市成果索引.csv>) | 查早期城市成果与迁移路径 |
| [初始参数和继承包](<F:/亚米遥感系统/06_验收与审阅/工作区继承_20261124>) | `参数逐项台账.csv`、`参数原文快照索引.csv`、`参数原文快照`、`代码基线文件SHA256.csv`、`冻结权重与运行依赖SHA256.csv`、`模块资产现址核验.csv`、`训练轮次完整性.csv` |

仓库一级目录中，`src/urban_monitor` 是通用实现，`configs` 是固定配置与模型注册表，`applications/cases` 是城市模板与案例，`tools` 是入口及辅助工具，`tests` 是工程回归，`research` 和 `experiments` 保存研究，`work` 保存本机过程、缓存与城市业务脚本。`extensions`、`src/urban_renewal`、`web` 还有施工状态、地块生命周期和审阅应用。Full20、施工状态、历史 R5 和西安本次三态属于不同研究或运行入口，接手本次交付可以先从 `run.py system` 和当前回执开始。

## 3. 通用三大模块及固定权重

| 模块 | 当前算法与用途 | 代码位置 |
|---|---|---|
| 单期建筑识别 | B0 原始 RSBuilding Swin-T，保留可见屋顶模型。按固定 BGR／ImageNet 预处理读取 A head，sigmoid，阈值比较 `>0.5`，256 瓦片、步长 192、加权融合与 8 连通对象化。原生证据、上下文得分和对象 ID 用于后续治理 | [raster_inference.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/raster_inference.py>)、[raster_objects.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/raster_objects.py>)、[application_models.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/application_models.py>) |
| 几何治理 | E3 step120 生成独立 sigmoid 外立面辅助分数，原生全域四方向补算。通用候选模式保留诊断，西安全域生产按已绑定规则实际剪除。V2 M_CORR step3634 在实例上下文中估计源像到参考格网总位移。保留原生、清理后、管理后几何和位移字段 | [facade_refinement.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/facade_refinement.py>)、[raster_alignment.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/raster_alignment.py>)、[full_delivery.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/full_delivery.py>) |
| 跨期识别 | R4 用形状、重叠、距离、拓扑规则提出候选身份，结合重叠与分合组生成相邻期的 stable、addition、demolition。公共 `TemporalStateEngine` 另做观测质量、时长、前后确认与缺失窗口约束，需要合格输入概率和实际日期 | [R4 rules.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/tracking/rules.py>)、[temporal_groups.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/temporal_groups.py>)、[state_engine.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/temporal/state_engine.py>) |

| 固定权重 | 路径 | SHA256 |
|---|---|---|
| B0 | [checkpoint.pth](<F:/亚米遥感系统/05_训练记录与模型/按模块管理/01_建筑识别/B0_retained/checkpoint.pth>) | `f71c0c0807e33ef422511e9b24766dbe89e7215d0837ea21d0ffa2d8d185cfa7` |
| E3 step120 | [checkpoint.pth](<F:/亚米遥感系统/05_训练记录与模型/按模块管理/02_外立面治理/E3_step120/checkpoint.pth>) | `edd60b9fa93b8f8229c64e3349e72cb49803dc600ac3a6263b7b69af368e100c` |
| V2 M_CORR step3634 | [checkpoint.pth](<F:/亚米遥感系统/05_训练记录与模型/按模块管理/03_位移与配准/V2_step3634/checkpoint.pth>) | `00d668cb8838aed8537db451c54bed887ccfeb578d1f9c07031b21b5823d65e5` |

精确预处理、checkpoint 容器键、运行工厂与同一哈希绑定的依赖以 `MODEL_ROUTING.json` 为准。R4 没有学习式身份权重。R21、Full20、SN7 presence 是保留研究入口，SCanNet 一致性组等未晋升默认权重。11 月 28 日 SECOND 的修正是按变化区语义解释标签并保留同类二值变化，开发验证中一致性组拆除 F1 从 55.18% 降至 50.77%。11 月 29 日细节残差把 stable F1 从 50.03% 提至 53.39%，但微小拆除命中从 105 降至 93/849，故未晋升。以上指标属于对应开发样本。详见 [系统更新记录](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/UPDATES_20261128_20261203.md>)。

通用新城市走 `run.py system validate/plan/run/resume --batch …`。用 [城市模板](<D:/Codex/Urban-Renewal-Monitoring-Platform/applications/cases/template>) 绑定影像、参考格网、有效区、时间和输出路径，再小范围核查。生产扩展 `run.py system full-plan/full-run/full-status --manifest …` 接续已封存的 B0/E3，调度器使用 Linux 文件锁。本机 Windows 走独立回传和成果修编。F 盘模型路由指向 `%USERPROFILE%/.conda/envs/rsbuilding-win/python.exe`，v60–v67 本地修编使用 `D:/Miniforge3/python.exe` 及仓库 `src`。新机器需绑定固定权重和影像之后再运行。

## 4. 西安实际生产从原图到发布

西安生产根为 `F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202`，下文用 **城市根** 表示。用户指定本次按 **18→19→20** 名义期次处理，真实采集时间只作来源记录。其他城市仍采用实际日期与可观测性规则。项目全域对应三期影像有效覆盖。每期原始格网 154,880 × 101,120 像元，约 156.61 亿像元。源与交付栅格使用同一地理格网 EPSG:4326，v67 2018 TIFF 头部复核为高 101,120、宽 154,880，北向像元间隔约 0.000002682209°。矢量面积采用 EPSG:32649。

| 顺序 | 实际处理 | 输入、证据或代码索引 |
|---|---|---|
| 1. 影像与空间核验 | 核源、格网、重叠区和有效区。优先查看房角、路口和稳定边缘是否同位。颜色或羽化只处理显示差异 | [西安亚米市区底图](<F:/亚米遥感系统/03_城市输入影像与参考/西安/亚米市区底图>) 下 `xa180429_combined/xa180429_zoom_20.tif`、`xa190101_combined/xa190101_zoom_20.tif`、`xa201231_combined/xa201231_zoom_20.tif`。城市根 `00_生产清单/PRODUCTION.json`、`FULL_EVIDENCE.json`、`EVIDENCE_EXECUTION.json`、`OBJECTS.json` |
| 2. B0、上下文与对象化 | 生成单期概率、原生建筑候选、有效区、上下文概率和全域跨块连通对象。保留屋顶片段与原对象关联 | 云生产根 `evidence/{2018,2019,2020}/`。城市根 `01_单期建筑`、`04_日志与回执/原生候选同步.json`；旧候选 TIFF 按阶段留档 |
| 3. 查洞与 E3 重算 | 2020 曾有 4096×4096 的黑窗被标为有效。找回该期 256 张真实瓦片，重建 VRT 覆盖，补洞区域及周边重新算 B0、上下文、E3、有效区和对象 | 城市根 `06_全自动全域交付/输入补洞`、`source_repair/2020`、`COVERAGE_REPAIR_COMPLETE.json`、`REPAIRED_MANIFEST.json`、`INPUT_BINDINGS.json`。云端 E3 四方向证据在 `outputs/facade_refinement` |
| 4. 二次补检与外立面剔除 | 在 B0 之外据原生和上下文得分补检。按 E3 证据剪去误圈立面，记录剪除量，残存片段继承源对象 UID。补检坐标契约已修复 | `full_delivery.py` 的 `supplement`、`objects`、`build_object`、`cut_object`。原始数据库 `objects` 的 `origin/raw/clean/geom/meta`；本次 manifest 阈值见下 |
| 5. 对象判定和几何修复 | 自动全域设计有视觉判定、局部 B0 四方向重推和阈值候选复核。实际云交付收尾使用确定性分支并保存置信等级；后续增量由客户端三期看图纠错 | [auto_review.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/auto_review.py>)、[visual_review.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/visual_review.py>)；原始 `LOCAL_DELIVERY.json` 标明 `DETERMINISTIC_NO_VLM` |
| 6. V2 位移和地面残差 | 对可保留对象估计向参考格网的平移，在治理几何应用一次。参考不足时留观测位置和原因。独立对两间隔非建筑地面特征做分块残差核对 | `full_delivery.py` 的 `alignment`、`registration`。原始 `governance.sqlite`、`registration_2018_2019.jsonl`、`registration_2019_2020.jsonl`。v67 建筑 GPKG 的 `governance` 保留位移来源。已抽读 2018 UID 247102，原库 `retained=1, aligned=1`，v67 仍记录 `V2_TRANSLATION_APPLIED`，dx = −0.9495、dy = −1.4411 像元 |
| 7. 同栋匹配与两段三态 | 从管理几何执行 R4，再做重叠分合关联。保存 `before_ids/after_ids`。stable 是当前关联组的业务判断，同时需要留意局部拆除、共同漏检和对齐误差 | `full_delivery.py` 的 `tracking/events`，原始 `tracking` 目录、`events` 表和当前 `events.gpkg` |
| 8. 恢复与重连 | 有证据的缺失期可局部重推、补对象、重新检查位移和两段关联。客户端曾针对大面积农地、裸地、河岸及高楼邻接误判修正几何与事件。v61 以后这一条发布链聚焦确认的立面细条 | 设计和状态见 `full_orchestrator.py` 与 `PIPELINE.json`；具体本次客户端改动看下节版本链 |
| 9. 导出、审计和回传 | 输出三期建筑分类及轮廓、两段三态分类及轮廓、矢量、面积表和回执。工程审计检查对象、几何、类别和传输。客户端下载用字节、SHA256 核实，再产生 `LOCAL_DELIVERY.json` | [full_orchestrator.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/src/urban_monitor/submeter/full_orchestrator.py>)、[mirror_full_delivery.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/tools/mirror_full_delivery.py>)、城市根 `06_全自动全域交付` |
| 10. 客户端复审与版本发布 | 从固定父版本修编，写入独立成果目录，重栅格化受影响块，检查 TIFF 边界、像元、面积表和 GPKG，再逐文件核验并切换城市指针 | [XIAN_CLIENT_VISUAL_REVIEW.md](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/XIAN_CLIENT_VISUAL_REVIEW.md>)、[v67 发布脚本](<D:/Codex/Urban-Renewal-Monitoring-Platform/work/xian_publish_v67_facade.py>)、[v67 独立工程核验脚本](<D:/Codex/Urban-Renewal-Monitoring-Platform/work/xian67_independent_qa.py>) |

`REPAIRED_MANIFEST.json` 显示的本次绑定是 `USER_NOMINAL_18_19_20`、`review_mode=deterministic`、`facade_threshold=0.5`、`tiny_pixels=64`、`supplement_native=0.35`、`supplement_context=0.8`、`association_overlap=0.2`、`metric_crs=EPSG:32649`。`tiny_pixels` 为微小对象的风险判定阈值，保留小目标按既有证据治理。通用默认另见 `release.yaml`。云端原运行根是 `/root/urban-production/xian_full_20261202`，阶段输出为 `outputs/full_delivery_v6`，已解析清单指向 `auto_source_v12`。历史计算实例 使用一张 A10。本轮交接核对本机档案，实例存续与当前进程未重新登录确认。接手 v67 本地续审无需依赖该实例。

更细的阶段顺序是 `coverage_repair → preflight → supplement → objects → object_review → geometry_proposals → geometry_review → alignment → registration → tracking → events → event_review → 条件恢复与重关联 → export → audit → 回传`。已完成阶段以保存的 `PIPELINE.json` 的 `completed` 为准。本机保存的原始运行回执列出从 coverage_repair 到 audit 的 14 个已完成阶段，无额外恢复轮次记录。若再接云端，核对锁、心跳、启动时间和回执。较早的详细设计参见 [全域自动化](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/FULL_AREA_AUTOMATION.md>) 和 [12 月 3 日工作区交接](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/REMOTE_SENSING_WORKSPACE_HANDOFF_20261203.md>)。
## 5. 哪些节点已真正完成

| 时点或版本 | 已落盘的内容 | 位置 |
|---|---|---|
| 12 月 2–3 日 | 全域 B0、E3 原始证据逐步封存；2020 补洞完成；早期候选影像和治理中间件保存 | 城市根 `00_生产清单`、`01_单期建筑`、`05_全流程治理`。历史进度页不可用作最终成果入口 |
| 12 月 4 日恢复 | `SUPPLEMENT` 曾把源地理坐标当像素坐标写入，48,827 条候选全为零像元。已受控迁移，恢复 4,994,686 支持像元，B0 指纹保持一致。有备份和迁移记录 | [恢复核验目录](<F:/亚米遥感系统/06_验收与审阅/修复恢复_20261204>) 的 `MIGRATION.json`、`POST_MIGRATION_STATS.json`、`UPGRADE.json`，以及 [仓库恢复验收](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/validation/recovery_v2_20261204/ACCEPTANCE.md>) |
| 12 月 4 日计时与语义探针 | 六个 1024×1024 样区实际运行，2 个工程通过，4 个遇到语义或几何冲突。600 个独立人工校准样本已打包，标签待办；Qwen 结构化存在判定在 WHU 24 个非建筑上接受 20 个，显示明显误受风险 | [样区结果](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/validation/recovery_v2_20261204/RESULTS_1257.md>)、[人工校准包](<F:/亚米遥感系统/06_验收与审阅/修复恢复_20261204/review_calibration_20261204>) |
| 06 原始全域版 | 云端计算与本机成果回传已有完整本地完成回执，阶段 `AUTOMATED_PROCESSING_COMPLETE`，业务状态未知值 0。原始生产保留 A/B/C/S 对象置信分级，记录数分别 147,238／254,089／433,226／46,986。最终运行模式为确定性；早期运行留下视觉证据 | 城市根 `06_全自动全域交付/LOCAL_DELIVERY.json`。旧 `PIPELINE.json` 的 `CLOUD_DELIVERY_READY_PENDING_VERIFIED_DOWNLOAD` 是导出时状态，由后写的本机回执确认回传 |
| v58、v59 | 早期全域结果先叠加客户端累计变化修正，随后贯通三期建筑与两段变化。农地、裸地、河岸、相邻屋面和局部真实屋顶等专项看图证据保留 | 城市根 `07_全域交付_客户端复审_v58`、`08_全域交付_三期与变化联合复审_v59`；[累计 v58 复审台账](<F:/亚米遥感系统/06_验收与审阅/西安三期客户端视觉复审/变化纠正_20261205_累计_v58>) |
| v60 | 161 个专门疑难对象逐项三期复核，155 个误检剔除，5 个保留真实屋顶并修边，1 个保留。另恢复一处厂房拆除屋面片段并改判一组持续存在高层。该批 WHU 非建筑对照误报 1/24；这是该批对照结果 | [v60 交付说明](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/09_全域交付_161项复审收尾_v60/交付说明.md>)，同目录 `review_161` |
| v61 | 从 v60 位移治理成果开始局部试修，32 处修剪 | 城市根 `10_全域交付_v60细条复核修订_v61` |
| v62 | 扫描 880,659 个建筑观测，保留 958,100 条片段候选记录。原筛查局部宽度为 0.65 和 1.25 m，米制工作格网 0.27 m。180 处判读，176 处修剪，保留几何筛查库及超大原生候选专题 | 城市根 `11_三期全域立面复筛修订_v62/review_facade_strips` 下 `full_screen.sqlite`、`FULL_SCREEN.json`、`oversize_native.sqlite`、`OVERSIZE_NATIVE_SCREEN.json` |
| v63 | 由优先队列选 372 个三期原图对照，344 处修剪，剩 234,567 个进入后续证据补充 | 城市根 `12_跨期影像立面复审修订_v63` |
| v64 | 给上述 234,567 个 UID 全部补一期候选代表片段的三期覆盖、影像窗口、纹理与建筑支持等筛查证据；逐处判读 144 个、修剪 131 处 | 城市根 `13_候选证据补充及立面修订_v64` |
| v65 | 新判读 144 个，修剪 126 处，期末待判读 234,279 个 | 城市根 `14_贴边细条跨期复核_v65` |
| v66 | 三期按空间并行取图，新判读 432 个，修剪 395 处，期末待判读 233,847 个 | 城市根 `15_批量跨期立面复核_v66` |
| **v67 当前** | 每期 300 个，缓存邻近原生影像块，同一优先带按街区排图，从 10 个增至 18 个／联系图。三期各进程制图用时 52.35／61.00／67.68 秒，不含视觉判读和发布。新判读 900 个，839 处修剪，61 处保留，595 条事件只改边界 | 城市根 `16_街区批量立面复核_v67`，相较 v66 的差异在 `products/review_delta_vs_v66.csv` |

原始视觉证据的当前本机盘点与原始回执一致。`LOCAL_DELIVERY.json` 登记 `visual_evidence/` 30,671 个文件，本地实际也是 30,671 个，路径逐项对齐，缺少和额外文件均为 0。按固定种子抽查 64 个文件，SHA256 全部匹配，同目录另有 31 份 `ARCHIVE_VERIFIED_*.json`。早期“云盘目录缺文件”的告警属于当时的路径状态。当前结论来自本机盘点和抽样，若要审计所有原始源证据，可按 `LOCAL_DELIVERY.json` 执行全量哈希复验。
本次交接已逐文件对 v67 清单重新计算 SHA256，1,830 个文件全部匹配。

v67 的候选总账范围为 234,567 个 UID，累计判读 **1,620 个**，其中 1,491 个修剪、129 个保留，**232,947 个待判读**。待办 18 期 69,479、19 期 71,546、20 期 91,922。v61–v63 在进入该总账前已修的对象另计，v67 继承此前 1,204 处历史修边。各轮“事件修订”是当轮波及的事件数，同一事件可能在多个发布中更新。

## 6. v67 成果怎么读

当前城市回执 SHA256 为 `8c81316ffa59528c8b5239cd8bfed1a76319633e1b0204325dd25c8d1677127e`。清单列 1,830 个文件、8,428,395,856 字节，包含 10 个 TIFF、2 个 GeoPackage、统计和逐项证据。复审结论用“客户端视觉复审，未经独立真值验证”。

| 产品或证据 | 在当前版本目录的位置 |
|---|---|
| 2018、2019、2020 建筑栅格 | `products/2018/buildings_2018.tif`、`products/2019/buildings_2019.tif`、`products/2020/buildings_2020.tif`，同行的 `*_outline.tif` 是轮廓 |
| 两个相邻间隔三态 | `products/2018_2019/states_2018_2019.tif`、`products/2019_2020/states_2019_2020.tif`，同行的 `*_outline.tif` 是轮廓 |
| 矢量与关联键 | `products/buildings.gpkg` 的 `buildings` 图层，使用 `uid/epoch/governance` 查看单期几何与治理。`products/events.gpkg` 的 `events` 图层，使用 `event_id/interval/state/before_ids/after_ids` 回查观测 |
| 面积与文件元数据 | `products/area_summary.csv`、`building_vector_area_summary.csv`、`event_summary.csv`、`review_delta_vs_v66.csv`、`PRODUCTS.json` 和相应 `*_AREA.json` |
| 复审理由与空间改动 | `review_facade_strips/CLIENT_DECISIONS.json`、`OBJECT_TRIMS.json`、`EVENT_TRIMS.json`。其中有 UID、期次、理由、裁片、平移量、改动几何及前后面积 |
| 三期影像和前后对照 | `review_facade_strips/source_evidence/epoch_2018`、`epoch_2019`、`epoch_2020`。各期 `CATALOG.json` 关联候选与影像，`dense_*.jpg` 为联系图，单张 JPG 提供细查。`before_after` 保存实际剔除前后 |
| 候选清单、队列与核验 | `review_facade_strips/EVIDENCE.sqlite`、`RANKED_QUEUE.sqlite`、`REVIEW_STATE.json`、`RANKING.json`、`INDEPENDENT_QA.json` |

建筑 TIFF 编码 `1` 为建筑，三态 TIFF `1/2/3` 为稳定／新增／拆除，`0` 背景，`255` 无有效覆盖或两期无共同覆盖。建筑、事件与复审台账使用不同分母，建筑矢量中的 UID 代表单期观测。栅格面积按互斥分类像元及其实际地表面积累计。矢量统计为要素面积加总，可能因重叠、栅格化与共同有效区而和 TIFF 不同。统计全域面积用同版 `area_summary.csv`。地图投影屋面面积的解释需保留，地面 footprint 和真实斜屋面物理面积需要其他测量证据。

### 当前面积和对象数

| 期次 | 建筑观测数 | TIFF 建筑面积（m²） | v67 相对 v66 的 TIFF 修正（m²） |
|---|---:|---:|---:|
| 2018 | 267,705 | 216,095,683.98 | −13,235.28 |
| 2019 | 235,703 | 201,033,260.10 | −16,619.67 |
| 2020 | 377,251 | 202,351,107.35 | −16,832.37 |
| 合计 | 880,659 | 619,480,051.43 | −46,687.32 |

合计跨三期重复计入同栋建筑，只作为加总校验。

| 间隔 | 三态 | 事件要素数 | TIFF 面积（m²） | v67 相对 v66 修正（m²） |
|---|---|---:|---:|---:|
| 18→19 | 稳定 | 117,522 | 191,218,469.11 | −10,577.20 |
| 18→19 | 新增 | 63,516 | 9,604,211.56 | −608.82 |
| 18→19 | 拆除 | 82,458 | 14,365,973.72 | −292.94 |
| 19→20 | 稳定 | 118,507 | 179,725,783.65 | −13,422.90 |
| 19→20 | 新增 | 134,338 | 21,874,254.42 | −486.80 |
| 19→20 | 拆除 | 74,497 | 14,499,996.85 | −1,332.07 |

事件共 590,838 条，v67 分类改判 0。工程核验独立读回变动块，核对变化像元位于授权几何、无数据掩膜、面积、事件类别、矢量属性、空间索引及历史修边。`INDEPENDENT_QA.json` 记录工程一致性，影像精度须由独立真值评估。

## 7. 目前的瓶颈

| 瓶颈 | 实际影响 | 可验证的接手切入点 |
|---|---|---|
| 长尾几何候选数量 | 232,947 个 UID 待判，按 900 个／批约 259 批。v67 可批量生成和展示证据，裁片判读依然需要核对屋顶和立面；算力能缩短图像、几何和导出时间 | 将每个 UID 的候选短条、关联期、覆盖、优先级和选择原因继续记入台账。可先挑高风险、大影响和独立评估样本。总工期仍需实测连续判读、重算与发布的端到端吞吐 |
| 候选单位与覆盖 | 234,567 是 UID 数。一栋可能有多个短条，v64 汇总用代表片段；近期批次只提交本次可确认片段。共模漏检和候选外真实问题无从靠这张清单覆盖 | 按 UID 回连 v62 `full_screen.sqlite` 的 `candidates`，检查 `part`、`kind`、`fragment_rows`。保持切除和保留的缘由，别把一次窗内结论泛化为整栋无残片 |
| 快速判断可能误切屋顶 | 高楼阴侧、屋檐、低层裙房、连廊、密集邻屋、树荫及相邻期不可见易混；开运算或宽度阈值一刀切会伤小屋和真实屋边 | 明显样本可用批量图，疑难保留或用原生尺度细查，必要时只画可确认切线。在高风险层增加盲审和对照后再评估自动采纳 |
| stable 与微小拆除 | 位移、短时遮挡、亮度和上游漏判可制造伪变化；小目标单期存在模型的训练也有尺度迁移问题 | 候选外抽查和微小拆除单列，优先检查原图、有效区、V2 位移、R4 关联与两段共享 2019 UID。当前近期产品修边没有完成大范围三态重判 |
| 证据和校准 | 原先自动视觉后端对非建筑有明显接受偏差。v67 的修剪比例仅描述选中的高优先候选。独立人工的 600 份校准标注仍缺 | 报告采用“客户端视觉复审，未经独立真值验证”。工程通过、无未知业务值、局部 WHU 对照均需保留各自口径 |
| 大栅格 IO 与版本复制 | 一次发布需复制约 8.4 GB，并核查所有受影响块；三期影像读取和全量文件同步有成本。以前遇到云盘紧、异常关机、旧运行状态残留 | 保持新目录发布、冻结父版、顺序校验并在通过后切换指针。优先做窗口级增量与有效掩膜审计；继续用独立只读源库与唯一写入者 |
| 本地修编与通用生产的边界 | v67 是 12 月 7 日城市修编，依赖对应城市底稿、复审台账和已接受几何 | 通过清单、累计账本和封存脚本复现本案。若要推广新治理规则，另立通用模块验证，使用独立城市测试与固定权重对照后更新 release |

## 8. 如果要续做，先核对什么

1. **读取城市指针。** 以 `CURRENT_DELIVERY.json` 的相对 manifest 路径解析真实当前版本，并复算 SHA256。网页用来浏览，清单和核验回执用来自动确认。相同父版只读，新的成果写独立候选目录。
2. **读取累计复审库。** `EVIDENCE.sqlite` 的 `input` 是已补证据 UID 总表，`observation` 是三期窗口和排序证据，`client_adjudication` 是已判读 UID。待办按 `input` 反连接 `client_adjudication` 获取。上一批 `RANKED_QUEUE.sqlite` 仍包含本轮曾经待办的对象，需扣除它的 `adjudicated` 或直接用累计库查询。
3. **读影像与几何来源。** v67 的屏选代码从 v62 的 `full_screen.sqlite` 取候选几何，从 v67 的父版建筑取治理形状和位移，再回到原生像素坐标开窗。继续版应更新绑定到新的当前成果。本机原图复审镜像在 [xian_pending_161](<D:/Codex/Urban-Renewal-Monitoring-Platform/work/xian_pending_161>)，2018、2019 原生 TIFF 和 `source2020_local.vrt` 作为图库读取，2020 VRT 使用本地 xa201231_zoom_20.tif 和城市根 `06_全自动全域交付/输入补洞/2020_gap_patch.tif`，补图写入原格网列 92,672、行 86,528，大小 4,096 × 4,096。机器换目录时要重新核对 VRT 的源路径。
4. **选择并判读。** [xian67_queue.py](<D:/Codex/Urban-Renewal-Monitoring-Platform/work/xian67_queue.py>) 按已补证据、面积、覆盖与和历史立面剔除的空间邻接排序。v67 优先带每期 300，限制了面积、长度、原图有效度及贴近已剔除立面等条件，属于高优先候选。单独保留持续连通的屋顶、附属顶面和跨期证据不足的边界。
5. **对齐坐标和输出。** `CATALOG.json` 的 `window/shift/references/screen_parts` 映射原生对照，`CLIENT_DECISIONS.json` 录裁片编号、修剪或保留、判据。局部原生修剪与原治理形状相交后复用同一位移，事件侧扣除确认残余，并结合留存关联屋顶。不要在 V2 基础上再次施加同一位移。
6. **跑齐五个产品族的窗口级重算与跨格式核验。** `xian_publish_v67_facade.py` 支持 `preview/assemble/finalize/publish`，`xian67_independent_qa.py` 校验。已发布脚本固定 v66 的父清单 SHA。新一批先对当前父版、待办数、保留的历史修边及路径重新绑定；旧 manifest 出现不一致时先查原因。
7. **报告时给分母。** 写新审数量、确认修剪、保留、待判数、改动 m²、事件实际改判与只改几何数量、当前发布相对哪个父版，以及未做的独立真值验证。保留早期审阅和验证，避免把历史停滞截图当实时进度。遵守前序任务中冻结的 v1.1、docs/39 及证据边界。城市修编和学术冻结成果各自沿用对应的出版与审批入口。

### 本机只读快查

下面的命令只读取指针和文件哈希。需要打开 GIS 时，用同一个 `$release` 的 TIFF、GPKG 与 CSV。

```powershell
$city = 'F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202'
$pointer = Get-Content -Raw -LiteralPath (Join-Path $city 'CURRENT_DELIVERY.json') | ConvertFrom-Json
$manifest = Join-Path $city $pointer.manifest
$release = Split-Path -Parent $manifest
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifest).Hash.ToLowerInvariant()
if ($actual -ne $pointer.manifest_sha256) { throw '当前交付清单的哈希不匹配' }
$delivery = Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json
$delivery.audit
Get-Content -LiteralPath (Join-Path $release 'products/area_summary.csv')
```

待办查询，在当前版本的 `review_facade_strips/EVIDENCE.sqlite` 上只读执行。

```sql
SELECT i.year, COUNT(*) AS pending
FROM input AS i
WHERE NOT EXISTS (
    SELECT 1 FROM client_adjudication AS a WHERE a.uid = i.uid
)
GROUP BY i.year
ORDER BY i.year;
```

### 进一步查原始记录

- 通用架构、模型选择与城市接入见 [SYSTEM_PRODUCTION.md](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/SYSTEM_PRODUCTION.md>)、[CODE_INDEX.md](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/CODE_INDEX.md>) 和 [完整旧交接](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/REMOTE_SENSING_WORKSPACE_HANDOFF_20261203.md>)。旧交接含历史子项目、数据集、资产登记和已经排查过的失败路线。
- 2020 补洞与原生全域的早期证据见 [系统验收](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/validation/system_20261202/ACCEPTANCE.md>)。恢复迁移、守护和校准分别见 [恢复方案 V2](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/REMOTE_SENSING_RECOVERY_PLAN_V2_20261204.md>) 和 [恢复核验](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/validation/recovery_v2_20261204/ACCEPTANCE.md>)。
- 云端认领、自客户端盲审对照、分层和历史变化修正工具见 [客户端复审规范](<D:/Codex/Urban-Renewal-Monitoring-Platform/docs/XIAN_CLIENT_VISUAL_REVIEW.md>)。它描述带租约、WHU 对照和高误判层降级的复审方案，后续 v61–v67 本机立面修编仍以各版本真实台账和判图记录计算覆盖。
- 当前最新原图索引、确认位置、调整面积和归档说明，从 [v67 交付说明](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/16_街区批量立面复核_v67/交付说明.md>) 与 [当前进度页](<F:/亚米遥感系统/02_城市成果/西安/西安三期全域生产_20261202/生产进度.html>) 进入。
