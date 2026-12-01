> 历史实验/继承记录。当前模块选择和运行方式以 [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md) 为准；本文的旧启动命令不适用于新批次。

# 工作区继承与模型迭代基线（2026-11-24）

本项目是多城市亚米遥感系统。西安是应用及开发验证批次，不能用西安的结果代表整个模型或跨城市能力。本文件将原项目进展、初始配置、冻结权重及研究结论对应到新工作区，后续修改从这里接续。

## 工作区与证据

| 用途 | 规范位置 |
|---|---|
| 当前源码、Git、模块文档 | `D:\Codex\Urban-Renewal-Monitoring-Platform` |
| 影像、数据、权重、训练与城市产出 | `F:\亚米遥感系统` |
| 双目录 VS Code 工作区 | `D:\Codex\亚米遥感系统.code-workspace` |
| 本次本地继承包 | `F:\亚米遥感系统\06_验收与审阅\工作区继承_20261124` |
| 历史旧工作区 | `C:\Users\ljz52\Documents\Codex\2026-07-18\urban-renewal-phase1-starter-v0-2` 及历史 D 盘映射，仅作溯源 |

继承前代码基线为 `da540156744b8bc3d32e9ee97aeb7a490d051596`。本地包保存继承前 Git 跟踪文件的 SHA-256、完整配置原文及逐项参数、模块资产现址核验、冻结路由依赖核验、城市成果及训练轮次清单。新增工作区 YAML 只把代码快照指向当前 D 盘仓库、产出指向独立新目录；原冻结清单保留。

这些资料是可追溯的继承记录。配置中的设定值、实际执行日志中的值和最后入选权重分开解释；历史配置或模型出现在目录中，不等于已经完成训练或获得生产资格。近期旧聊天摘录仅作决策背景。没有逐字审读全部历史聊天，也没有重新认证所有历史训练结果。

本次回读结果：828 条模块资产存在且长度一致；三个冻结权重与 447 项运行依赖合计 450 项哈希全部一致；保存 208 项配置与配套原文，逐项展开 134,456 个配置或结构化记录值（包括配套记录字段，不等于模型自由参数数目），原文快照哈希全部通过、解析错误为零。新工作区 validate 通过（13 项输入、3 期），plan 通过（6 个影像单元、3,538,944 像素）；未创建推理产出目录。Git 索引检查及差异格式检查通过。

本机可用的无推理校验入口如下；原环境缺 fiona，直接执行旧 integration 脚本的普通 `--help` 会失败，应用模块入口可用：

```powershell
Set-Location 'D:\Codex\Urban-Renewal-Monitoring-Platform'
$env:PYTHONPATH = "$PWD\src"
& 'C:\Users\ljz52\.conda\envs\rsbuilding-win\python.exe' -m xian_r5.application --application validate --manifest 'F:\亚米遥感系统\06_验收与审阅\工作区继承_20261124\real_multiepoch.workspace.yaml'
```

## 全部模块的接续关系

各模块代码入口与现址见 [模块状态](MODULE_STATUS.md)；城市与模型的存放规则见 [模型与城市应用范围](MODEL_AND_CITY_SCOPE.md)。

| 模块 | 接续基线及证据边界 |
|---|---|
| 影像、实拍日期与质量 | 保存原始 acquisition、有效覆盖和格网。实际日期优先于文件名；同日重复不作独立观测，混合日期另记。 |
| 建筑语义识别 | B0 为西安应用保留基线，原始 RSBuilding FoundationEncoderDecoder/Swin-T，WHU 历史建筑监督；公共 Swin 权重另列。补检和精修保留研究状态。 |
| 外立面治理 | 应用 E3 step120，独立 sigmoid 屋顶/立面辅助头，仅诊断，不执行 roof-minus-facade。2019 治理训练单独绑定。 |
| 位移与配准 | V2 M_CORR step3634，整栋研究候选位移；错误参考拒绝、绝对位置和物理地面轮廓仍未认证。参考拟合不得计作独立精度。 |
| 分栋与轮廓 | R21 成对分栋为对照，R22 多候选切口、R23 续训未实现净匹配增益。11 月 24 日选择器未晋升。 |
| 时序身份 | 应用 R4 为 mutual-best/重叠/形状/邻域规则，无已训练身份网络。R5 TBIA 为手工诊断，不能编造权重。 |
| 存在、缺席与事件 | 按实际相邻观测关联；候选轨迹与 physical_id 分开。漏检、遮蔽、日期未知和配准冲突不能直接确认为缺席或拆除。 |
| 公共变化教师 | DSIFN、S2Looking 为历史教师；Full20 为 validation_candidate，独立留出资格按原协议保留，不能以历史 test 反复调参。 |
| 工地与地表状态 | 保留 `construction_activity_v1`、`surface_state_v1` 与原注册证据；工地、伪标签和工程设施不自动等于确认更新。 |
| 面积、交付与审阅 | 精确米制 polygon 并集与格网交集、完整像元分母；纯平移保持面积。没有相机/屋顶平面证据时物理修正、地面 footprint 面积保留 null。人工审阅单独溯源。 |

## 初始参数与权重

初始阶段和后续应用分别保留，不能把 `configs/phase1.yaml` 当成当前 R5 的唯一配置。

| 参数层 | 已读取的关键值 | 原文 |
|---|---|---|
| 早期实例训练 | seed=42；512 chip/64 overlap；20 epochs、batch=2、lr=.005、weight_decay=.0005；score/mask=.50 | `configs/phase1.yaml` |
| 早期 tracking | 匹配权重 IoU=.15、buffer IoU=.35、bbox=.10、centroid=.25、area=.10、shape=.05；min_iou=.08、min_buffer_iou=.12、max_distance=25m；min_persistence=2 | 同上；完整参数见本地逐项台账 |
| 早期 student export | 10m、min_mapping_unit=200m²、supersample=4、min_fraction=.05 | 同上；不是所有后续版本的统一阈值 |
| Full20 配置 | 20 epochs、batch=4、patch=256、lr=.0001、seed=42；S2Looking/SECOND/DSIFN 采样权重=2/1.5/1 | `configs/change_public_v2_multisource_windows_full20.yaml` |
| controlled building v2 配置 | B0 初始化；image=256、batch=2、epochs=30、lr=.0002、weight_decay=.0001、patience=5、threshold=.5 | `configs/building_foundation_v2.yaml`，属于该实验设定 |
| 应用 B0 | 原始 `>0.5`；native256/stride192，概率加权融合、8 连通；原始预处理与 FP16 协议 | 迁移版 `MODEL_ROUTING_MANIFEST.migrated.json` |
| 应用 V2 | HR256/LR64、RGB/255；common12/residual4/total16、tau=.1、support=.8 | 同一冻结路由及 runtime |

三个冻结应用权重的 SHA-256：

```text
B0  f71c0c0807e33ef422511e9b24766dbe89e7215d0837ea21d0ffa2d8d185cfa7
E3  edd60b9fa93b8f8229c64e3349e72cb49803dc600ac3a6263b7b69af368e100c
V2  00d668cb8838aed8537db451c54bed887ccfeb578d1f9c07031b21b5823d65e5
```

现址通过 F 盘 `05_训练记录与模型/按模块管理/模块模型资产索引.csv` 定位。冻结旧版本使用硬链接入口，新版本必须另存，不能原地覆盖。

## 最新进展与下一轮起点

三大模块的输入输出、旧规则对立面模型的实测影响、分栋排序回放及下一轮组合验证见[三大模块协作与选模](THREE_MODULE_FRAMEWORK.md)。

11 月 24 日完成的西安诊断使用 72 个既用开发窗。R21 三期匹配合计 440；人工参考联合选择 R22 已有切口后可达 694（+254），该数是参考约束的可达空间，不是新模型增益。轻量双头选择器在内选 47 个有安全候选的父对象中，仅 9 个将安全切口排第一；门槛仍选择全部保留，因此未晋升。

第三期零覆盖 342 条中 291 条集中在三个窗口，涉及可能清拆与低对比遮蔽。下一轮先区分真实变化、不可观测和清晰影像漏检，再在空间隔离的 FIT/INNER 构造同父对象的安全切口、误拆难例和保留原状监督。继续冻结 R21 对照、独立验证误拆/失配与净找回；新街区取得净收益后再讨论全市运行。

完整报告在 F 盘 `06_验收与审阅/西安/20261124_分栋与零覆盖诊断/诊断报告.md`，研究代码在 `research/building_governance/xian_split_and_coverage_diagnostic`。

## 已知缺口与迭代约定

- `configs/registry/models.yaml` 中 WHU 尚无成功权重、CUDA 缺库等文字是早期登记，与已绑定 B0 的后续应用证据不同。`docs/EXPERIMENT_STATUS.md` 的 running 数也是历史快照，不能当实时任务状态。保留原记录，通过版本、日期和回执判定。
- 历史待核权重清单继续保留；存在与长度核验不证明角色、训练完整性或跨城精度。训练缺件以训练轮次完整性清单为准。
- 本次新增运行清单的 validate/plan 结果保存在本地继承包。通过清单校验和推理计划仅证明这些阶段可用；本次没有执行 GPU 推理、训练或全市验收。
- 每次迭代记录：模块、前一代码提交、配置及权重哈希、训练/内选/独立评价分区、实际日期、固定对照和分母、是否使用 GT 拟合、误拆与退化、新输出路径、晋升或未晋升结论。
- 更新 `MODULE_STATUS.md` 和 `CHANGELOG.md`；源码新增或迁移时重建代码索引。城市产出仍按地点与产出批次保存，模型权重、曲线和参数按模块及版本保存。

Codex 侧栏同步属于独立的桌面索引问题。历史对话报告新项目已在后台登记，但本次项目列表仍未显示它，因此不宣称当前聊天已切换到新项目。
