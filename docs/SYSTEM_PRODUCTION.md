# 整体遥感系统：通用框架、城市批次与生产入口

本机运行以 [F 盘运行说明](F_DEPLOYMENT.md) 为准。下列信息记录通用发布及其适用条件。

更新日期：2026-12-02。系统版本 `urban_submeter_20261201`（12 月 1 日创建，12 月 2 日完成整理）。当前可运行链路发布的是**研究候选产品**。工程贯通与全国独立精度资格分别记录；stable 身份和微小建筑拆除仍需独立目标尺度数据验收。

**新全域生产默认启用 API 建筑复审 → 几何复审 → 三态复审**。新批次先执行 `./start-system.ps1 bind 输入.json 已绑定.json`，再按 [F 盘说明](F_DEPLOYMENT.md) 核对服务配置和复审计划。

**全域治理自动化入口**：`python run.py system full-plan/full-run/full-status --manifest <JSON>`。它接续已封存全域证据，实际执行剔除、位移、视觉复审、补检恢复及自动导出；跨机生产另运行哈希校验回传器。完整执行链、复审修复循环与已发现的高层立面复审局限见 [FULL_AREA_AUTOMATION.md](FULL_AREA_AUTOMATION.md)。本入口是明确的生产批次扩展，不改变下述旧研究接口的诊断默认值或通用冻结权重。

**当前西安全域任务的日期约定已由用户更新**：按 2018、2019、2020 三期标签顺序生产，实际日期仅存来源记录，不作为该批次阻碍。见[本批次约定和执行状态](../applications/cases/xian/production_20261202.md)。下文原有日期确认器描述适用于其原接口，不覆盖此项明确的批次约定。

## 1. 唯一的当前入口

`configs/system/release.yaml` 决定通用模块、模型哈希、固定协议和默认参数。`configs/registry/models.yaml` 仅保留当前选择及仍有用途的研究候选。`python run.py system` 编译独立城市批次并调用通用核心；不搜索 work，不搜索最新 checkpoint，不按历史报告恢复参数。

```powershell
$env:PYTHONPATH = "$PWD\src"
python run.py system status
python run.py system validate --batch <本地城市批次.yaml>
python run.py system plan --batch <本地城市批次.yaml>
python run.py system run --batch <本地城市批次.yaml>
python run.py system resume --batch <同一城市批次.yaml>
```

本机 GPU 解释器为 `C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe`。旧 README 的 demo、all、change-all 是其他训练/演示工具，不能替代本入口。

## 2. 三大模块怎样贯通

```mermaid
flowchart LR
  I[城市输入清单：影像/实际日期/有效区/米制格网] --> Q[来源与质量检查]
  R[固定 release 与权重哈希] --> M1
  Q --> M1[M1 可见屋顶识别 B0]
  M1 --> M2[M2 E3 风险诊断 / V2 位移候选]
  M2 --> M3[M3 相邻实际时相匹配 / 可观测性 / 状态]
  M3 --> O[单期轮廓/1-0-U 候选/面积/回执]
  O --> V[城市批次独立验收]
```

| 模块 | 当前选择 | 输入输出与协作原则 | 资格 |
|---|---|---|---|
| M1 建筑识别 | B0 原始 RSBuilding / Swin-T 保留权重 | 原生 RGB 按原协议推理；输出概率、可见屋顶轮廓与来源，不用后续立面结果覆盖模型输出 | 保留候选基线；无全国精度认证 |
| M2 外立面与位置治理 | E3 step120；V2 M_CORR step3634 | E3 独立 sigmoid 输出立面风险；V2 在完整实例上下文下输出总位移候选；原始几何、管理几何和证据分别保留 | 立面诊断、参考格网位移候选；绝对定位与地面 footprint 不自动获证 |
| M3 跨期与状态 | 提取后的 R4 规则匹配；实际日期和可观测性规则 | 匹配只产生候选身份；冲突、缺帧、遮挡和未知日期保持 U；必要时原始影像 B0 局部复查 | 无已验证的学习式 physical_id；变化仍为候选 |
| 面积与交付 | 精确 polygon 并集及格网交集 | 以批次米制 CRS 计算；完整格网像元为分母；平移守恒；缺少相机/屋顶平面证据时物理面积为 null | 面积算法已回归；资格跟随其几何来源 |

“发挥最佳状态”按现有对照证据选取模块，不以训练时间或文件日期排名。B0 不被 E3 的未验证减法覆盖；V2 不与其他位移重复叠加；匹配不把共同漏检当作稳定；各模块原始输出和治理结果均可追溯。R21 分栋是保留研究对照，尚无可靠增益的分栋选择器不进入通用默认链。

公共 `TemporalStateEngine` 独立提供有概率/质量证据的状态确认（`temporal-fuse`）：独立实际日期、连续有效观测、最小跨度、前后阶段确认、缺席质量和最大间隔均须满足。当前 B0/R4 候选几何链不提供合格的 vacant/construction 概率，因此不会伪造概率强行接入确认器；两个层次的结果不能混称。SN7 单期 presence 候选仅供其尺度的研究调用。

## 3. 系统、机器资产和城市案例分开

| 层次 | 存放位置 | 可以影响什么 |
|---|---|---|
| 通用算法 | `src/urban_monitor/submeter`、`temporal`、`change` | 所有批次共用的实现 |
| 通用版本 | `configs/system/release.yaml`、模型注册表 | 明确选定的模块、哈希与协议；不能由城市批次改写 |
| 机器模型绑定 | F 盘 `05_训练记录与模型/通用系统绑定/urban_submeter_20261201/MODEL_ROUTING.json` | 解释器、固定权重与原始运行依赖的路径 |
| 三个保留权重 | F 盘 `05_训练记录与模型/按模块管理` 各模块的 B0/E3/V2 目录 | 与来源逐项 SHA256 一致的模型资产 |
| 城市批次 | `applications/cases` 模板；本地城市输入目录 | 影像、实际日期、格网、资源限额、独立输出目录 |
| 城市适配 | 单独 adaptation 文件，绑定 city_id/release_id/证据 | 本批次有证据的长宽比诊断；不能改通用权重或时序阈值 |
| 城市成果 | 指定 output_root 下的 `<city_id>/<batch_id>` | 单批次产品、参数快照、来源和验收 |
| 旧实验与负结果 | `docs/history`、版本历史、F 盘校验归档 | 仅解释历史决策，不参与自动路由 |

已从 `xian_r5` 抽出 10 个共用源文件及独立规则匹配器。旧 import 名只是指向新实现的兼容入口，无第二份旧算法可回退。通用核心不导入城市案例、research 或 work。旧 R3/R4 案例脚本从 work 移到 `applications/cases/xian/legacy_tracking`；匹配器不再动态导入它们，不再带固定西安纬度、日期和街区列表。

底层冻结模型工厂的历史路径仍出现在**显式的机器路由**中，其 447 个运行依赖逐项校验；不把这些路径当成城市输入或全国参数。复制三个权重至按模块目录不改变其训练来源和适用性。旧城市成果与冻结运行包不改写。

## 4. 过时与失败方案怎样退出

本轮从当前工作树删除已结束的时序试验启动/训练/诊断源码、未晋升 R22/R23、旧微调配置及其专属试验测试；具体每个文件、长度和哈希见 [RETIREMENT.json](validation/system_20261202/RETIREMENT.json)。原源码可从记录的 Git 提交或 F 盘 zip 追溯，生产入口不读取归档。保留通用有限梯度更新、BN 失败回滚与对应行为测试，避免删除已验证的有效修复。

旧 DSIFN/S2Looking 教师、过时 RSBuilding 状态条目及两组未晋升 SCanNet 权重退出当前模型选择表，转为 [历史模型记录](history/models_retired_20261202.json)。SCanNet/Presence 通用适配器属于可复用代码，保留接口与测试；被拒绝的 checkpoint 配置不作为候选默认入口。Full20 与 SN7 单期 presence 保留为非默认研究候选。

历史进展不再放在当前 MODULE_STATUS 顶部堆叠，过期“训练中”“待修 CUDA”的记录移为历史资料。CodeGraph 排除 work、外部依赖、原始数据和归档，减少无效代码召回。禁止按文件名中的 best/latest 自动替换权重；哈希不符必须报错。

## 5. 新城市启动顺序

1. 从 `applications/cases/template` 复制批次模板到城市输入目录，填写真实路径；同一份通用 release 可以绑定不同城市。
2. 核查实际获取日期、来源标识、有效区域、投影和 GSD。名义年份只用于分组；重复获取、不可观测与混合日期保留原状态。
3. 先运行 validate 和 plan。它们核对输入与权重依赖，不生成城市推理产品。按实际范围设置 max_input_pixels 与时间限额。
4. 对有代表性的小区域运行 run，检查原始轮廓、接边几何/位移残差、立面风险、假拆除和微小目标召回，再决定扩大批次。颜色匀化或羽化通过不能替代几何对齐验收。
5. 生产产品先记 candidate。独立人工/GT 核验、物理身份和定位证据按城市范围另行记录；工程执行成功不能直接成为“全国精度通过”。

system 入口本次没有接入训练或自动下载。日后需要调整模型，形成新的模块版本、固定对照与独立验收，再更新 release。城市运行不能反向修改模型训练权重。

## 6. 验证与仍存在的限制

验证记录汇总见 [验收记录](validation/system_20261202/ACCEPTANCE.md)。R4 迁移在 stable、split/merge、gap、shift 四组合成场景中 tracks、edges、conflicts 完全一致；这是迁移一致性，不是影像准确率。另有两城市投影与整体平移、参数隔离、拒绝旧权重、原始日期、面积和缓存续跑回归。

此前 SN7 单期 presence 组合 stable F1 50.03%→53.39%，微小拆除命中 105→93/849，故未晋升事件模型；约 3–4.8m 像元开发资料不能证明亚米微小建筑效果。详见 [已完成的时序更新](STABLE_TINY_UPDATE_20261129.md)。本轮整理不改变这一负结果，也不宣称模块整合本身提高了准确率。

## 7. 采用的工程工具

采用 [CodeGraph](https://github.com/colbymchenry/codegraph) 的本地索引与调用关系核查，当前安装版 1.5.0；使用项目 `codegraph.json` 控制索引范围。首次索引 1389 个文件、22414 个节点、60881 条关系，清理后重新索引。

采用 [mattpocock/skills 的 codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md) 与 DEEPENING 中的接口设计和行为测试原则：把城市选择、配置编译和可复用算法放在清楚的接口上，通过调用结果验证替换。未安装整套无关插件，也未运行自动委派流程。
