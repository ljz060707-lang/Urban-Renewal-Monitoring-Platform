# 当前模块状态（2026-12-14）

本机运行以 [F 盘运行说明](F_DEPLOYMENT.md) 为准。下列信息记录通用发布及其适用条件。

当前运行版本和接口见 [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md)。过去训练过程见 [历史进展](history/MODULE_STATUS_before_system_20261202.md)，不将历史“启动”“训练中”当作实时状态。

全域自动化扩展已实现独立 `system full-run` 调度、实际几何治理、辅助视觉复审和修复循环、三态及面积导出、交付校验与本机回传；以 [全域流程说明](FULL_AREA_AUTOMATION.md) 和对应批次实时回执判断运行状态。此扩展不代表原表中各模块已取得全国精度资格。真实影像复审已发现视觉模型也可能误接受外立面，几何不合格仍需修复，不能把自动化完成写成精度问题解决。

| 模块 | 当前选择 | 状态 |
|---|---|---|
| 原生建筑识别 | B0 保留权重 | 默认屋顶候选，尚无全国独立精度资格 |
| 外立面 | E3 step120 | 独立诊断，不执行未经验证的 roof-minus-facade |
| 位置 | V2 M_CORR step3634 | 完整实例的参考格网位移候选；原始几何另存，绝对位置未认证 |
| 分栋 | R21 研究对照 | 默认不启用未晋升 R22/R23 选择器 |
| 跨期匹配 | 通用 RuleTracker（R4 算法） | 独立于西安文件、街区和日期，输出候选身份 |
| 状态确认 | TemporalStateEngine | 日期去重、观测跨度、质量、间隔与前后段确认已修复；presence 差分不等于事件 |
| 全域视觉复审 | 新批次默认 API | 建筑、返修几何、三态分别留证，服务与模型按清单固定 |
| 公共变化 | Full20 | 非默认 validation_candidate |
| 单期 presence | SN7 detail 3000 | 非默认候选；3–5m 开发尺度，微小拆除未改善 |
| 面积 | 精确米制 polygon 并集与格网交集 | 保留未知与 null 物理面积，屋顶与地面 footprint 分开 |
| 城市推广 | release + city batch | 城市适配隔离；先校验、计划和小范围验收 |

旧教师、过时 RSBuilding 条目和未晋升 SCanNet 退出当前选择表。清理和检查结果见 [本轮验收](validation/system_20261202/ACCEPTANCE.md)。stable/微小拆除准确率问题仍未解决。
