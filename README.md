# 城市更新遥感监测平台

贯通 **建筑识别 → 外立面与位置治理 → 时序关联与状态 → 面积与可追溯交付**，通用系统与西安、北京等城市批次分别管理。

当前版本 `urban_submeter_20261201`，整理日期 2026-12-02。先读 [整体系统与生产说明](docs/SYSTEM_PRODUCTION.md)、[当前模块状态](docs/MODULE_STATUS.md) 和 [本轮验收](docs/validation/system_20261202/ACCEPTANCE.md)。

从零接手或交给其他 AI 审查，读 [完整工作区交接与现实堵点](docs/REMOTE_SENSING_WORKSPACE_HANDOFF_20261203.md)：包含项目/资产索引、固定权重和参数、实际生产链、历史负结果、三天预算，以及12月3日晚新核实的补检坐标错误和重启后未恢复问题。

12月4日后续按 [V2修复方案](docs/REMOTE_SENSING_RECOVERY_PLAN_V2_20261204.md) 执行；补检坐标已迁移修复、B0保持一致，守护和样区计时已接入。当前实际完成与未闭合项见 [V2执行记录](docs/validation/recovery_v2_20261204/ACCEPTANCE.md)，主全域交付尚未完成。

```powershell
$env:PYTHONPATH = "$PWD\src"
python run.py system status
python run.py system validate --batch <城市批次.yaml>
python run.py system plan --batch <城市批次.yaml>
python run.py system run --batch <城市批次.yaml>
```

| 内容 | 入口 |
|---|---|
| 通用算法 | [src/urban_monitor/submeter](src/urban_monitor/submeter/) |
| 当前模块、权重与参数 | [release.yaml](configs/system/release.yaml)、[模型注册表](configs/registry/models.yaml) |
| 城市输入、适配与产出 | [案例与模板](applications/cases/)；数据、权重保存在外部资产根 |
| 可确认的时序状态 | [state_engine.py](src/urban_monitor/temporal/state_engine.py)，命令 `temporal-fuse` |
| 清理与旧结果 | [系统说明](docs/SYSTEM_PRODUCTION.md)、[历史资料](docs/history/) |
| 文件导航 | [CodeGraph 配置](codegraph.json)、[逐文件索引](docs/CODE_INDEX.md) |

B0 保留屋顶识别基线，E3 作独立立面诊断，V2 作参考格网位移候选；R4 规则匹配已抽出为通用实现。禁止自动加载最新实验。Full20、SN7 presence 为非默认研究候选。

当前可运行产品为 **research_candidate**。工程贯通不代表全国精度通过；stable 物理身份与微小拆除仍有局限，新城市需要独立小范围验收。原始输入、冻结城市结果和已验证权重不覆盖。

旧训练及审阅资料见 [整理前 README](docs/history/README_before_system_20261202.md)，其中的历史命令不作为当前生产入口。
