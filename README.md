# 城市更新遥感监测平台

贯通 **建筑识别 → 外立面与位置治理 → 时序关联与状态 → 面积与可追溯交付**，通用系统与西安、北京等城市批次分别管理。

**新全域生产默认启用 API 复审**。建筑候选筛查后复核屋顶，几何返修后复核轮廓，V2 位移和 R4 关联后复核三态。全部新增、拆除及高风险或抽查稳定事件入队。使用 `bind` 固定提供方和模型，按 [运行说明](docs/F_DEPLOYMENT.md#视觉-api) 配置。旧批次沿用原绑定。

**主入口** 见 [F 盘运行说明](docs/F_DEPLOYMENT.md)。当前模型选择为 `urban_submeter_20261201`，可用 `./start-system.ps1 status` 查询，用 `./start-system.ps1 verify` 校验。通用批次和全域批次分别使用独立清单。

[模块状态](docs/MODULE_STATUS.md) · [全域治理和复审](docs/FULL_AREA_AUTOMATION.md) · [规则体检与迁移](docs/RULES_MIGRATION_20261214.md)

以下为已配置 Python 环境下的通用入口。12 月初的进度、旧机器路径及临时预算只供[历史追溯](docs/REMOTE_SENSING_WORKSPACE_HANDOFF_20261203.md)。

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
