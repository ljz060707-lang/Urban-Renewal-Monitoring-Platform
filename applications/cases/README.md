# 城市批次与案例

这里是应用清单与案例索引。通用算法在 `src/urban_monitor/submeter`，版本选择在 `configs/system/release.yaml`。案例不得向通用模块反向导入，也不得自动合并参数。

| 案例 | 输入和成果归档 | 使用边界 |
|---|---|---|
| 西安 | F 盘 `02_城市成果/西安`；本次新批次 `西安2026-1202/01_输入` | 既有开发与应用资料；不代表全国精度。旧 R3/R4 独立脚本在 `xian/legacy_tracking`，不参与通用入口 |
| 北京南站 | F 盘 `02_城市成果/北京南站` | 历史交付索引，未在本次重跑 |
| 北京通州 | 既有通州工具和来源归档，见历史报告 | candidate building-change objects，不是确认建筑统计 |
| 深圳 | F 盘 `02_城市成果/深圳` | 历史应用资料，未在本次重跑 |

`template/` 供新城市复制，不能直接运行。逐项绑定真实影像、有效区域、实际获取日期、米制投影格网、独立输出目录和已验证的模型路由。单城市诊断阈值只能通过带 city_id、release_id、evidence_ref 的 adaptation 文件指定，默认仅作诊断。模型权重和时序阈值变更需要新 release。

历史 `applications/single_date` 是西安单期案例冻结实现；`applications/xian_r5` 保留历史输出字典和回归夹具。二者不再决定新批次的系统参数。
