# 西安三期建筑客户端视觉复审（历史专项）

本文仅适用于 12 月 5 日的西安客户端任务。新全域生产按 [F 盘默认 API 流程](F_DEPLOYMENT.md) 执行。

12月5日按用户要求改为当前会话连续复审，原定时任务已暂停。使用 `-Action claim -Batches 4` 一次认领和下载四批，云端并行裁图，客户端逐批看图并提交。新增和拆除事件优先。同一事件两侧的观测尽量在同一批认领。事件顺序在优先级内确定性打散，使影像边界目标分散到不同批次。每批校验规则与原队列一致。完成提交后，PowerShell 将原联系图存入 F 盘复审目录的 `联系图原件`，校验 SHA256 后在账本登记，并移除对应的云端临时副本。生产影像、封存治理库和成果由原交付目录保管。

工具在 `D:/Codex/Urban-Renewal-Monitoring-Platform/tools` 下。所有视觉判定由当前客户端直接看图完成，禁止调用外部 API、云端 VLM 或其他模型推理服务，也不要求用户标注。会话结束后账本可续用。

每轮从这个固定目录执行 PowerShell 命令。历史客户端需要通过 XIAN_REVIEW_SSH_SERVER 和 XIAN_REVIEW_SSH_KEY 指定当次服务和密钥路径。禁止沿用已释放实例。

```powershell
Set-Location -LiteralPath 'D:/Codex/Urban-Renewal-Monitoring-Platform'
& ./tools/xian_client_review.ps1 -Action monitor
```

## 交付前

远端只读生产目录的 `PIPELINE.json`、`HEARTBEAT.json`、`DELIVERY.json` 和用于细分阶段的 `CURRENT.json`，并读取 `df`、进程身份和 boot ID。`delivery_ready` 为假时，只汇报当前阶段、该阶段对象数、磁盘、停滞/报错及原因。区分心跳的 `objects_done`（已初审观测）与 `CURRENT.detail.new_objects`（本轮分期位移进度）。`issues` 为空时可写当次未见停滞或报错。读取失败要说明具体文件或 SSH 错误。无全域回执时，已复审0、剩余和工期尚不可计算。禁止启动或重启原生产服务。样区回执不触发全域复审。

## 认领、看图和提交

全域 `delivery_ready=true` 后，首次执行：

```powershell
& ./tools/xian_client_review.ps1 -Action install
& ./tools/xian_client_review.ps1 -Action claim -Batches 4
```

安装动作只向独立目录 `outputs/full_delivery_v6_client_review/tools` 写入两个工具脚本。首次认领核对原交付的治理库 SHA256，并绑定回执身份。源库用 SQLite `mode=ro` 与 `query_only` 打开。独立库 `review_client.sqlite` 存 `claims`、`claim_items`、`verdicts`、范围及事件关联。一次事务认领本轮批次，每批租约15分钟。到期未提交的返还队列，已有效提交的主键不重复。恢复会话时可从同一份联系图继续提交仍有效的租约。

顺序固定：

1. 全部原交付新增和拆除事件。按 UID 去重看关联观测，另一时期没有关联轮廓时也复核对应位置。事件两侧的所有判定完成才计为事件复审完成。
2. 尚未复审且治理后面积≥100 m² 的 C、S 级对象。
3. 其余 C 级按期次与面积四档 `<1`、`1–<5`、`5–<20`、`20–<100 m²` 分层。每层固定随机种子，无放回最多200个。小层全查。

每批最多24个生产目标，混入至少5个已验证 WHU 非建筑对照，共20–29格。尾批用更多对照补足展示数量。只读取命令返回的 `local_sheet`，用客户端 `view_image` 看编号联系图，必要时把联系图局部另裁查看。不要查账本映射、源 tier 或分数，不要在报告里列对照身份。每格左为原图、右为带目标轮廓图。事件格同时显示另一时期，分别标有 `Judge` 与 `Context`。只按 `Judge` 对应时期判断目标内是否有可见屋顶。对照也用相同格子显示；其用于本批误接受检测，不用于估计西安精度。

每编号判为 `building`、`not_building` 或 `partial_roof`。能确定目标只有部分为真实屋顶才用 `partial_roof`。无法看清按用户规则提交 `not_building` 且 `forced=true`。清楚非建筑则 `forced=false`。所有编号都提交，不能用默认批量赋值冒充看图。按判读写一个 UTF-8 JSON，形如：

```json
{
  "claim_id": "从认领回执抄取",
  "image_sha256": "从认领回执抄取",
  "answers": {
    "1": {"verdict": "building", "forced": false},
    "2": {"verdict": "not_building", "forced": true}
  }
}
```

实际 JSON 的编号必须覆盖整张联系图。提交：

```powershell
& ./tools/xian_client_review.ps1 -Action submit -Answers '<本机绝对JSON路径>'
```

服务端先验对照。`building` 和 `partial_roof` 都属于误接受已知非建筑。对照误接受率严格大于20%时，整批废弃，记录并汇报 `control_errors/controls`，重新随机编号、换一组对照后重审。未写入任何该批产品判定。同一回执重发是幂等的。每轮汇报已审及剩余观测数、事件数、强判比例、对照误判率和剩余时间。连续操作的工时用当轮首个租约创建到最后一批有效提交之间的墙钟时间估算。脚本返回的 `eta_hours` 基于全部历史墙钟，包含旧定时任务的等待。在本轮能完成的时间内认领，提交完再认领下一轮。

## 一天内优先处理的并行筛查

云端一次性服务 `xian-client-day-screen.service` 以 12 个进程按空间条带读取已封存的屋顶、外立面和有效覆盖证据，为全部复审任务记录原生产面积、轮廓内部采样、屋顶支持和中心附近的位移线索。进度写入 `outputs/full_delivery_v6_client_review/day_screen/SCREEN.json`。筛查读原治理库和复审账本，结果另存为 `day_screen/rank.sqlite`。

完整筛查写出后，认领程序核对原交付回执摘要和覆盖总数，在既定三级优先顺序内优先领取面积影响大、屋顶证据冲突或覆盖不足的任务。两期视图继续只显示编号、影像与轮廓。已有有效判定继续生效。筛查使用已有模型证据和稀疏采样，记录的是复审线索。每日汇报分别记录筛查覆盖和客户端实际判读量。

## 三期联审与累计变化修正

`tools/xian_client_temporal_screen.py` 只读核对两个时段对 2019 观测 UID 的守恒关系，并记录三类联审线索。中期出现后消失的组用实际中期 UID 配对，早晚期范围重合且中期缺席的候选用空间相交提名，两段都为稳定但相邻期轮廓面积比达到 3 的组进入边界检查。排序分值用于领图。每类线索的判断以三期原图为准。

`tools/xian_client_temporal_visual.py prepare` 在同一组三期窗口内生成联系图，隐藏原状态和筛查分数。联系图含 6 组生产候选和 4 组已核验非建筑对照，每组三期。对照使用同一来源的亮度变体，按视图报告误接受数。提交后保留原始联系图和带 SHA-256 的判定，下一批会避开已通过的事件对。

累计变化版由 `tools/xian_client_change_patch.py` 单独生成。三期联审只有三个日期均明确非建筑时才可同时剔除关联两事件。确认三期为同一栋小屋时，可以用三期原生裁图描绘各期屋顶，按相应期的生产位移落到成果格网，并扣除其他建筑已占用的位置。两阶段保持稳定状态，各期边界随可辨认屋顶更新。其他疑难边缘有明确屋顶的保留屋顶，证据不足片段保留原状态。修正工具重建受影响窗口，对照原三态和轮廓 TIFF，再写出独立新版并核算实际变化像元。

## 整层降级、导出与停止

抽样报告估计以客户端复审为参照的分层误判比例，同时列出非建筑、部分屋顶、forced、样本分母与95% Wilson 区间。抽到全层时报告普查比例。没有独立西安真值，不能将这个比例称为真实精度。默认以95% Wilson下限超过20%为「高误判率」，普查层用观测比例超过20%。所有该层残余 C 对象加 `C_DOWNGRADED`，整层降低可信级别；仅经过有效逐项复审的 `not_building` 删除，`partial_roof` 加标记，保留原实测轮廓，避免凭裁剪图生成未测量几何。

前后两侧有任一有效屋顶即为该侧存在。两侧都存在为 `stable`，只后期存在为 `addition`，只前期存在为 `demolition`。两侧均无建筑的候选从派生事件产品剔除，账本与原成果保留。没有测量轮廓的一侧可记录视觉存在，事件边界使用有实测几何的一侧，该缺测期不会生成建筑轮廓。原候选前后来源 UID 可回溯。未入逐项范围的对象沿用原估计或按抽样整层降级。

`claim` 返回 `queue_complete` 后启动并跟踪独立导出：

```powershell
& ./tools/xian_client_review.ps1 -Action start-export
& ./tools/xian_client_review.ps1 -Action export-status
```

这个独立服务只写 `full_delivery_v6_client_review`，复用原 GIS 导出和结构审计。结果包含三期建筑面积与轮廓 TIFF、两个间隔的三态面积及 TIFF、矢量和分层报告。若失败，汇报独立导出服务日志，保留账本与已导出文件。可修复的独立导出故障可按日志修复后续跑，但不重启生产服务。

`CLIENT_DELIVERY_READY` 后执行 `-Action download`，逐文件检查字节和 SHA256，结果放到 `F:/亚米遥感系统/06_验收与审阅/西安三期客户端视觉复审`。核对 `LOCAL_CLIENT_DELIVERY.json` 已生成且 `local_transfer_verified=true`。原定时任务保持暂停。

最终质量声明只写：**客户端视觉复审，未经独立真值验证**。
