# 2026-11-26 时序续训

此版本保留上一轮封存代码、缓存、权重与报告。两组均从 `extended_factorized` 的相同入选权重严格加载，采用全新 AdamW、学习率 2e-5、batch 2、固定继承的 BN 运行统计。不是官方 ChangeMamba 复现，也不消除父权重早期混合方向监督的历史影响。

- S2Looking 方向未统一，训练及评价关闭 new/dem 有效掩码，只保留 CD 联集监督；不报告其方向精度改善。
- BANDON 验证使用上一轮经原始 GT 核验的独立修正标签，不再遗漏 255 变化正例。
- SN7 按训练来源 AOI 与连续三个区间构成四个来源月份，只在每个区间均为同 ID 建筑且 valid/sv 有效的共同像素施加存在正例和概率方差损失。事件、边界歧义和无效区域不施加持续约束。来源月不是确切拍摄日。
- `protocol_only` 与 `sequence_consistency` 使用相同的普通影像对和四月链监督样本、更新预算、随机种子；附加时序损失权重分别为 0 与 0.5。两组都使用链上的普通监督损失，以免将增加数据量误算成一致性约束增益。
- 固定监测集包含非 SN7 每源 hash-first24 原生块的所有 256 窗口，以及 SN7 全部验证窗口，以保留完整时间链。选模同时考虑七个任务 F1、跨期跳变率和持续建筑漏判率；超过预设退化门槛则拒绝，允许保留 epoch0 父模型。
- 每组最多12轮，每轮256个普通 batch 加64个三对影像链 batch；每组训练上限2小时。不是全数据遍历的 epoch，不保证收敛。之后自动执行父模型与两候选的完整验证和历史 TRAIN 来源评价，生成新报告、曲线与哈希核验归档。Test 图像不读取，城市模型不自动晋升。

```powershell
Set-Location D:\Codex\Urban-Renewal-Monitoring-Platform
$env:PYTHONPATH='src'
& C:\Users\ljz52\.conda\envs\rsbuilding-win\python.exe research/temporal_tracking/continuation_20261126/train.py --epochs 12 --pair-steps 256 --hours 4
```

实时状态在 `work/temporal_continuation_20261126/LIVE_STATUS.json`，各组 `history.json` 为轮次真实指标，`SMOKE.json` 是实际 GPU 梯度检查而非准确率证据。已存在协议时拒绝重启覆盖。失败状态保留 traceback，不自动将 last 当作 best。
