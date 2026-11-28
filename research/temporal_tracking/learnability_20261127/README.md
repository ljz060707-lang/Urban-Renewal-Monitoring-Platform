# 概率诊断与专项可学习性短训

落实 `docs/TEMPORAL_REASSESSMENT_20261127.md` 的第一阶段。入口 `run.py`，正式目录 `work/temporal_learnability_20261127_v1`；不是新的生产模型，也不自动启动长训。

## 固定协议

- 先用保留父模型统计 SECOND 内部验证哈希排序前 24 条记录、全部 SN7 内部验证窗口的方向概率直方图；按来源及 SN7 AOI 分组。2048 个 logit 区间近似 AP，同时记录固定 0.5 的精确计数及不同 FPR 下的描述性召回上包络，不选择部署阈值。
- SECOND、SN7 各选择 32 个 TRAIN 窗口，标签有效的新建/拆除各 8 个，SN7 再取 8 个 stable 和 8 个普通上下文，SECOND 再取 16 个普通上下文。独立记录 ID、裁剪坐标、缓存哈希。普通窗口不保证完全无事件；窗口尚未经过人工清晰度认证。
- 每来源对比新初始化 1×1 方向头，以及同一个新头加可训练的私有解码器。两组从同一父模型开始、方向头初始化相同；编码器始终冻结，原 student 整体不更新。方向解码器与旧任务隔离，CD、stable 和 presence 原模型没有被改变。
- 不做增强，不启用 dropout 或 BN 运行统计更新；每组 500 次、batch2、AdamW lr=3e-4、weight_decay=1e-4，按固定种子打乱循环遍历这 32 个窗口。两组样本顺序相同。
- 损失相同：方向 BCE+Dice、0.5 类别平衡 BCE、0.1 互斥。没有旧方向 logit 残差锚定；这是对可学习性的受控诊断，不与旧残差试验冒称单变量比较。
- 每 100 次更新及初始/结束，分别记录训练拟合和固定开发验证。SN7 使用全部内部 validation；SECOND 使用上述子集。验证 AP/PR 只作诊断；不读取 evaluation/Test/Holdout、不修改 GT 或有效掩膜、不晋升任何模型。
- AMP 非有限梯度使用同一 batch/RNG 的 FP32 回退。冻结参数在组末核对逐张量哈希。`last.pth` 保存可训练部分、父权重引用及哈希、优化器、scaler 和 RNG；该精简 checkpoint 不是完整部署模型。

## 已完成验证

6 项概率统计/残差精度测试通过。`work/temporal_learnability_smoke_20261127_v1` 完成四组各 2 次真实 GPU 更新，原 student 哈希完全不变；`UPDATE_PROOF.json` 确认方向头、可训练解码器实际更新。首次命令缺少 src 导入路径，在进入运行目录之前失败；新入口已自行设置 src 路径，随后测试和 GPU 初检通过。

## 命令

```powershell
& 'C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe' research/temporal_tracking/learnability_20261127/run.py --output work/temporal_learnability_20261127_v1
```

已有输出目录拒绝覆盖。正式后台进程 ID 在 `work/temporal_learnability_20261127_v1.pid`，stdout/stderr 是同名前缀日志。`STATUS.json`、各组 `history.json` 和 `report/训练进度.html` 为实际进度依据。

后续先比较训练集能否拟合与开发表现，再决定补做标签/对象人工审阅、训练内校准集、上游 GT 替代诊断或扩大训练。当前程序不包含这些全部后续步骤，不能把结束状态理解为总体算法优化完成。
