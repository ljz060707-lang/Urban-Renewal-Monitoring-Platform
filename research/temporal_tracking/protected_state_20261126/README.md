# 状态隔离与分阶段训练

上一轮事件平衡训练的两组均未通过内选，尤其S2Looking CD退化。此轮检验共享特征适配是否造成任务冲突：冻结整个base编码器、变化解码器和二值变化头，并在训练时将base固定为eval，防止BN或dropout改变冻结分支。状态分支SemanticFPN、presence、semantic和stable仍训练。

两个同预算组均从相同原父权重出发，采用与事件平衡轮相同的有效掩膜、事件窗口、随机种子和图像增强。每组6轮、每轮128个batch2，不是完整数据遍历。

- `isolated_state`：新建、拆除头全程冻结。
- `staged_anchored`：前256次成功更新只训练状态分支；之后只额外放开新建、拆除的1×1输出头。使用原始冻结头的输出作为教师，在方向标签有效区施加logit平方误差，权重2；不以教师输出当作GT。二值变化头始终冻结。

两组损失均为原监督损失加0.25平衡状态损失和教师约束。孤立组教师约束应为0。使用原事件平衡门槛和固定0.5阈值，允许保留epoch0，不降低验收条件。训练有效像素与来源暴露、指标和拒绝原因逐轮保存。真实GPU初检要求状态参数更新、二值变化logits逐元素完全相等、共享base没有梯度。

内部验证仅用于内选。没有新测试、独立城市验证、新初始化或新多期结构。SN7来源月份不等于确切拍摄日，其余方向仍按来源协议解释；原始影像、缓存与城市冻结模型只读。此入口不支持自动恢复；检查点保存优化器、AMP及RNG，手动恢复须还原update_count到已成功更新数并另立协议。

```powershell
$env:PYTHONPATH='src'
& C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe research/temporal_tracking/protected_state_20261126/train.py
```

实时目录：`work/temporal_protected_state_20261126_v1`。
