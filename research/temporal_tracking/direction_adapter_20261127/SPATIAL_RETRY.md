# 空间适配器补训与精度修复

旧v1线性组完成6轮768次更新，完整验证未超过原候选；空间组在真实GPU初检失败，未进入正式训练。旧代码与日志保留。

按diagnosing-bugs流程执行`reproduce_smoke.py`，同种子、同SN7真实窗口、同AdamW首次更新稳定复现原断言。末层参数变化约1e-4，262143个残差元素非零，最大残差0.001968，但幅值最高66的原方向logit为FP16，相加后残差被舍入。并非参数没有更新。首次更新只有末层改变符合零初始化输出层的梯度传播，不用作前层失效证据。

独立包装入口`spatial_retry.py`只将new/dem残差融合改为FP32，特征计算继续AMP，受保护CD/stable/presence输出仍保持原精度。相同真实GPU复现加`--fixed`后通过，参数改变量与残差规模不变，方向输出可观察到变化。7项回归与梯度安全测试通过，回归测试在完整模型调用层覆盖大幅值半精度logit的小残差保留及受保护输出不变。

补训目录`work/temporal_direction_spatial_retry_20261127_v1`。仅补空间组，原父权重、数据采样、损失、预算、0.5阈值及选模门槛保留。修复了融合数值协议，因此不把旧FP16线性组与本轮视为完全同数值条件的架构消融。未超过候选则保留epoch0。原始数据、城市冻结模型不覆盖；未读取Test。异常复现文件属于保留的诊断证据。

```powershell
$env:PYTHONPATH='src'
& C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe research/temporal_tracking/direction_adapter_20261127/reproduce_smoke.py --fixed
& C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe research/temporal_tracking/direction_adapter_20261127/spatial_retry.py
```
