# 双时相交错扫描融合

本实现借鉴 ChangeMamba 的前后期交错排列，在现有孪生 ResNet34 U-Net 的 1/8、1/16、1/32 特征层加入水平和垂直双向门控递推。每个方向独立从零状态开始，扫描结果通过零初始化的输出投影加回原有融合特征。递推使用纯 PyTorch 的并行前缀计算，支持反向传播。状态为每通道一个标量，属于轻量状态空间实验。

在现有训练配置的 model 段增加 temporal_fusion: interleaved_scan 即可通过 build_change_model、训练及推理入口使用。对照组采用 temporal_fusion: difference。两组应使用同一份数据清单、初始检查点、训练步数和评估阈值。现有初始化训练入口允许从旧模型参数加载新增分支；恢复中断训练则使用包含全部分支的同结构检查点。

对照训练先使用已经封存的 SECOND 开发划分，评价任意变化、建筑转入、建筑转出及稳定区域误报。西安应用另外评价逐栋事件，未知观测保留其状态。应在相同有效覆盖内计算指标，并按影像块比较配对差。

verify_second.py 使用真实 SECOND 的指定影像对完成三步优化器更新，检查六个输出形状和扫描分支梯度。它从随机初始化开始，输出作为训练可执行性记录。模型精度需要完整训练和独立评价。

回归测试同时比较并行递推与逐步递推的数值和梯度，检查旧权重加载后的输出相等、奇数尺寸输入、两步更新后的梯度，以及新检查点重载一致性。

2026-11-25 本地验证通过 4 项测试。真实 SECOND 检查停留在 F 盘 T1/00003.png 的读取阶段，尚无真实样本训练或精度结果。后续可通过 verify_second.py 的 --data 和 --output 参数重新执行。

参考作者实现的交错排列方式及版本 9ce9cec13f9ea14bc0ad91f071577ec9b3a97983。[ChangeMamba 特征融合](https://github.com/ChenHongruixuan/ChangeMamba/blob/9ce9cec13f9ea14bc0ad91f071577ec9b3a97983/changedetection/models/decoder_factory.py)
