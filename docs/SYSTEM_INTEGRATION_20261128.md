> 历史实验/继承记录。当前模块选择和运行方式以 [SYSTEM_PRODUCTION.md](SYSTEM_PRODUCTION.md) 为准；本文的旧启动命令不适用于新批次。

# 本轮整体集成与收尾

后续专项：用户于收尾后继续要求解决stable与微小拆除，接续结果以[2026-11-29更新](STABLE_TINY_UPDATE_20261129.md)为准。本文的“完成”限于11月28日批次。

状态：本轮训练、终点复算、后端集成验证、候选归档和 Git 发布完成。本轮不再追加训练。有效修复接入原系统，SCanNet 保留可调用候选，原正式权重不替换。发布完成不代表尚未解决的stable和微小拆除问题已取得突破。

## 整体处理链

原始影像与实际日期 → 格网及重叠区质量检查 → 建筑识别、外立面风险与实例轮廓 → 相邻实际观测的变化候选 → 身份、可观测性与事件证据核查 → 城市成果与审阅回执。

三个模块分别保留配置、权重和证据：建筑识别模块沿用继承基线；几何模块增加重叠区诊断；时序模块保留已有正式路由，对新算法按适用任务登记。局部验证提升不覆盖其他模块，也不替代跨城市验收。

| 部分 | 本轮接入内容 | 当前验证与限制 |
|---|---|---|
| 数据监督 | SECOND 的非零语义为变化区类别；未变化语义未知，不训练为背景类；同类变化仍保留二值变化标签 | 适配器与监督测试已通过；原始 GT 不改写 |
| 几何质量 | 区分整体偏移、局部变形候选、匀色与羽化；记录位移向量和坐标单位 | 重叠区诊断测试通过；纹理匹配不是独立地面控制，不自动变换影像 |
| 时序建模 | 完整 SCanNet 及标签兼容的一致性约束，固定训练划分和可恢复状态 | 两组10000步独立复算通过；一致性未获整体收益，不默认启用 |
| 推理与路由 | 网络类型、输入归一化、类别定义、权重哈希绑定 | 专用后端及入口已接入，统一注册表可查询；两组各1200窗口计数完全复现 |
| 稳定状态与身份 | 保留实际日期、可观测性、身份冲突和未知状态 | SECOND 未变化区缺少完整建筑语义，不能据此宣布 stable 或微小拆除已解决 |
| 发布 | 整体报告、配置、源代码、测试和权重索引同步 Git | F盘归档与哈希核验完成，源码提交已推送并核对远端；不提交原始数据和检查点 |

## 已核验结果

7000步相同预算：普通组新建/拆除 F1 为68.3274%/40.6767%，一致性组70.3103%/50.4476%；两组均重新加载权重完整复算一致。误报减少同时伴随漏报增加，不能单凭一项 F1 晋升。

固定10000步的最终对照如下，两组独立重载复算一致，新后端各1200窗口的TP/FP/FN/TN也逐项一致。

| 任务 | 普通组 F1 | 一致性组 F1 | 一致性减普通组 |
|---|---:|---:|---:|
| 新建 | 74.1426% | 74.5997% | +0.4571个百分点 |
| 拆除 | 55.1810% | 50.7684% | -4.4126个百分点 |

一致性组拆除召回率下降12.6009个百分点，漏检增加180,852像素，误报减少256,029像素。早期收益没有稳定保持，故一致性系数不设为默认。历史系统参考77.3755%/59.4558%具有不同训练历史，仅作系统参照；两组均未在两类事件上超过该参照。以上均为重复使用的内部开发验证，不是独立测试。stable和微小拆除问题仍未解决，不宣称整体识别精度突破。

9000步曾在验证阶段发生主机内存分配失败。保留失败记录，从完整模型、优化器及随机状态恢复，未修改训练协议；中断的9000步完整验证已补齐。最终对照包含恢复后的10000步，不把旧状态文件当成仍在训练的证据。

可追溯结果：[终点指标](validation/temporal_closeout_20261128/RESULTS.json)、[后端完整验证](validation/temporal_closeout_20261128/INTEGRATION_AUDIT.json)、[选择决定](validation/temporal_closeout_20261128/SELECTION_REVIEW.json)、[归档回执](validation/temporal_closeout_20261128/PACKAGE.json)。

源码发布提交 `7e8b1e9c99bf37ec63c87f0a3c1f936edc8ce8f4` 已推送至 `origin/main`，并通过 `git ls-remote` 核对一致。最终收尾状态作为后续文档提交保留。真实归档权重的命令行烟测已通过，使用合成影像和合成日期验证文件流程，不作为识别精度证据，见[入口回执](validation/temporal_closeout_20261128/CLI_SMOKE.json)；代码测试汇总见[测试回执](validation/temporal_closeout_20261128/TESTS.json)。

2026-11-28 首批集成回归：`test_second_change_only_supervision.py`、`test_overlap_quality.py`、`test_change_adapters_v050.py`、`test_temporal_inference_contract.py` 合计13项通过。使用 rsbuilding-win Python，项目本地临时目录，不占用训练 GPU。此结果不证明新权重已接入。

## 收尾验收清单

整体代码回归已完成：59项通过，另1项被默认标记排除的模型前向烟测单独执行通过，共60项。回执为 `work/closeout_regression_20261128.xml` 和 `work/closeout_model_smoke_20261128.xml`。这些代码检查与真实检查点完整验证分开记录。

### 新后端调用

`src/urban_monitor/change/models/scannet_adapter.py` 实现专用后端；`src/urban_monitor/change/scannet_inference.py` 提供调用入口。以独立 JSON 配置绑定 `architecture=scannet_second_256`、`status=research_candidate`、`source_root`、`source_receipt`、`dependency_path`、`checkpoint` 和 `checkpoint_sha256`。相对路径以配置文件目录为基准。已登记[普通组配置](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/configs/temporal/scannet_control_20261128.json)和[一致性组配置](https://github.com/ljz060707-lang/Urban-Renewal-Monitoring-Platform/blob/968aafccd44129ce3dd068c294dbd87cfa93e205/configs/temporal/scannet_consistent_20261128.json)，通过 `python run.py model-list` 查询，均为 `validation_candidate`，不自动替代原路由。

权重及固定第三方源码位于 `F:/亚米遥感系统/05_训练记录与模型/按模块管理/时序检测/SCanNet_SECOND_20261128`。新机器需准备这些本地依赖并调整配置路径；另需 PyTorch、torchvision、timm 0.6.13、einops，以及本地固定 ResNet34 初始化。程序禁止隐式下载，不把本机存在等同于新机器已安装。

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m urban_monitor.change.scannet_inference --config <候选配置.json> --t1 <前期影像.tif> --t2 <后期影像.tif> --date1 <实际日期> --date2 <实际日期> --output <新输出目录> --device cuda
```

要求同格网、同尺寸、RGB uint8，GeoTIFF须带CRS；不隐式配准、重采样或拉伸色彩。每次接受不超过16,777,216像素的AOI，256像素分块，边缘补零。输出NPZ以及有地理参考时的多波段GeoTIFF，波段依次为变化、新建、拆除、前期语义、后期语义，255为无效。JSON回执保留输入、权重、配置与产物哈希。该入口不输出stable建筑或物理身份，不把无变化直接解释为持续建筑。原整体应用入口仍按既有路由运行。

- [x] 两组10000步完成，重新加载权重复算，核对协议与样本顺序。
- [x] 根据完整任务指标确定保留、候选或拒绝状态，形成唯一权重索引及回退记录。
- [x] 完成整体入口绑定，检查模型结构、预处理、日期、格网、无效像素和输出语义。
- [x] 执行相关集成回归，记录真实推理证据与尚未验证范围。
- [x] 更新模块状态、总体说明、使用方法及完整结果报告。
- [x] 审核本轮变更与文件体积，提交并推送 origin，核对远端提交。

训练证据位于 `work/temporal_scannet_consistency_duration_20261128_v1`。历史限时报告 `TEMPORAL_FINAL_20261128.md` 仅描述此前09:00批次；不得把该批次的“已收尾”解释为本轮整体集成完成。
