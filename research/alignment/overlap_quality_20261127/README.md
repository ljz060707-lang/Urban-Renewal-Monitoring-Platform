# 重叠区几何质量复核

依据用户提供的接边文章及ArcGIS官方seamline机制，将辐射、几何、显示接边分别记录。`alignment.overlap_quality`接受对应点，报告位移中位数、残差P90、逐点箭头、地面与屋顶分组差异及实际日期状态。输入缺少稳定地面语义或独立控制点时，只形成纹理代理线索；不自动纠正、不接受为独立精度，不确认新建拆除。

新输出已接入现有SIFT `match_tile_pair`，保留原status接口，新增`overlap_quality`与分析图尺寸；修正匹配图固定按256像素缩放的问题。大图缩小后所有残差明确为分析像素，不冒充原生分辨率米制误差。已有旧产出不改写。

可配置阈值仅为项目复核参数，不能把文章引用的2像元条款套用到本项目。像素匹配异常可能来自误匹配、真实变化、局部变形或视差，不自动诊断为高差模型错误。只有明确人工核验的stable_ground与roof分组才报告二者相对偏移，仍不替代独立控制验收。原始影像/几何、候选处理几何、显示图分开溯源。

```powershell
$env:PYTHONPATH='src'
& C:/Users/ljz52/.conda/envs/rsbuilding-win/python.exe research/alignment/overlap_quality_20261127/run.py --reference INPUT_A --moving INPUT_B --pair-kind same_epoch_overlap --output NEW_OUTPUT_DIRECTORY
```

来源：
- https://pro.arcgis.com/en/pro-app/3.6/help/data/imagery/mosaic-dataset-seamlines-pro-.htm
- https://www.mee.gov.cn/xxgk2018/xxgk/xxgk06/202102/W020210226654187567385.pdf

后者正文含待定标准编号和日期，仅作为技术参考，不宣称其为现行验收依据。羽化和接边优化不构成几何纠正，未把源影像重采样或用于自动补齐无数据。
