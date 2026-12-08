"""Non-Local Image Dehazing 的 Python 实现（媒体计算课程大作业 第 13 题）。

参考论文：Berman, Treibitz, Avidan, "Non-Local Image Dehazing", CVPR 2016。
算法说明和各步骤的公式见 report/REPORT.md。

模块与流程步骤的对应关系：

    步骤 1  preprocess.py      输入预处理（读图、可选加噪声、gamma 校正）+ RGB 坐标平移
    步骤 2  sphere.py          球面采样点（Fibonacci 格点 / 备用 TR1000.txt）
            haze_lines.py      建 KD-Tree 分类、初始透射率、截断（[trans_min, 1] 与下界 t_LB）
    步骤 3  confidence.py      置信度 data_term_weight（转写自作者 MATLAB 代码）
            regularization.py  构造 W 与 L，求解正则化后的透射率
    步骤 4  dehaze.py          去雾（式 16）与对比度拉伸
            metrics.py         误差指标与天空掩膜
            pipeline.py        把以上步骤串成完整流程
"""
