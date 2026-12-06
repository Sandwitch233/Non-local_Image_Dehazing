"""透射率估计与正则化相关的测试。

计划的测试用例（待实现）：
    1. transmission_lower_bound：红砖例子 I = (0.81, 0.69, 0.66)、A = (0.9, 0.9, 0.9) 时 t_LB ≈ 0.267（REPORT 4.6）；
    2. estimate_initial_transmission：一条线上 r = 0.5, 0.4, 0.25, 0.1 时 t̃ = 1.0, 0.8, 0.5, 0.2（REPORT 4.5）；
    3. build_laplacian：对称、每行之和为 0、2×2 图像与 REPORT 4.7.6 的矩阵一致；
    4. regularize_transmission：常数输入应得到常数输出。
"""
