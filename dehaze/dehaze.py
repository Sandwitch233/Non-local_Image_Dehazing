"""步骤 4（前半）：去雾与对比度拉伸（式 16，REPORT 4.8 节）。"""

from typing import Tuple

import numpy as np


def recover_radiance(
    img: np.ndarray, t_hat: np.ndarray, A: np.ndarray, leave_haze: float, trans_min: float
) -> np.ndarray:
    """由透射率反解无雾图像（式 16，照搬作者代码）：

        J = [I - (1 - leave_haze · t̂) · A] / max(t̂, trans_min)

    然后截断到 [0, 1]。

    参数：
        img:   (H, W, 3)，已做 gamma 校正的有雾图像
        t_hat: (H, W)，正则化后的透射率
        A:     (3,)，大气光
    返回：
        (H, W, 3)，去雾结果（尚未做逆 gamma 和对比度拉伸）
    """
    raise NotImplementedError


def inverse_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    """逆 gamma 校正：img ** (1 / gamma)。"""
    raise NotImplementedError


def stretchlim(img: np.ndarray, percent: Tuple[float, float]) -> np.ndarray:
    """复现 MATLAB stretchlim：对每个通道用 256 级直方图求累计分布，
    返回 (2, 3) 数组，第 0 行为下限、第 1 行为上限。细节需对照 MATLAB 文档核对。"""
    raise NotImplementedError


def adjust(img: np.ndarray, percent: Tuple[float, float] = (0.005, 0.995)) -> np.ndarray:
    """对比度拉伸，转写自作者 adjust.m（REPORT 4.8）：

        1. 三通道统一线性归一化到 [0, 1]；
        2. stretchlim 求每个通道的下限 ℓ_c 和上限 h_c；
        3. 修正上下限以避免白平衡大幅改变：
               h_c ← max(h_c, 0.2)
               h_c ← 0.2 h_c + 0.8 max(h_c, mean(h))
               ℓ_c ← 0.2 ℓ_c + 0.8 min(ℓ_c, mean(ℓ))
        4. 逐通道线性映射并截断（MATLAB imadjust，gamma = 1）：
               J_c ← clip((J_c - ℓ_c) / (h_c - ℓ_c), 0, 1)
    """
    raise NotImplementedError
