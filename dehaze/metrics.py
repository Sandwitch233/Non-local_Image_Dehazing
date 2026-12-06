"""步骤 4（后半）：误差指标与天空掩膜（REPORT 6.3 节，噪声实验方式 A）。

方式 A：以无噪声运行的结果 t̂₀、Ĵ₀ 作为参考，衡量加噪后结果的稳定性。
"""

from typing import Optional

import numpy as np


def sky_mask(t_hat_ref: np.ndarray, tau: float) -> np.ndarray:
    """由无噪声结果计算天空掩膜：sky = {x | t̂₀(x) < τ}。返回 (H, W) bool，True 表示天空。

    τ 暂未确定，需先看 t̂₀ 的直方图（REPORT 第 8 节待定项）。
    """
    raise NotImplementedError


def l1_error(est: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """平均绝对误差。est、ref 形状相同，(H, W) 或 (H, W, 3)。

    mask 为 (H, W) bool，True 表示参与统计的像素（如非天空区域）；None 表示全图。
    对 (H, W, 3) 输入，在掩膜内的像素和三个通道上一起求平均。
    """
    raise NotImplementedError


def psnr(est: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """峰值信噪比（取值范围 [0, 1]，峰值为 1），单位 dB。"""
    raise NotImplementedError
