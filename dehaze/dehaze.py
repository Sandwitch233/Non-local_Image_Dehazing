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
    img = np.asarray(img, dtype=np.float64)
    t_hat = np.asarray(t_hat, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64).reshape(-1)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    if t_hat.shape != img.shape[:2]:
        raise ValueError(f"t_hat 形状应为 {img.shape[:2]}，实际为 {t_hat.shape}")
    if A.shape != (3,):
        raise ValueError(f"大气光 A 应为 3 个数，实际为 {A.shape}")

    t = t_hat[:, :, None]  # (H, W, 1)，广播到三个通道
    J = (img - (1.0 - leave_haze * t) * A) / np.maximum(t, trans_min)
    return np.clip(J, 0.0, 1.0)


def inverse_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    """逆 gamma 校正：img ** (1 / gamma)。"""
    if gamma <= 0:
        raise ValueError(f"gamma 必须为正数：{gamma}")
    img = np.asarray(img, dtype=np.float64)
    if gamma == 1:
        return img.copy()
    return img ** (1.0 / gamma)


def stretchlim(img: np.ndarray, percent: Tuple[float, float]) -> np.ndarray:
    """复现 MATLAB stretchlim：对每个通道用 256 级直方图求累计分布，
    返回 (2, 3) 数组，第 0 行为下限、第 1 行为上限。细节需对照 MATLAB 文档核对。"""
    # 按 MATLAB stretchlim 的行为（依据其文档与源码逻辑，待与 MATLAB 实测核对）：
    #   N = imhist(I(:,:,c), 256);  cdf = cumsum(N) / sum(N);
    #   ilow  = find(cdf >  tol_low,  1, 'first');
    #   ihigh = find(cdf >= tol_high, 1, 'first');
    #   若 ilow == ihigh，该通道返回 [0; 1]；否则返回 ([ilow; ihigh] - 1) / 255。
    # imhist 对 [0, 1] 的 double 图像按 floor(x * 255 + 0.5) 分到 0..255 号格子。
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    tol_low, tol_high = percent
    n_bins = 256
    limits = np.zeros((2, 3), dtype=np.float64)
    for c in range(3):
        x = np.clip(img[:, :, c].ravel(), 0.0, 1.0)
        bins = np.floor(x * (n_bins - 1) + 0.5).astype(np.int64)
        hist = np.bincount(bins, minlength=n_bins)
        cdf = np.cumsum(hist) / hist.sum()
        # 下标从 0 开始，所以直接除以 255，不需要 MATLAB 中的 -1
        i_low = int(np.argmax(cdf > tol_low))
        i_high = int(np.argmax(cdf >= tol_high))
        if i_low == i_high:
            limits[:, c] = (0.0, 1.0)
        else:
            limits[:, c] = (i_low / (n_bins - 1), i_high / (n_bins - 1))
    return limits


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
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")

    # 1. 三通道统一归一化（最小、最大值取自全部三个通道）
    out = img - img.min()
    peak = out.max()
    if peak > 0:
        out = out / peak
    # peak == 0（整张图为常数）时保持全 0，不做除法

    # 2. 每个通道的上下限
    lim = stretchlim(out, percent)
    low, high = lim[0].copy(), lim[1].copy()

    # 3. 修正上下限（按 docstring 的顺序：mean(h) 用的是 max(h, 0.2) 之后的 h）
    high = np.maximum(high, 0.2)
    high = 0.2 * high + 0.8 * np.maximum(high, high.mean())
    low = 0.2 * low + 0.8 * np.minimum(low, low.mean())

    # 4. 逐通道线性映射并截断；h == ℓ 时防止除以 0
    span = np.maximum(high - low, 1e-12)
    return np.clip((out - low) / span, 0.0, 1.0)
