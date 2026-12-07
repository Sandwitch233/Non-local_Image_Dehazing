"""步骤 4（后半）：误差指标与天空掩膜（REPORT 6.3 节，噪声实验方式 A）。

方式 A：以无噪声运行的结果 t̂₀、Ĵ₀ 作为参考，衡量加噪后结果的稳定性。
"""

from typing import Optional, Tuple, cast

import numpy as np
import numpy.typing as npt
from scipy import ndimage


def sky_mask(t_hat_ref: np.ndarray, tau: float, min_area: int = 0) -> np.ndarray:
    """由无噪声结果计算天空掩膜：sky = {x | t̂₀(x) < τ}。返回 (H, W) bool，True 表示天空。

    τ 暂未确定，需先看 t̂₀ 的直方图（REPORT 第 8 节待定项）。
    """
    # min_area（可选，REPORT 6.3）：面积小于 min_area 个像素的孤立区域被去掉，使掩膜更干净。
    # 天空中的小块非天空、非天空中的小块天空都会被去掉（按 4 邻域连通）。0 表示不处理。
    t = np.asarray(t_hat_ref, dtype=np.float64)
    if t.ndim != 2:
        raise ValueError(f"t_hat_ref 形状应为 (H, W)，实际为 {t.shape}")
    mask = t < tau
    if min_area > 0:
        mask = _remove_small_regions(mask, min_area)
        mask = ~_remove_small_regions(~mask, min_area)
    return mask


def _remove_small_regions(mask: np.ndarray, min_area: int) -> np.ndarray:
    """去掉 mask 中面积小于 min_area 的 True 连通区域（4 邻域）。"""
    # 不传 output 参数时 ndimage.label 返回 (整数标签数组, 区域个数)；
    # 类型存根同时声明了只返回 int 的情况，这里用 cast 指明实际的返回类型
    labels, n = cast(Tuple[npt.NDArray[np.intp], int], ndimage.label(mask))
    if n == 0:
        return mask.copy()
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False  # 标签 0 是背景
    return keep[labels]


def _masked_abs_or_sq(
    est: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray], square: bool
) -> np.ndarray:
    """取出掩膜内像素（所有通道）的 |est - ref| 或 (est - ref)²，展平成一维。"""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if est.shape != ref.shape:
        raise ValueError(f"est 与 ref 形状不一致：{est.shape} vs {ref.shape}")
    if est.ndim not in (2, 3):
        raise ValueError(f"输入形状应为 (H, W) 或 (H, W, 3)，实际为 {est.shape}")
    diff = est - ref
    diff = diff * diff if square else np.abs(diff)
    if mask is None:
        return diff.ravel()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != est.shape[:2]:
        raise ValueError(f"mask 形状应为 {est.shape[:2]}，实际为 {mask.shape}")
    if not mask.any():
        raise ValueError("mask 中没有任何参与统计的像素")
    # (H, W) 布尔下标作用于 (H, W, 3) 时得到 (K, 3)，再展平即在像素和通道上一起统计
    return diff[mask].ravel()


def l1_error(est: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """平均绝对误差。est、ref 形状相同，(H, W) 或 (H, W, 3)。

    mask 为 (H, W) bool，True 表示参与统计的像素（如非天空区域）；None 表示全图。
    对 (H, W, 3) 输入，在掩膜内的像素和三个通道上一起求平均。
    """
    return float(_masked_abs_or_sq(est, ref, mask, square=False).mean())


def psnr(est: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """峰值信噪比（取值范围 [0, 1]，峰值为 1），单位 dB。"""
    # PSNR = 10 · log10(1² / MSE)；两者完全相同时 MSE = 0，返回 inf
    mse = float(_masked_abs_or_sq(est, ref, mask, square=True).mean())
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))
