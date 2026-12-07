"""步骤 3（后半）：构造 W 与 L，完成空间正则化（式 15，REPORT 4.7.6 节）。

求解 (W + λL) t̂ = W t̃_LB。照搬作者 wls_optimization.m 的工程处理：
- 平滑权重用有雾图的灰度差：λ / ((g(x) - g(y))² + eps)，g 由未做 gamma 校正的原图计算；
- 置信度先做 min-max 归一化到 [0, 1]；
- 顶行边界条件：第一行置信度 < 0.6 的像素，置信度改为 0.8，t̃_LB 改为所在列的最小值；
- 每对相邻像素在 L 中只算一次。

像素编号约定：按行展开，第 r 行第 c 列的像素编号 i = r * W + c。
"""

from typing import Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """与 MATLAB rgb2gray 一致：g = 0.2989 R + 0.5870 G + 0.1140 B。返回 (H, W)。"""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    return img @ np.array([0.2989, 0.5870, 0.1140])


def normalize_weight(weight: np.ndarray) -> np.ndarray:
    """min-max 归一化：(w - min) / (max + 1e-5)，与作者代码一致。输入输出均为 (H, W)。"""
    # 作者代码：
    #   data_weight = data_weight - min(data_weight(:));
    #   data_weight = data_weight ./ (max(data_weight(:)) + 1e-5);
    # 即公式中的 max 是减去最小值之后的最大值
    w = np.asarray(weight, dtype=np.float64)
    w = w - w.min()
    return w / (w.max() + 1e-5)


def apply_top_row_boundary(
    t_lb: np.ndarray, weight: np.ndarray, threshold: float, value: float
) -> Tuple[np.ndarray, np.ndarray]:
    """顶行边界条件（作者代码）：第一行中 weight < threshold 的像素，
    weight 改为 value，t_lb 改为该列 t_lb 的最小值。

    返回修改后的 (t_lb, weight) 副本，输入不变。
    """
    t_lb = np.array(t_lb, dtype=np.float64, copy=True)
    weight = np.array(weight, dtype=np.float64, copy=True)
    if t_lb.shape != weight.shape or t_lb.ndim != 2:
        raise ValueError(f"t_lb 与 weight 应为相同形状的 (H, W)：{t_lb.shape} vs {weight.shape}")
    # 作者代码：
    #   reliability_mask = data_weight(1,:) < 0.6;
    #   min_tm_row = min(in);                      % 每一列的最小值
    #   in(1,reliability_mask) = min_tm_row(reliability_mask);
    #   data_weight(1,reliability_mask) = 0.8;
    mask = weight[0, :] < threshold
    col_min = t_lb.min(axis=0)  # 修改前的列最小值
    t_lb[0, mask] = col_min[mask]
    weight[0, mask] = value
    return t_lb, weight


def build_data_matrix(weight: np.ndarray) -> sp.csr_array:
    """构造 W：N×N 稀疏对角矩阵，对角元为每个像素的置信度（按行展开）。"""
    w = np.asarray(weight, dtype=np.float64).ravel()  # ravel 默认按行展开
    return sp.diags_array(w, offsets=0).tocsr()


def build_laplacian(guidance: np.ndarray, lambda_: float, eps: float) -> sp.csr_array:
    """构造 λL：N×N 稀疏的图拉普拉斯矩阵（已乘 λ）。

    参数：
        guidance: (H, W)，灰度图
    对每对上下或左右相邻的像素 (i, j)：
        s_ij = λ / ((g_i - g_j)² + eps)
        L_ij = L_ji = -s_ij，L_ii = Σ_j s_ij
    性质：对称、每行之和为 0、每行最多 5 个非零元。
    """
    g = np.asarray(guidance, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"引导图形状应为 (H, W)，实际为 {g.shape}")
    H, W = g.shape
    N = H * W
    idx = np.arange(N).reshape(H, W)

    # 左右相邻：(r, c) 与 (r, c+1)，每对只算一次
    i_h, j_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    s_h = lambda_ / ((g[:, :-1] - g[:, 1:]).ravel() ** 2 + eps)
    # 上下相邻：(r, c) 与 (r+1, c)
    i_v, j_v = idx[:-1, :].ravel(), idx[1:, :].ravel()
    s_v = lambda_ / ((g[:-1, :] - g[1:, :]).ravel() ** 2 + eps)

    i = np.concatenate([i_h, i_v])
    j = np.concatenate([j_h, j_v])
    s = np.concatenate([s_h, s_v])

    # 非对角元：L_ij = L_ji = -s_ij
    rows = np.concatenate([i, j])
    cols = np.concatenate([j, i])
    vals = np.concatenate([-s, -s])
    # 对角元：L_ii = 与 i 相连的所有 s 之和
    diag = np.bincount(i, weights=s, minlength=N) + np.bincount(j, weights=s, minlength=N)

    off = sp.coo_array((vals, (rows, cols)), shape=(N, N))
    return (off + sp.diags_array(diag, offsets=0)).tocsr()


def regularize_transmission(
    t_lb: np.ndarray,
    weight: np.ndarray,
    img: np.ndarray,
    lambda_: float,
    eps: float,
    top_row_threshold: float,
    top_row_value: float,
) -> np.ndarray:
    """完整的正则化步骤（对应作者 wls_optimization.m）。

    参数：
        t_lb:   (H, W)，截断后的初始透射率 t̃_LB
        weight: (H, W)，data_term_weight
        img:    (H, W, 3)，原始有雾图（未做 gamma 校正），用于计算灰度引导图
    返回：
        t_hat: (H, W)，正则化后的透射率
    流程：归一化置信度 → 顶行边界条件 → 构造 W 和 λL → 解 (W + λL) t̂ = W t̃_LB
         （scipy.sparse.linalg.spsolve）→ 排回 (H, W)。
    """
    t_lb = np.asarray(t_lb, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    img = np.asarray(img, dtype=np.float64)
    if t_lb.shape != weight.shape or t_lb.shape != img.shape[:2]:
        raise ValueError(
            f"形状不一致：t_lb {t_lb.shape}，weight {weight.shape}，img {img.shape}"
        )
    H, W = t_lb.shape

    w = normalize_weight(weight)
    t_in, w = apply_top_row_boundary(t_lb, w, top_row_threshold, top_row_value)

    guidance = rgb_to_gray(img)
    A = build_data_matrix(w) + build_laplacian(guidance, lambda_, eps)
    b = w.ravel() * t_in.ravel()

    t_hat = spsolve(A.tocsc(), b)
    return np.asarray(t_hat, dtype=np.float64).reshape(H, W)
