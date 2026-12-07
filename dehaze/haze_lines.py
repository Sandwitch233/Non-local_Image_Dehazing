"""步骤 2（后半）：KD-Tree 分类、初始透射率与截断（REPORT 4.4–4.6 节）。"""

import numpy as np
from scipy.spatial import KDTree


def assign_haze_lines(directions: np.ndarray, sphere_points: np.ndarray) -> np.ndarray:
    """用 KD-Tree 把每个像素分到最近的球面采样点，即所属 haze-line。

    参数：
        directions:    (N, 3)，每个像素的单位方向向量（N = H*W，按行展开）
        sphere_points: (n_points, 3)，球面采样点
    返回：
        ind: (N,) int，haze-line 编号，取值 0..n_points-1（注意：MATLAB 从 1 开始）
    实现：scipy.spatial.KDTree(sphere_points).query(directions)。
    """
    directions = np.asarray(directions, dtype=np.float64)
    sphere_points = np.asarray(sphere_points, dtype=np.float64)
    if directions.ndim != 2 or directions.shape[1] != 3:
        raise ValueError(f"directions 形状应为 (N, 3)，实际为 {directions.shape}")
    if sphere_points.ndim != 2 or sphere_points.shape[1] != 3:
        raise ValueError(f"sphere_points 形状应为 (n_points, 3)，实际为 {sphere_points.shape}")
    # 建树只用球面采样点（与图像无关），再用每个像素的方向查询最近的采样点
    _, ind = KDTree(sphere_points).query(directions, k=1)
    return np.asarray(ind, dtype=np.int64)


def estimate_initial_transmission(
    radius: np.ndarray, ind: np.ndarray, n_points: int
) -> np.ndarray:
    """估计初始透射率（式 11、12）。

    对每条 haze-line 取最大半径 r̂_max（假设离 A 最远的像素无雾），
    再令 t̃(x) = r(x) / r̂_max(x)。需要遍历两遍：先全部分组，再统计每组最大值。

    参数：
        radius: (N,)，每个像素的 r
        ind:    (N,)，每个像素的 haze-line 编号
    返回：
        t_tilde: (N,)，初始透射率（未截断）
    """
    radius = np.asarray(radius, dtype=np.float64)
    ind = np.asarray(ind)
    if radius.shape != ind.shape:
        raise ValueError(f"radius 与 ind 形状不一致：{radius.shape} vs {ind.shape}")
    r_flat = radius.ravel()
    i_flat = ind.ravel()

    # 第一遍：每条 haze-line 上的最大半径 r̂_max（对应作者代码 accumarray(ind, radius, [], @max)）
    # 空的 haze-line 保持 0，不会被任何像素索引到
    r_max = np.zeros(n_points, dtype=np.float64)
    np.maximum.at(r_max, i_flat, r_flat)

    # 第二遍：每个像素除以自己所在线的 r̂_max
    r_max_per_pixel = r_max[i_flat]
    t_tilde = np.zeros_like(r_flat)
    positive = r_max_per_pixel > 0
    t_tilde[positive] = r_flat[positive] / r_max_per_pixel[positive]
    # r̂_max == 0（整条线的像素颜色都等于 A）时 0/0 无定义：本项目取 t̃ = 0（全是雾），
    # 之后会被截断到 trans_min
    return t_tilde.reshape(radius.shape)


def transmission_lower_bound(img: np.ndarray, A: np.ndarray) -> np.ndarray:
    """由 J ≥ 0 推出的透射率下界（式 13）：t_LB = 1 - min_c (I_c / A_c)。

    参数：
        img: (H, W, 3)，已做 gamma 校正的有雾图像
        A:   (3,)，大气光（各分量必须 > 0）
    返回：
        t_lb: (H, W)
    """
    img = np.asarray(img, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64).reshape(-1)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    if A.shape != (3,):
        raise ValueError(f"大气光 A 应为 3 个数，实际为 {A.shape}")
    if np.any(A <= 0):
        raise ValueError(f"大气光 A 的各分量必须 > 0（作分母），实际为 {A}")
    # 每个通道的比值 I_c / A_c，取三个通道中最小的那个
    return 1.0 - np.min(img / A, axis=2)


def clip_transmission(
    t_tilde: np.ndarray, t_lb: np.ndarray, trans_min: float
) -> np.ndarray:
    """截断初始透射率（作者代码 + 式 14）：

        1. 先限制到 [trans_min, 1]（作者代码，trans_min = 0.1）；
        2. 再与下界取最大值：t̃_LB = max(t̃, t_LB)。

    参数与返回均为 (H, W)。
    """
    t_tilde = np.asarray(t_tilde, dtype=np.float64)
    t_lb = np.asarray(t_lb, dtype=np.float64)
    if t_tilde.shape != t_lb.shape:
        raise ValueError(f"t_tilde 与 t_lb 形状不一致：{t_tilde.shape} vs {t_lb.shape}")
    clipped = np.clip(t_tilde, trans_min, 1.0)
    return np.maximum(clipped, t_lb)
