"""步骤 2（后半）：KD-Tree 分类、初始透射率与截断（REPORT 4.4–4.6 节）。"""

import numpy as np


def assign_haze_lines(directions: np.ndarray, sphere_points: np.ndarray) -> np.ndarray:
    """用 KD-Tree 把每个像素分到最近的球面采样点，即所属 haze-line。

    参数：
        directions:    (N, 3)，每个像素的单位方向向量（N = H*W，按行展开）
        sphere_points: (n_points, 3)，球面采样点
    返回：
        ind: (N,) int，haze-line 编号，取值 0..n_points-1（注意：MATLAB 从 1 开始）
    实现：scipy.spatial.cKDTree(sphere_points).query(directions)。
    """
    raise NotImplementedError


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
    raise NotImplementedError


def transmission_lower_bound(img: np.ndarray, A: np.ndarray) -> np.ndarray:
    """由 J ≥ 0 推出的透射率下界（式 13）：t_LB = 1 - min_c (I_c / A_c)。

    参数：
        img: (H, W, 3)，已做 gamma 校正的有雾图像
        A:   (3,)，大气光（各分量必须 > 0）
    返回：
        t_lb: (H, W)
    """
    raise NotImplementedError


def clip_transmission(
    t_tilde: np.ndarray, t_lb: np.ndarray, trans_min: float
) -> np.ndarray:
    """截断初始透射率（作者代码 + 式 14）：

        1. 先限制到 [trans_min, 1]（作者代码，trans_min = 0.1）；
        2. 再与下界取最大值：t̃_LB = max(t̃, t_LB)。

    参数与返回均为 (H, W)。
    """
    raise NotImplementedError
