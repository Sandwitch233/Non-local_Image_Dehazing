"""步骤 3（前半）：置信度 data_term_weight（REPORT 4.7.5 节）。

按作业要求使用作者 MATLAB 代码中的 data_term_weight，原封不动地转写为 Python。
来源：https://github.com/danaberman/non-local-dehazing  non_local_dehazing.m 第 89-100 行：

    bin_count       = accumarray(ind,1,[n_points,1]);
    bin_count_map   = reshape(bin_count(ind),h,w);
    bin_eval_fun    = @(x) min(1, x/50);
    K_std = accumarray(ind,radius(:),[n_points,1],@std);
    radius_std = reshape( K_std(ind), h, w);
    radius_eval_fun = @(r) min(1, 3*max(0.001, r-0.1));
    radius_reliability = radius_eval_fun(radius_std./max(radius_std(:)));
    data_term_weight   = bin_eval_fun(bin_count_map).*radius_reliability;
"""

import numpy as np


def bin_eval_fun(count: np.ndarray, bin_min_count: int = 50) -> np.ndarray:
    """像素数可靠度 f_bin(n) = min(1, n / bin_min_count)（作者代码 bin_eval_fun）。"""
    return np.minimum(1.0, np.asarray(count, dtype=np.float64) / bin_min_count)


def radius_eval_fun(rho: np.ndarray) -> np.ndarray:
    """半径分散度可靠度 f_r(ρ) = min(1, 3 · max(0.001, ρ - 0.1))（作者代码 radius_eval_fun）。

    ρ 为 NaN 时按 MATLAB 的 max 行为处理：max(0.001, NaN) 忽略 NaN 返回 0.001，结果为 0.003。
    """
    # np.fmax 与 MATLAB 的 max 一样忽略 NaN（np.maximum 会传播 NaN）
    return np.minimum(1.0, 3.0 * np.fmax(0.001, np.asarray(rho, dtype=np.float64) - 0.1))


def data_term_weight(
    ind: np.ndarray, radius: np.ndarray, n_points: int = 1000, bin_min_count: int = 50
) -> np.ndarray:
    """计算每个像素的置信度 w(x) = f_bin(n_k) · f_r(ρ_k)。

    - f_bin(n) = min(1, n / bin_min_count)，n_k 为所在 haze-line 的像素数；
    - s_k 为所在 haze-line 上半径 r 的样本标准差（除以 n-1；只有 1 个像素时为 0）；
    - ρ_k = s_k / 全图最大的 s；
    - f_r(ρ) = min(1, 3 · max(0.001, ρ - 0.1))。

    参数：
        ind:    (N,) int，haze-line 编号，取值 0..n_points-1
        radius: (N,) float，每个像素的 r（由 gamma 校正后的图像计算）
    返回：
        (N,) float，每个像素的置信度
    转写注意事项见 REPORT 4.7.5 (4)：下标从 0 开始、std 用 ddof=1、单元素组 std 为 0、
    全图最大 std 为 0 时的除零保护。
    """
    ind = np.asarray(ind)
    radius = np.asarray(radius, dtype=np.float64)
    if ind.shape != radius.shape:
        raise ValueError(f"ind 与 radius 形状不一致：{ind.shape} vs {radius.shape}")
    i_flat = ind.ravel().astype(np.int64)
    r_flat = radius.ravel()
    if i_flat.size and (i_flat.min() < 0 or i_flat.max() >= n_points):
        raise ValueError(f"haze-line 编号应在 0..{n_points - 1} 之间")

    # bin_count = accumarray(ind, 1, [n_points, 1])：每条线的像素数
    bin_count = np.bincount(i_flat, minlength=n_points)
    # bin_count_map = reshape(bin_count(ind), h, w)：每个像素所在线的像素数
    bin_count_map = bin_count[i_flat]

    # K_std = accumarray(ind, radius, [n_points, 1], @std)：每条线上 r 的样本标准差
    # 先求每组均值，再求偏差平方和除以 n-1（不用 E[r²]-E[r]² 的写法，避免数值误差）
    n = bin_count.astype(np.float64)
    mean = np.bincount(i_flat, weights=r_flat, minlength=n_points) / np.maximum(n, 1.0)
    dev2 = (r_flat - mean[i_flat]) ** 2
    var = np.bincount(i_flat, weights=dev2, minlength=n_points) / np.maximum(n - 1.0, 1.0)
    # MATLAB：单个元素的 std 为 0；空组 accumarray 填 0（不会被任何像素索引到）
    K_std = np.where(bin_count > 1, np.sqrt(var), 0.0)
    # radius_std = reshape(K_std(ind), h, w)
    radius_std = K_std[i_flat]

    # radius_reliability = radius_eval_fun(radius_std ./ max(radius_std(:)))
    max_std = radius_std.max() if radius_std.size else 0.0
    if max_std > 0:
        rho = radius_std / max_std
    else:
        # 除零保护：全图所有线的 std 都为 0 时，MATLAB 得到 0/0 = NaN，
        # 再经 max(0.001, NaN) = 0.001 得到可靠度 0.003。这里直接给出相同结果，避免产生 NaN
        rho = np.full_like(radius_std, np.nan)
    radius_reliability = radius_eval_fun(rho)

    # data_term_weight = bin_eval_fun(bin_count_map) .* radius_reliability
    weight = bin_eval_fun(bin_count_map, bin_min_count) * radius_reliability
    return weight.reshape(radius.shape)
