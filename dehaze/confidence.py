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
    raise NotImplementedError
