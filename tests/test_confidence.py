"""data_term_weight 的单元测试（REPORT 4.7.5 验证计划）。

计划的测试用例（待实现）：
    1. 手算小例子：几条 haze-line、几个像素，逐项核对 f_bin、s_k、ρ_k、f_r；
    2. 边界情况：某条线只有 1 个像素（std 应为 0）、像素数恰为 50、ρ 落在 0.1 和 0.433 附近；
    3. 输出形状与输入相同，取值在 [0, 1]。
"""

import numpy as np
import pytest

from dehaze.confidence import bin_eval_fun, data_term_weight, radius_eval_fun


# ---- 1. 手算小例子 ----
#
# 5 条 haze-line，共 11 个像素（bin_min_count = 50）：
#   线 | 像素的 r            | n | f_bin | 样本标准差 s      | ρ = s / 0.2 | f_r                      | w
#   0  | 0.1, 0.3, 0.5        | 3 | 0.06  | √(0.08/2) = 0.2   | 1           | min(1, 3·0.9) = 1        | 0.06
#   1  | 0.2, 0.2             | 2 | 0.04  | 0                 | 0           | 3·max(0.001, -0.1)=0.003 | 0.00012
#   2  | 0.4, 0.6             | 2 | 0.04  | √(0.02/1) ≈ 0.1414| ≈ 0.7071    | min(1, 3·0.6071) = 1     | 0.04
#   3  | 0.9（单像素）        | 1 | 0.02  | 0（MATLAB 规定）  | 0           | 0.003                    | 0.00006
#   4  | 0.45, 0.5, 0.55      | 3 | 0.06  | √(0.005/2) = 0.05 | 0.25        | 3·0.15 = 0.45            | 0.027
# 全图最大的 s 为 0.2（线 0）。
HAND_IND = np.array([0, 1, 2, 0, 3, 4, 1, 2, 4, 0, 4])
HAND_R = np.array([0.1, 0.2, 0.4, 0.3, 0.9, 0.45, 0.2, 0.6, 0.5, 0.5, 0.55])
HAND_W_PER_LINE = np.array([0.06, 0.00012, 0.04, 0.00006, 0.027])


def test_hand_example():
    w = data_term_weight(HAND_IND, HAND_R, n_points=10, bin_min_count=50)
    assert np.allclose(w, HAND_W_PER_LINE[HAND_IND], rtol=1e-12, atol=1e-15)


def test_hand_example_pixel_order_irrelevant():
    """打乱像素顺序，每个像素的置信度不变（只与所在线有关）。"""
    perm = np.random.default_rng(0).permutation(len(HAND_IND))
    w = data_term_weight(HAND_IND[perm], HAND_R[perm], n_points=10)
    assert np.allclose(w, HAND_W_PER_LINE[HAND_IND[perm]])


def test_matches_bruteforce_loop():
    """随机数据：与逐条线用 np.std(ddof=1) 的直接写法一致。"""
    rng = np.random.default_rng(1)
    n_points = 50
    ind = rng.integers(0, n_points, size=5000)
    ind[:3] = 49  # 保证有一条线只有很少的像素
    ind[ind == 49] = 48
    ind[0] = 49  # 线 49 只有 1 个像素
    r = rng.uniform(0, 1.5, size=5000) * (1 + ind / n_points)

    s = np.zeros(n_points)
    count = np.zeros(n_points)
    for k in range(n_points):
        rk = r[ind == k]
        count[k] = len(rk)
        s[k] = np.std(rk, ddof=1) if len(rk) > 1 else 0.0
    rho = s[ind] / s[ind].max()
    expected = np.minimum(1, count[ind] / 50) * np.minimum(1, 3 * np.maximum(0.001, rho - 0.1))

    assert np.allclose(data_term_weight(ind, r, n_points=n_points), expected, rtol=1e-12)


# ---- 2. 边界情况 ----

def test_bin_eval_boundaries():
    """像素数恰为 50 时为 1，少于 50 按比例降低。"""
    assert np.allclose(bin_eval_fun(np.array([0, 1, 25, 49, 50, 51, 1000])),
                       [0, 0.02, 0.5, 0.98, 1, 1, 1])


def test_radius_eval_boundaries():
    """ρ ≤ 0.1 时为 0.003；ρ ≥ 0.1 + 1/3 ≈ 0.433 时为 1；中间线性。"""
    rho = np.array([0.0, 0.05, 0.1, 0.1005, 0.2, 0.3, 0.1 + 1 / 3, 0.44, 1.0])
    expected = [0.003, 0.003, 0.003, 0.003, 0.3, 0.6, 1.0, 1.0, 1.0]
    assert np.allclose(radius_eval_fun(rho), expected)


def test_radius_eval_nan_like_matlab():
    """MATLAB 的 max(0.001, NaN) 忽略 NaN 返回 0.001，结果为 0.003。"""
    assert np.isclose(radius_eval_fun(np.array([np.nan]))[0], 0.003)


def test_single_pixel_line_std_zero():
    """单像素线的 std 为 0，可靠度为 0.003，不是 NaN。"""
    ind = np.array([0, 0, 1])
    r = np.array([0.2, 0.8, 0.5])
    w = data_term_weight(ind, r, n_points=2)
    assert np.all(np.isfinite(w))
    assert np.isclose(w[2], 1 / 50 * 0.003)
    assert np.isclose(w[0], 2 / 50 * 1.0)


def test_all_std_zero_no_nan():
    """全图所有线的 std 都为 0（除零保护）：与 MATLAB 一样得到 f_bin · 0.003。"""
    ind = np.array([0] * 60 + [1] * 10)
    # 用二进制下可精确表示的 0.5：若用 0.3，求均值时的舍入误差会使 std 约为 1e-17 而不是 0，
    # 归一化后这点误差被放大，测不到除零保护这条分支
    r = np.full(70, 0.5)
    w = data_term_weight(ind, r, n_points=2)
    assert np.all(np.isfinite(w))
    assert np.allclose(w, np.where(ind == 0, 1.0, 10 / 50) * 0.003)


# ---- 3. 形状与取值范围 ----

def test_shape_and_range_2d():
    rng = np.random.default_rng(2)
    ind = rng.integers(0, 30, size=(40, 25))
    r = rng.uniform(0, 1.7, size=(40, 25))
    w = data_term_weight(ind, r, n_points=30)
    assert w.shape == (40, 25)
    assert np.all((w >= 0) & (w <= 1))
    # 与按 (N,) 输入的结果相同
    assert np.allclose(w.ravel(), data_term_weight(ind.ravel(), r.ravel(), n_points=30))


def test_full_confidence_line():
    """像素数 ≥ 50 且 std 是全图最大的线，置信度为 1。"""
    ind = np.array([0] * 60 + [1] * 60)
    r = np.concatenate([np.linspace(0.1, 1.0, 60), np.linspace(0.5, 0.52, 60)])
    w = data_term_weight(ind, r, n_points=2)
    assert np.allclose(w[:60], 1.0)
    assert np.all(w[60:] < 0.01)


def test_errors():
    with pytest.raises(ValueError):
        data_term_weight(np.array([0, 1]), np.array([0.1, 0.2, 0.3]), n_points=2)
    with pytest.raises(ValueError):
        data_term_weight(np.array([0, 2]), np.array([0.1, 0.2]), n_points=2)
