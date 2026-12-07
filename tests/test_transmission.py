"""透射率估计与正则化相关的测试。

计划的测试用例（待实现）：
    1. transmission_lower_bound：红砖例子 I = (0.81, 0.69, 0.66)、A = (0.9, 0.9, 0.9) 时 t_LB ≈ 0.267（REPORT 4.6）；
    2. estimate_initial_transmission：一条线上 r = 0.5, 0.4, 0.25, 0.1 时 t̃ = 1.0, 0.8, 0.5, 0.2（REPORT 4.5）；
    3. build_laplacian：对称、每行之和为 0、2×2 图像与 REPORT 4.7.6 的矩阵一致；
    4. regularize_transmission：常数输入应得到常数输出。
"""

import numpy as np
import pytest

from dehaze.haze_lines import (
    assign_haze_lines,
    clip_transmission,
    estimate_initial_transmission,
    transmission_lower_bound,
)
from dehaze.preprocess import translate_to_airlight
from dehaze.sphere import fibonacci_sphere


# ---- assign_haze_lines ----

def test_assign_exact_sphere_points():
    """方向恰好等于某个采样点时，应分到这个采样点。"""
    pts = fibonacci_sphere(1000)
    idx = np.array([0, 5, 123, 999])
    assert np.array_equal(assign_haze_lines(pts[idx], pts), idx)


def test_assign_is_nearest_point():
    """与暴力搜索的最近点结果一致。"""
    pts = fibonacci_sphere(200)
    rng = np.random.default_rng(0)
    q = rng.normal(size=(500, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    brute = np.argmin(np.linalg.norm(q[:, None, :] - pts[None, :, :], axis=2), axis=1)
    assert np.array_equal(assign_haze_lines(q, pts), brute)


def test_same_color_different_t_same_line():
    """同一个 J、不同 t 的像素方向相同，应分到同一条 haze-line（REPORT 4.2）。"""
    A = np.array([0.9, 0.9, 0.9])
    J = np.array([0.6, 0.2, 0.1])
    t = np.array([1.0, 0.7, 0.3, 0.05])
    img = (t[:, None] * J + (1 - t[:, None]) * A)[None, :, :]  # (1, 4, 3)
    _, _, dirs = translate_to_airlight(img, A)
    ind = assign_haze_lines(dirs, fibonacci_sphere(1000))
    assert len(np.unique(ind)) == 1


# ---- 2. estimate_initial_transmission ----

def test_initial_transmission_report_example():
    """REPORT 4.5：一条线上 r = 0.5, 0.4, 0.25, 0.1 → t̃ = 1.0, 0.8, 0.5, 0.2。"""
    r = np.array([0.5, 0.4, 0.25, 0.1])
    ind = np.zeros(4, dtype=int)
    assert np.allclose(estimate_initial_transmission(r, ind, 1000), [1.0, 0.8, 0.5, 0.2])


def test_initial_transmission_lines_independent():
    """每条线只用自己的 r̂_max。"""
    r = np.array([0.5, 0.2, 0.25, 1.0, 0.1])
    ind = np.array([3, 7, 3, 7, 3])
    # 线 3：r̂_max = 0.5；线 7：r̂_max = 1.0
    assert np.allclose(estimate_initial_transmission(r, ind, 10), [1.0, 0.2, 0.5, 1.0, 0.2])


def test_initial_transmission_recovers_true_t():
    """按式 1 合成、每条线都有一个 t = 1 的像素时，t̃ 应等于真实 t。"""
    A = np.array([0.8, 0.85, 0.9])
    J = np.array([[0.6, 0.2, 0.1], [0.1, 0.4, 0.2], [0.2, 0.2, 0.5]])
    t = np.array([1.0, 0.8, 0.5, 0.3])
    img = t[None, :, None] * J[:, None, :] + (1 - t[None, :, None]) * A  # (3, 4, 3)
    _, r, dirs = translate_to_airlight(img, A)
    ind = assign_haze_lines(dirs, fibonacci_sphere(1000)).reshape(r.shape)
    t_tilde = estimate_initial_transmission(r, ind, 1000)
    assert t_tilde.shape == (3, 4)
    assert np.allclose(t_tilde, np.broadcast_to(t, (3, 4)))


def test_initial_transmission_zero_radius_line():
    """整条线 r 全为 0（颜色都等于 A）时 t̃ = 0，不出现 NaN。"""
    t_tilde = estimate_initial_transmission(np.array([0.0, 0.0, 0.3]), np.array([1, 1, 2]), 5)
    assert np.all(np.isfinite(t_tilde))
    assert np.allclose(t_tilde, [0.0, 0.0, 1.0])


# ---- 1. transmission_lower_bound ----

def test_lower_bound_red_brick():
    """REPORT 4.6：I = (0.81, 0.69, 0.66)、A = (0.9, 0.9, 0.9) → t_LB = 1 - 0.66/0.9 ≈ 0.267。"""
    img = np.array([[[0.81, 0.69, 0.66]]])
    t_lb = transmission_lower_bound(img, np.array([0.9, 0.9, 0.9]))
    assert t_lb.shape == (1, 1)
    assert np.isclose(t_lb[0, 0], 1 - 0.66 / 0.9)
    # 真实 t = 0.3 满足下界
    assert t_lb[0, 0] <= 0.3


def test_lower_bound_brighter_than_A_is_negative():
    """三个通道都比 A 亮时，下界为负，约束自动失效（REPORT 4.6）。"""
    t_lb = transmission_lower_bound(np.array([[[0.95, 0.95, 0.99]]]), np.array([0.9, 0.9, 0.9]))
    assert t_lb[0, 0] < 0


def test_lower_bound_rejects_zero_airlight():
    with pytest.raises(ValueError):
        transmission_lower_bound(np.zeros((1, 1, 3)), np.array([0.9, 0.0, 0.9]))


# ---- clip_transmission ----

def test_clip_transmission():
    t_tilde = np.array([[0.05, 0.2, 0.5, 1.2]])
    t_lb = np.array([[0.0, 0.267, 0.3, -0.5]])
    # 0.05 → 先截到 0.1；0.2 → 被下界抬到 0.267；0.5 不变；1.2 → 截到 1
    assert np.allclose(clip_transmission(t_tilde, t_lb, 0.1), [[0.1, 0.267, 0.5, 1.0]])


# =====================================================================
# 正则化（regularization.py，REPORT 4.7.6）
# =====================================================================

from dehaze.regularization import (  # noqa: E402
    apply_top_row_boundary,
    build_data_matrix,
    build_laplacian,
    normalize_weight,
    regularize_transmission,
    rgb_to_gray,
)


def test_rgb_to_gray():
    img = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.5]]])
    assert np.allclose(rgb_to_gray(img), [[0.2989, 0.5870, 0.1140, 0.5 * 0.9999]])


def test_normalize_weight():
    w = np.array([[0.2, 0.4], [0.6, 1.0]])
    # 先减最小值 0.2 → [0, 0.2, 0.4, 0.8]，再除以 (0.8 + 1e-5)
    assert np.allclose(normalize_weight(w), np.array([[0, 0.2], [0.4, 0.8]]) / (0.8 + 1e-5))


def test_top_row_boundary():
    t_lb = np.array([[0.6, 0.7, 0.9],
                     [0.1, 0.5, 0.3],
                     [0.4, 0.2, 0.8]])
    w = np.array([[0.2, 0.9, 0.5],
                  [0.1, 0.1, 0.1],
                  [0.1, 0.1, 0.1]])
    t_new, w_new = apply_top_row_boundary(t_lb, w, 0.6, 0.8)
    # 第 0、2 列顶行置信度 < 0.6：t 改为列最小值 0.1、0.3，置信度改为 0.8；第 1 列不变
    assert np.allclose(t_new[0], [0.1, 0.7, 0.3])
    assert np.allclose(w_new[0], [0.8, 0.9, 0.8])
    assert np.array_equal(t_new[1:], t_lb[1:]) and np.array_equal(w_new[1:], w[1:])
    # 输入不被修改
    assert t_lb[0, 0] == 0.6 and w[0, 0] == 0.2


def test_data_matrix_diagonal():
    w = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert np.allclose(build_data_matrix(w).toarray(), np.diag([0.1, 0.2, 0.3, 0.4]))


def test_laplacian_2x2_matches_report():
    """REPORT 4.7.6 的 2×2 例子：相邻对 (0,1),(0,2),(1,3),(2,3) 的权重为 a,b,c,d。"""
    g = np.array([[0.0, 0.1], [0.2, 0.5]])
    lam, eps = 0.1, 1e-5
    s = lambda d: lam / (d ** 2 + eps)
    a, b, c, d = s(0.1), s(0.2), s(0.4), s(0.3)
    expected = np.array([[a + b, -a, -b, 0],
                         [-a, a + c, 0, -c],
                         [-b, 0, b + d, -d],
                         [0, -c, -d, c + d]])
    assert np.allclose(build_laplacian(g, lam, eps).toarray(), expected)


def test_laplacian_properties():
    rng = np.random.default_rng(3)
    g = rng.uniform(size=(7, 5))
    L = build_laplacian(g, 0.1, 1e-5)
    assert L.shape == (35, 35)
    assert abs(L - L.T).max() < 1e-12                       # 对称
    assert np.allclose(np.asarray(L.sum(axis=1)).ravel(), 0)  # 每行之和为 0
    nnz_per_row = np.diff(L.tocsr().indptr)
    assert nnz_per_row.max() <= 5 and nnz_per_row.min() == 3  # 内部 5 个，角点 3 个
    # 常数向量不受惩罚
    assert np.allclose(L @ np.ones(35), 0)


def test_regularize_constant_input():
    """t̃_LB 为常数时，无论置信度和图像如何，结果都是这个常数。"""
    rng = np.random.default_rng(4)
    t_lb = np.full((12, 9), 0.37)
    weight = rng.uniform(size=(12, 9))
    img = rng.uniform(size=(12, 9, 3))
    t_hat = regularize_transmission(t_lb, weight, img, 0.1, 1e-5, 0.6, 0.8)
    assert t_hat.shape == (12, 9)
    assert np.allclose(t_hat, 0.37)


def test_regularize_matches_dense_solve():
    """小图上与直接用稠密矩阵解 (W + λL) t = W t̃_LB 的结果一致。"""
    rng = np.random.default_rng(5)
    H, W_ = 6, 4
    t_lb = rng.uniform(0.1, 1, size=(H, W_))
    weight = rng.uniform(size=(H, W_))
    img = rng.uniform(size=(H, W_, 3))
    t_hat = regularize_transmission(t_lb, weight, img, 0.1, 1e-5, 0.6, 0.8)

    w = normalize_weight(weight)
    t_in, w = apply_top_row_boundary(t_lb, w, 0.6, 0.8)
    A = np.diag(w.ravel()) + build_laplacian(rgb_to_gray(img), 0.1, 1e-5).toarray()
    expected = np.linalg.solve(A, w.ravel() * t_in.ravel()).reshape(H, W_)
    assert np.allclose(t_hat, expected)


def test_regularize_smooths_unreliable_keeps_edge():
    """REPORT 4.7.4 的思想：不可信的离群值被邻居拉回；颜色边界处的跳变被保留。"""
    H, W_ = 10, 10
    img = np.zeros((H, W_, 3))
    img[:, 5:] = 1.0                         # 左半黑、右半白：中间一条颜色边界
    t_lb = np.where(np.arange(W_) < 5, 0.3, 0.8) * np.ones((H, 1))
    t_lb[5, 2] = 0.9                         # 左半中的离群值
    weight = np.ones((H, W_))
    weight[5, 2] = 0.0                       # 离群值不可信
    weight[0, 0] = 0.5                       # 让 min-max 归一化后其余像素仍为高置信度
    t_hat = regularize_transmission(t_lb, weight, img, 0.1, 1e-5, 0.6, 0.8)
    assert abs(t_hat[5, 2] - 0.3) < 0.02     # 离群值被拉回约 0.3
    assert abs(t_hat[5, 4] - 0.3) < 0.02     # 边界左侧保持 0.3
    assert abs(t_hat[5, 5] - 0.8) < 0.02     # 边界右侧保持 0.8
