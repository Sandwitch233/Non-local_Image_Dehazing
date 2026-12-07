"""球面采样点的测试（REPORT 4.4 验证方法）。

计划的测试用例（待实现）：
    1. fibonacci_sphere(1000) 返回 (1000, 3)，每个点模长为 1；
    2. 最近邻距离分布集中（无明显扎堆或空洞），与 TR1000.txt 的统计量相近；
    3. load_tr1000 读出 (1000, 3)。
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import KDTree

from dehaze.sphere import fibonacci_sphere, get_sphere_points, load_tr1000

TR1000_PATH = Path(__file__).resolve().parents[1] / "reference" / "author_sphere" / "TR1000.txt"
# reference/ 不纳入版本管理，文件不存在时跳过相关测试
needs_tr1000 = pytest.mark.skipif(not TR1000_PATH.exists(), reason="缺少备用文件 TR1000.txt")


def nearest_neighbor_distances(points: np.ndarray) -> np.ndarray:
    """每个点到其最近的另一个点的距离。"""
    d, _ = KDTree(points).query(points, k=2)
    return d[:, 1]


def covering_radius(points: np.ndarray, n_query: int = 100_000, seed: int = 0) -> float:
    """用随机方向估计覆盖半径：任意方向到最近采样点的最大距离，衡量有没有"空洞"。"""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n_query, 3))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    d, _ = KDTree(points).query(q)
    return float(d.max())


# ---- 1. 形状与模长 ----

def test_fibonacci_shape_and_unit_norm():
    p = fibonacci_sphere(1000)
    assert p.shape == (1000, 3)
    assert np.allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-12)


def test_fibonacci_formula_first_points():
    """对照 docstring 中的公式手算前两个点（N = 4）。"""
    p = fibonacci_sphere(4)
    # i = 0：z = 1 - 1/4 = 0.75，φ = 0
    assert np.allclose(p[0], [np.sqrt(1 - 0.75**2), 0.0, 0.75])
    # i = 1：z = 1 - 3/4 = 0.25，φ = ψ = π(3 - √5)
    psi = np.pi * (3 - np.sqrt(5))
    rho = np.sqrt(1 - 0.25**2)
    assert np.allclose(p[1], [rho * np.cos(psi), rho * np.sin(psi), 0.25])


def test_fibonacci_no_duplicates_and_centered():
    p = fibonacci_sphere(1000)
    assert len(np.unique(np.round(p, 6), axis=0)) == 1000
    # 均匀分布时重心应在球心附近
    assert np.linalg.norm(p.mean(axis=0)) < 1e-2


# ---- 2. 均匀性：最近邻距离集中，与 TR1000 相近 ----

def test_fibonacci_nearest_neighbor_concentrated():
    nn = nearest_neighbor_distances(fibonacci_sphere(1000))
    # 实测：min 0.0978，max 0.1103，变异系数 0.011
    assert nn.max() / nn.min() < 1.3, "最近邻距离差别过大，说明有扎堆"
    assert nn.std() / nn.mean() < 0.05


@needs_tr1000
def test_fibonacci_comparable_to_tr1000():
    fib = fibonacci_sphere(1000)
    tr = load_tr1000(str(TR1000_PATH))
    nn_fib, nn_tr = nearest_neighbor_distances(fib), nearest_neighbor_distances(tr)
    # 实测平均最近邻距离：Fibonacci 0.1066，TR1000 0.1151
    assert abs(nn_fib.mean() - nn_tr.mean()) / nn_tr.mean() < 0.15
    # 实测覆盖半径：Fibonacci 0.0846，TR1000 0.0821
    cr_fib, cr_tr = covering_radius(fib), covering_radius(tr)
    assert abs(cr_fib - cr_tr) / cr_tr < 0.10, "覆盖半径差别过大，说明有空洞"


# ---- 3. 读取 TR1000 ----

@needs_tr1000
def test_load_tr1000_shape():
    tr = load_tr1000(str(TR1000_PATH))
    assert tr.shape == (1000, 3)
    # 文件只保留 4 位小数，模长与 1 的误差约 1e-4
    assert np.allclose(np.linalg.norm(tr, axis=1), 1.0, atol=1e-3)


# ---- get_sphere_points ----

def test_get_sphere_points_fibonacci():
    assert np.array_equal(get_sphere_points("fibonacci", 500, ""), fibonacci_sphere(500))


@needs_tr1000
def test_get_sphere_points_tr1000():
    assert get_sphere_points("tr1000", 1000, str(TR1000_PATH)).shape == (1000, 3)


def test_get_sphere_points_errors():
    with pytest.raises(ValueError):
        get_sphere_points("tr1000", 500, str(TR1000_PATH))
    with pytest.raises(ValueError):
        get_sphere_points("unknown", 1000, "")
    with pytest.raises(ValueError):
        fibonacci_sphere(0)
