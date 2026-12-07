"""去雾（式 16）、逆 gamma 与对比度拉伸的测试（REPORT 4.8 节）。"""

import numpy as np
import pytest

from dehaze.dehaze import adjust, inverse_gamma, recover_radiance, stretchlim
from dehaze.preprocess import gamma_correct


# ---- recover_radiance ----

def test_recover_red_brick():
    """REPORT 3.1 红砖例子：I = (0.81, 0.69, 0.66)，A = 0.9，t = 0.3，leave_haze = 1 → J = (0.6, 0.2, 0.1)。"""
    img = np.array([[[0.81, 0.69, 0.66]]])
    J = recover_radiance(img, np.array([[0.3]]), np.array([0.9, 0.9, 0.9]), 1.0, 0.1)
    assert np.allclose(J[0, 0], [0.6, 0.2, 0.1])


def test_recover_synthetic_round_trip():
    """按式 1 合成的有雾图，用真实 t 且 leave_haze = 1 时应还原 J。"""
    rng = np.random.default_rng(0)
    J = rng.uniform(0, 1, size=(8, 6, 3))
    t = rng.uniform(0.2, 1, size=(8, 6))
    A = np.array([0.85, 0.9, 0.95])
    img = t[..., None] * J + (1 - t[..., None]) * A
    assert np.allclose(recover_radiance(img, t, A, 1.0, 0.1), J)


def test_recover_trans_min_and_clip():
    img = np.array([[[0.5, 0.5, 0.5], [0.0, 0.95, 0.5]]])
    A = np.array([0.9, 0.9, 0.9])
    t = np.array([[0.05, 0.5]])
    J = recover_radiance(img, t, A, 1.0, 0.1)
    # 像素 0：分母取 max(0.05, 0.1) = 0.1：(0.5 - 0.95·0.9) / 0.1 = -3.55 → 截断为 0
    assert np.allclose(J[0, 0], 0.0)
    # 像素 1：(0 - 0.45)/0.5 → 0；(0.95 - 0.45)/0.5 = 1.0；(0.5 - 0.45)/0.5 = 0.1
    assert np.allclose(J[0, 1], [0.0, 1.0, 0.1])


def test_recover_leave_haze():
    """leave_haze = 1.06：J = [I - (1 - 1.06 t) A] / t。"""
    img = np.array([[[0.81, 0.69, 0.66]]])
    A = np.array([0.9, 0.9, 0.9])
    J = recover_radiance(img, np.array([[0.3]]), A, 1.06, 0.1)
    expected = (img[0, 0] - (1 - 1.06 * 0.3) * A) / 0.3
    assert np.allclose(J[0, 0], expected)


# ---- inverse_gamma ----

def test_inverse_gamma_round_trip():
    x = np.linspace(0, 1, 11).reshape(1, 11, 1) * np.ones((1, 1, 3))
    assert np.allclose(inverse_gamma(gamma_correct(x, 2.2), 2.2), x)
    assert np.array_equal(inverse_gamma(x, 1.0), x)
    with pytest.raises(ValueError):
        inverse_gamma(x, 0.0)


# ---- stretchlim ----

def test_stretchlim_uniform_levels():
    """0..255 每一级像素数相同：cdf(i) = (i+1)/256。
    下限：第一个 cdf > 0.005 的 i 为 1 → 1/255；上限：第一个 cdf >= 0.995 的 i 为 254 → 254/255。"""
    levels = np.repeat(np.arange(256) / 255.0, 10)
    img = np.stack([levels] * 3, axis=-1).reshape(1, -1, 3)
    lim = stretchlim(img, (0.005, 0.995))
    assert lim.shape == (2, 3)
    assert np.allclose(lim[0], 1 / 255) and np.allclose(lim[1], 254 / 255)


def test_stretchlim_constant_channel():
    """常数通道 ilow == ihigh，按 MATLAB 返回 [0, 1]。"""
    img = np.full((4, 4, 3), 0.4)
    assert np.allclose(stretchlim(img, (0.005, 0.995)), [[0, 0, 0], [1, 1, 1]])


# ---- adjust ----

def test_adjust_shape_range_and_gray_preserved():
    rng = np.random.default_rng(1)
    g = rng.uniform(0.2, 0.6, size=(30, 20, 1))
    img = np.repeat(g, 3, axis=2)                 # 灰色图：三通道相同
    out = adjust(img)
    assert out.shape == img.shape
    assert out.min() >= 0 and out.max() <= 1
    assert np.allclose(out[..., 0], out[..., 1]) and np.allclose(out[..., 1], out[..., 2])
    assert out.max() - out.min() > 0.9             # 对比度被拉开


def test_adjust_matches_manual_steps():
    """逐步手工计算 docstring 中的 4 个步骤，与 adjust 结果一致。"""
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 1, size=(25, 25, 3)) * np.array([0.5, 0.7, 0.9])
    norm = (img - img.min()) / (img - img.min()).max()
    lim = stretchlim(norm, (0.005, 0.995))
    h = np.maximum(lim[1], 0.2)
    h = 0.2 * h + 0.8 * np.maximum(h, h.mean())
    l = 0.2 * lim[0] + 0.8 * np.minimum(lim[0], lim[0].mean())
    expected = np.clip((norm - l) / (h - l), 0, 1)
    assert np.allclose(adjust(img), expected)


def test_adjust_constant_image_no_nan():
    out = adjust(np.full((5, 5, 3), 0.3))
    assert np.all(np.isfinite(out))
