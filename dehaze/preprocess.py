"""步骤 1：输入预处理 + RGB 坐标平移（REPORT 3、4.3、6.2 节）。

约定：
- 图像统一为 float64 数组，形状 (H, W, 3)，取值 [0, 1]；
- 大气光 A 为形状 (3,) 的 float64 数组，取值 [0, 1]，与图像同一尺度。
"""

import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def load_image(path: str) -> np.ndarray:
    """读取图像并转换为 (H, W, 3)、[0, 1] 的 float64 数组。

    - RGBA 图像丢弃透明度通道，只保留 RGB（测试图 pictures/*.png 都是 RGBA）；
    - 灰度图不支持（算法需要 RGB），应报错。
    """
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("1", "L", "LA", "I", "I;16", "F"):
            raise ValueError(f"不支持灰度图像（mode={mode}）：算法需要 RGB 三通道。文件：{path}")
        if mode == "P":
            # 调色板图像：先展开成真彩色，再判断
            im = im.convert("RGBA")
        # RGBA -> RGB：直接丢弃透明度通道（不与背景混合），只保留 RGB
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float64) / 255.0
    return arr


def save_image(path: str, img: np.ndarray) -> None:
    """把 [0, 1] 的 float 图像（(H, W, 3) 或 (H, W)）保存为 8 位 PNG。"""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3 and img.shape[2] == 3:
        mode = "RGB"
    elif img.ndim == 2:
        mode = "L"
    else:
        raise ValueError(f"图像形状应为 (H, W, 3) 或 (H, W)，实际为 {img.shape}")
    # 先截断到 [0, 1]，再四舍五入到 0..255
    u8 = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    Image.fromarray(u8, mode=mode).save(path)


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: Optional[int] = None) -> np.ndarray:
    """加零均值、独立同分布的高斯噪声，用于噪声鲁棒性实验（论文 5.1 节，REPORT 6.2）。

    I_noisy = I + n，n 的每个元素（每个像素、每个通道）独立服从 N(0, sigma²)。
    加噪后截断到 [0, 1]（本项目的选择，论文未说明）。sigma == 0 时原样返回副本。
    seed 固定随机种子以保证可复现。
    """
    if sigma < 0:
        raise ValueError(f"噪声标准差 sigma 不能为负：{sigma}")
    img = np.asarray(img, dtype=np.float64)
    if sigma == 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=img.shape)
    return np.clip(img + noise, 0.0, 1.0)


def gamma_correct(img: np.ndarray, gamma: float) -> np.ndarray:
    """辐射校正：返回 img ** gamma（作者代码 img_hazy_corrected，默认 gamma = 1）。"""
    if gamma <= 0:
        raise ValueError(f"gamma 必须为正数：{gamma}")
    img = np.asarray(img, dtype=np.float64)
    if gamma == 1:
        return img.copy()
    return img ** gamma


def translate_to_airlight(
    img: np.ndarray, A: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 RGB 坐标原点平移到大气光 A（式 3），并分离长度与方向（式 5）。

    参数：
        img: (H, W, 3)，已做 gamma 校正的有雾图像
        A:   (3,)，大气光
    返回：
        I_A:        (H, W, 3)，I - A
        radius:     (H, W)，r = ‖I - A‖，像素颜色到大气光的距离（不是亮度）
        directions: (H*W, 3)，单位方向向量 I_A / r，按行展开
    注意：r == 0（像素颜色恰好等于 A）时方向无定义，需要处理。
    """
    img = np.asarray(img, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64).reshape(-1)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    if A.shape != (3,):
        raise ValueError(f"大气光 A 应为 3 个数，实际为 {A.shape}")

    # 式 3：I_A = I - A（广播到每个像素）
    I_A = img - A
    # 式 5：长度 r = ‖I_A‖
    radius = np.linalg.norm(I_A, axis=2)

    # 方向 = I_A / r，按行展开成 (H*W, 3)（reshape 默认按行，编号 i = row * W + col）
    flat = I_A.reshape(-1, 3)
    r_flat = radius.reshape(-1)
    directions = np.empty_like(flat)
    nonzero = r_flat > 0
    directions[nonzero] = flat[nonzero] / r_flat[nonzero, None]
    # r == 0 时方向无定义（本项目的处理）：任取一个固定的单位向量。
    # 这些像素 r = 0，无论分到哪条 haze-line，t̃ = r / r̂_max 都是 0，
    # 之后会被截断到 trans_min，所以方向取什么不影响它们自己的 t̃。
    directions[~nonzero] = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)

    return I_A, radius, directions
