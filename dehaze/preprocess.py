"""步骤 1：输入预处理 + RGB 坐标平移（REPORT 3、4.3、6.2 节）。

约定：
- 图像统一为 float64 数组，形状 (H, W, 3)，取值 [0, 1]；
- 大气光 A 为形状 (3,) 的 float64 数组，取值 [0, 1]，与图像同一尺度。
"""

from typing import Optional, Tuple

import numpy as np


def load_image(path: str) -> np.ndarray:
    """读取图像并转换为 (H, W, 3)、[0, 1] 的 float64 数组。

    - RGBA 图像丢弃透明度通道，只保留 RGB（测试图 pictures/*.png 都是 RGBA）；
    - 灰度图不支持（算法需要 RGB），应报错。
    """
    raise NotImplementedError


def save_image(path: str, img: np.ndarray) -> None:
    """把 [0, 1] 的 float 图像（(H, W, 3) 或 (H, W)）保存为 8 位 PNG。"""
    raise NotImplementedError


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: Optional[int] = None) -> np.ndarray:
    """加零均值、独立同分布的高斯噪声，用于噪声鲁棒性实验（论文 5.1 节，REPORT 6.2）。

    I_noisy = I + n，n 的每个元素（每个像素、每个通道）独立服从 N(0, sigma²)。
    加噪后截断到 [0, 1]（本项目的选择，论文未说明）。sigma == 0 时原样返回副本。
    seed 固定随机种子以保证可复现。
    """
    raise NotImplementedError


def gamma_correct(img: np.ndarray, gamma: float) -> np.ndarray:
    """辐射校正：返回 img ** gamma（作者代码 img_hazy_corrected，默认 gamma = 1）。"""
    raise NotImplementedError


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
    raise NotImplementedError
