"""完整去雾流程：把步骤 1–4 串起来（REPORT 4.1 节流程总览）。

    步骤 1  预处理（可选加噪声）+ RGB 坐标平移        preprocess
    步骤 2  KD-Tree 分类、初始透射率、截断             sphere, haze_lines
    步骤 3  置信度、构造 W 与 L、正则化                 confidence, regularization
    步骤 4  去雾、输出去雾图和透射率                    dehaze
（误差计算与评价在 scripts/noise_experiment.py 中调用 metrics 完成。）
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import DehazeConfig


@dataclass
class DehazeResult:
    """一次完整运行的全部输出，中间结果也保留，便于展示和分析。

    除特别说明外，二维数组形状为 (H, W)，三维数组形状为 (H, W, 3)。
    """

    input_image: np.ndarray       # 实际参与计算的输入（加噪后，若有）
    airlight: np.ndarray          # (3,)，本次使用的大气光 A
    radius: np.ndarray            # r = ‖I - A‖
    haze_line_index: np.ndarray   # haze-line 编号
    t_initial: np.ndarray         # t̃，初始透射率（未截断）
    t_lower_bound: np.ndarray     # t_LB，物理下界
    t_clipped: np.ndarray         # t̃_LB，截断后的初始透射率
    confidence: np.ndarray        # data_term_weight
    t_final: np.ndarray           # t̂，正则化后的透射率
    dehazed: np.ndarray           # Ĵ，最终去雾图（逆 gamma + 对比度拉伸后）
    dehazed_raw: Optional[np.ndarray] = None  # 对比度拉伸前的去雾图，便于分析
    config: DehazeConfig = field(default_factory=DehazeConfig)


def run_dehazing(
    img: np.ndarray,
    A: np.ndarray,
    config: Optional[DehazeConfig] = None,
    noise_sigma: float = 0.0,
    noise_seed: Optional[int] = None,
) -> DehazeResult:
    """对一张有雾图像运行完整去雾流程。

    参数：
        img:         (H, W, 3)，[0, 1] 的有雾图像（由 preprocess.load_image 读入）
        A:           (3,)，大气光，取值 (0, 1]
        config:      参数配置，None 时使用默认值
        noise_sigma: 加噪声的标准差，0 表示不加（噪声实验用）
        noise_seed:  噪声随机种子
    返回：
        DehazeResult
    """
    raise NotImplementedError
