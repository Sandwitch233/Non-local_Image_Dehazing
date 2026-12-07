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

from .confidence import data_term_weight
from .config import DehazeConfig
from .dehaze import adjust, inverse_gamma, recover_radiance
from .haze_lines import (
    assign_haze_lines,
    clip_transmission,
    estimate_initial_transmission,
    transmission_lower_bound,
)
from .preprocess import add_gaussian_noise, gamma_correct, translate_to_airlight
from .regularization import regularize_transmission
from .sphere import get_sphere_points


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
    if config is None:
        config = DehazeConfig()
    img = np.asarray(img, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64).reshape(-1)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"图像形状应为 (H, W, 3)，实际为 {img.shape}")
    if A.shape != (3,) or np.any(A <= 0):
        raise ValueError(f"大气光 A 应为 3 个正数，实际为 {A}")
    H, W, _ = img.shape

    # ---- 步骤 1：预处理（可选加噪声）+ RGB 坐标平移 ----
    img_in = add_gaussian_noise(img, noise_sigma, noise_seed)
    img_corr = gamma_correct(img_in, config.gamma)
    # A 与图像同一尺度，直接使用（gamma = 1 时与作者完全一致；gamma ≠ 1 时 A 是否也要做 gamma 待核实）
    _, radius, directions = translate_to_airlight(img_corr, A)

    # ---- 步骤 2：KD-Tree 分类、初始透射率、截断 ----
    sphere_points = get_sphere_points(config.sphere_source, config.n_points, config.tr1000_path)
    ind = assign_haze_lines(directions, sphere_points).reshape(H, W)
    t_initial = estimate_initial_transmission(radius, ind, config.n_points)
    t_lb = transmission_lower_bound(img_corr, A)
    t_clipped = clip_transmission(t_initial, t_lb, config.trans_min)

    # ---- 步骤 3：置信度、构造 W 与 L、正则化 ----
    confidence = data_term_weight(ind, radius, config.n_points, config.bin_min_count)
    # 灰度引导图用未做 gamma 校正的输入（照搬作者）
    t_final = regularize_transmission(
        t_clipped,
        confidence,
        img_in,
        config.lambda_,
        config.smooth_eps,
        config.top_row_weight_threshold,
        config.top_row_weight_value,
    )

    # ---- 步骤 4：去雾、逆 gamma、对比度拉伸 ----
    J = recover_radiance(img_corr, t_final, A, config.leave_haze, config.trans_min)
    dehazed_raw = inverse_gamma(J, config.gamma)
    dehazed = adjust(dehazed_raw, config.adjust_percent)

    return DehazeResult(
        input_image=img_in,
        airlight=A.copy(),
        radius=radius,
        haze_line_index=ind,
        t_initial=t_initial,
        t_lower_bound=t_lb,
        t_clipped=t_clipped,
        confidence=confidence,
        t_final=t_final,
        dehazed=dehazed,
        dehazed_raw=dehazed_raw,
        config=config,
    )
