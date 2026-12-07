"""全局参数配置。

默认值全部来自论文或作者代码（danaberman/non-local-dehazing），出处见各字段注释。
"""

from dataclasses import dataclass
from typing import Literal, Tuple


@dataclass
class DehazeConfig:
    # ---- 步骤 1：预处理 ----
    gamma: float = 1.0
    """gamma 校正指数，输入做 I**gamma，输出做 J**(1/gamma)。作者代码默认 1（REPORT 4.8）。"""

    # ---- 步骤 2：haze-line 分类与初始透射率 ----
    n_points: int = 1000
    """球面采样点数，即 haze-line 的条数上限（论文第 5 节）。"""

    sphere_source: Literal["fibonacci", "tr1000"] = "fibonacci"
    """球面采样点来源：自行生成的 Fibonacci 格点（默认），或作者的 TR1000.txt（备用，REPORT 4.4）。"""

    tr1000_path: str = "reference/author_sphere/TR1000.txt"
    """备用采样点文件路径，仅在 sphere_source == "tr1000" 时使用。"""

    trans_min: float = 0.1
    """透射率下限。初始透射率先截断到 [trans_min, 1]，去雾时分母也取 max(t, trans_min)（作者代码）。"""

    # ---- 步骤 3：置信度与正则化 ----
    bin_min_count: int = 50
    """data_term_weight 中像素数可靠度的分母：min(1, n / 50)（作者代码，REPORT 4.7.5）。"""

    lambda_: float = 0.1
    """正则化平滑项权重 λ（论文第 5 节；作者约定每对邻居只算一次，REPORT 4.7.6）。"""

    smooth_eps: float = 1e-5
    """平滑权重分母中的小常数：λ / (灰度差² + eps)（作者 wls_optimization.m）。"""

    top_row_weight_threshold: float = 0.6
    """顶行边界条件：第一行中置信度低于此值的像素会被修改（作者 wls_optimization.m）。"""

    top_row_weight_value: float = 0.8
    """顶行边界条件：被修改像素的新置信度（作者 wls_optimization.m）。"""

    # ---- 步骤 4：去雾与显示 ----
    leave_haze: float = 1.06
    """保留少量雾以使结果更自然，设为 1 即完全去雾（作者代码，REPORT 4.8）。"""

    adjust_percent: Tuple[float, float] = (0.005, 0.995)
    """对比度拉伸时两端裁掉的比例（论文第 5.2 节、作者 adjust.m）。"""

    # ---- 噪声实验 ----
    sky_tau: float = 0.2
    """天空掩膜阈值 τ：t̂₀ < τ 的像素算作天空（本项目看过 t̂₀ 直方图后确定，REPORT 6.3）。"""
