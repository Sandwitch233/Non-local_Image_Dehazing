"""步骤 2（前半）：单位球面上的均匀采样点（REPORT 4.4 节）。

每个采样点代表一个方向，即一条候选 haze-line。
"""

import numpy as np


def fibonacci_sphere(n_points: int = 1000) -> np.ndarray:
    """生成 n_points 个近似均匀分布在单位球面上的点（Fibonacci 格点）。

    对 i = 0..N-1：
        z_i = 1 - (2i + 1) / N
        ρ_i = sqrt(1 - z_i²)
        φ_i = i · ψ,  ψ = π (3 - √5)（黄金角）
        p_i = (ρ_i cos φ_i, ρ_i sin φ_i, z_i)

    来源：Á. González, "Measurement of Areas on a Sphere Using Fibonacci and
    Latitude–Longitude Lattices", Mathematical Geosciences 42(1), 2010。

    返回：(n_points, 3) 的单位向量。
    """
    raise NotImplementedError


def load_tr1000(path: str) -> np.ndarray:
    """读取作者的预计算采样点文件 TR1000.txt（备用，每行 x y z）。

    来源：https://github.com/danaberman/non-local-dehazing
    返回：(1000, 3)。
    """
    raise NotImplementedError


def get_sphere_points(source: str, n_points: int, tr1000_path: str) -> np.ndarray:
    """根据配置返回采样点：source 为 "fibonacci"（默认）或 "tr1000"。"""
    raise NotImplementedError
