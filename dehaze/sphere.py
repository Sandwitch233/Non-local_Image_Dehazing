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
    if n_points < 1:
        raise ValueError(f"采样点数必须为正整数：{n_points}")
    i = np.arange(n_points, dtype=np.float64)
    # z 在 (-1, 1) 上等间隔：每条等宽纬度带分到的点数与面积成正比
    z = 1.0 - (2.0 * i + 1.0) / n_points
    # 该纬度圆的半径
    rho = np.sqrt(1.0 - z * z)
    # 相邻两点绕 z 轴转一个黄金角（约 137.5°），使经度方向错开
    psi = np.pi * (3.0 - np.sqrt(5.0))
    phi = i * psi
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)


def load_tr1000(path: str) -> np.ndarray:
    """读取作者的预计算采样点文件 TR1000.txt（备用，每行 x y z）。

    来源：https://github.com/danaberman/non-local-dehazing
    返回：(1000, 3)。
    """
    # 文件中坐标只保留 4 位小数，模长与 1 相差约 1e-4；作者代码直接使用，这里也不再归一化
    points = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if points.shape != (1000, 3):
        raise ValueError(f"TR1000.txt 应为 1000 行 x y z，实际读到形状 {points.shape}。文件：{path}")
    return points


def get_sphere_points(source: str, n_points: int, tr1000_path: str) -> np.ndarray:
    """根据配置返回采样点：source 为 "fibonacci"（默认）或 "tr1000"。"""
    if source == "fibonacci":
        return fibonacci_sphere(n_points)
    if source == "tr1000":
        if n_points != 1000:
            raise ValueError(f"TR1000.txt 只有 1000 个点，与 n_points={n_points} 不符")
        return load_tr1000(tr1000_path)
    raise ValueError(f"未知的采样点来源：{source!r}，应为 \"fibonacci\" 或 \"tr1000\"")
