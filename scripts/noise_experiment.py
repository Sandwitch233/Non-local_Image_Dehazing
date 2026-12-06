"""噪声鲁棒性实验（论文 5.1 节，REPORT 第 6 节，只采用方式 A）。

流程：
    1. 对每张测试图，用固定的大气光 A 先跑一次无噪声流程，得到参考结果 t̂₀、Ĵ₀；
    2. 由 t̂₀ 计算天空掩膜（阈值 τ 暂未确定，可传入多个 τ 做对比）；
    3. 对每个噪声等级 σ_n ∈ {0.01, 0.025, 0.05, ...} 和每个随机种子，加噪后跑完整流程；
    4. 计算 t̂ 与 Ĵ 相对参考的 L1 误差（以及 PSNR），分全图和非天空区域两组；
    5. 保存对比大图、误差表（CSV）、误差随 σ_n 变化的折线图。

用法（在项目根目录执行）：
    python -m scripts.noise_experiment --image pictures/city_hazed.png --airlight R G B --out results/noise_city
"""

import argparse

NOISE_LEVELS = (0.0, 0.01, 0.025, 0.05)
"""论文使用的噪声标准差（图像取值 [0, 1]）；0 为无噪声基准。可再加一档更大的观察失效。"""

SEEDS = (0, 1, 2)
"""每个噪声等级重复运行的随机种子。"""


def parse_args() -> argparse.Namespace:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
