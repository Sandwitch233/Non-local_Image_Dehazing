"""对单张图像运行去雾并保存结果。

用法（在项目根目录执行）：
    python -m scripts.run_single --image pictures/forest_hazed.png --airlight R G B --out results/forest

输出（保存到 --out 目录）：
    输入图、初始透射率 t̃、截断后的 t̃_LB、置信度、最终透射率 t̂、去雾图。

注：大气光初始值暂未确定（REPORT 第 8 节待定项），目前必须通过 --airlight 手动给出。
"""

# 补充说明：为了能一键运行，--airlight 现在是可选的；不给时使用 scripts/common.py 中的
# 临时估计（最亮 0.1% 像素的平均色），并在输出中注明。--out 不给时默认为 results/<图片名>。
# --airlight 可以写成一个色号（"#F6F4FE"，适配调色盘插件；命令行中带 # 时要加引号，也可省略 #），
# 也可以写成三个 (0, 1] 的小数 R G B。输出中同时给出 A 的数值和色号。

import argparse
import os
import time

import numpy as np

from dehaze.config import DehazeConfig
from dehaze.pipeline import run_dehazing
from dehaze.preprocess import load_image
from scripts.common import resolve_airlight, save_overview, save_result_images


def parse_args() -> argparse.Namespace:
    defaults = DehazeConfig()
    p = argparse.ArgumentParser(description="Non-Local Image Dehazing：单张图像去雾")
    p.add_argument("--image", default="pictures/forest_hazed.png", help="有雾图像路径")
    p.add_argument("--airlight", nargs="+", metavar="COLOR", default=None,
                   help="大气光 A：一个色号（如 \"#F6F4FE\" 或 F6F4FE），或三个 (0, 1] 的小数 R G B；"
                        "不给时使用临时估计")
    p.add_argument("--out", default=None, help="输出目录，默认 results/<图片名>")
    p.add_argument("--gamma", type=float, default=defaults.gamma, help="gamma 校正指数")
    p.add_argument("--lambda", dest="lambda_", type=float, default=defaults.lambda_, help="正则化权重 λ")
    p.add_argument("--sphere", choices=("fibonacci", "tr1000"), default=defaults.sphere_source,
                   help="球面采样点来源")
    p.add_argument("--leave-haze", type=float, default=defaults.leave_haze, help="保留雾的系数")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    img = load_image(args.image)
    A, source = resolve_airlight(img, args.airlight)
    name = os.path.splitext(os.path.basename(args.image))[0]
    out_dir = args.out or os.path.join("results", name)
    config = DehazeConfig(
        gamma=args.gamma,
        lambda_=args.lambda_,
        sphere_source=args.sphere,
        leave_haze=args.leave_haze,
    )

    t0 = time.perf_counter()
    res = run_dehazing(img, A, config)
    elapsed = time.perf_counter() - t0

    save_result_images(res, out_dir)
    save_overview(res, os.path.join(out_dir, "overview.png"),
                  f"{name}: A = {np.round(A, 3)} ({source})")
    with open(os.path.join(out_dir, "airlight.txt"), "w", encoding="utf-8") as f:
        f.write(f"A = {A[0]:.6f} {A[1]:.6f} {A[2]:.6f}\nsource = {source}\n")

    print(f"{args.image}: A = {np.round(A, 3)} ({source})")
    print(f"  time {elapsed:.2f} s, t_hat in [{res.t_final.min():.3f}, {res.t_final.max():.3f}]")
    print(f"  saved to {out_dir}")


if __name__ == "__main__":
    main()
