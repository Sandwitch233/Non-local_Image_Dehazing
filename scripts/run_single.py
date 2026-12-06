"""对单张图像运行去雾并保存结果。

用法（在项目根目录执行）：
    python -m scripts.run_single --image pictures/forest_hazed.png --airlight R G B --out results/forest

输出（保存到 --out 目录）：
    输入图、初始透射率 t̃、截断后的 t̃_LB、置信度、最终透射率 t̂、去雾图。

注：大气光初始值暂未确定（REPORT 第 8 节待定项），目前必须通过 --airlight 手动给出。
"""

import argparse


def parse_args() -> argparse.Namespace:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
