"""scripts 共用的工具：确定大气光、保存结果图、画总览图。"""

import os
from typing import Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # 不弹窗口，只保存图片
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dehaze.pipeline import DehazeResult  # noqa: E402
from dehaze.preprocess import save_image  # noqa: E402


def temporary_airlight(img: np.ndarray, quantile: float = 0.999) -> np.ndarray:
    """临时大气光：灰度最亮的 (1 - quantile) 比例像素（默认 0.1%）的平均颜色。

    只在没有通过 --airlight 给出 A 时使用。它不是论文的方法，REPORT 第 8 节中 A 的初始值仍待定。
    """
    g = img.mean(axis=2)
    return img[g >= np.quantile(g, quantile)].mean(axis=0)


def resolve_airlight(
    img: np.ndarray, airlight: Optional[Sequence[float]]
) -> Tuple[np.ndarray, str]:
    """返回 (A, 来源说明)。给了 airlight 就用它，否则用临时估计。"""
    if airlight is not None:
        A = np.asarray(airlight, dtype=np.float64)
        if A.shape != (3,) or np.any(A <= 0) or np.any(A > 1):
            raise ValueError(f"--airlight 应为 3 个 (0, 1] 之间的数，实际为 {airlight}")
        return A, "user"
    return temporary_airlight(img), "temporary (brightest 0.1% pixels)"


def save_result_images(res: DehazeResult, out_dir: str) -> None:
    """把一次运行的输入、各透射率、置信度和去雾图分别存成 PNG，并保存 t̂ 的数值。"""
    os.makedirs(out_dir, exist_ok=True)
    save_image(os.path.join(out_dir, "input.png"), res.input_image)
    save_image(os.path.join(out_dir, "t_initial.png"), np.clip(res.t_initial, 0, 1))
    save_image(os.path.join(out_dir, "t_lower_bound.png"), np.clip(res.t_lower_bound, 0, 1))
    save_image(os.path.join(out_dir, "t_clipped.png"), res.t_clipped)
    save_image(os.path.join(out_dir, "confidence.png"), res.confidence)
    save_image(os.path.join(out_dir, "t_final.png"), np.clip(res.t_final, 0, 1))
    if res.dehazed_raw is not None:
        save_image(os.path.join(out_dir, "dehazed_raw.png"), res.dehazed_raw)
    save_image(os.path.join(out_dir, "dehazed.png"), res.dehazed)
    np.save(os.path.join(out_dir, "t_final.npy"), res.t_final)


def save_overview(res: DehazeResult, path: str, title: str) -> None:
    """五联总览图：输入、t̃_LB、置信度、t̂、去雾图。"""
    panels = [
        (res.input_image, "input I", None),
        (res.t_clipped, "t_LB (clipped initial)", "gray"),
        (res.confidence, "confidence w", "gray"),
        (res.t_final, "t_hat (regularized)", "gray"),
        (res.dehazed, "dehazed J (adjust)", None),
    ]
    fig, ax = plt.subplots(1, len(panels), figsize=(20, 6))
    for a, (im, name, cmap) in zip(ax, panels):
        a.imshow(np.clip(im, 0, 1), cmap=cmap, vmin=0, vmax=1)
        a.set_title(name)
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
