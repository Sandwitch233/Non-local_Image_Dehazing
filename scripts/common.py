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


def hex_to_rgb(hex_str: str) -> np.ndarray:
    """色号 "#RRGGBB"（或简写 "#RGB"，# 可省略）→ [0, 1] 的 RGB 数组，A_c = 十六进制值 / 255。"""
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"色号格式应为 #RRGGBB，实际为 {hex_str!r}")
    try:
        values = [int(s[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        raise ValueError(f"色号中含有非十六进制字符：{hex_str!r}") from None
    return np.array(values, dtype=np.float64) / 255.0


def rgb_to_hex(rgb: Sequence[float]) -> str:
    """[0, 1] 的 RGB → 色号 "#RRGGBB"（四舍五入到 8 位）。"""
    v = np.clip(np.round(np.asarray(rgb, dtype=np.float64) * 255), 0, 255).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*v)


def parse_airlight(values: Sequence[str]) -> np.ndarray:
    """解析 --airlight：一个色号（"#F6F4FE" 或 "F6F4FE"），或三个 (0, 1] 之间的小数（R G B）。"""
    if len(values) == 1:
        A = hex_to_rgb(values[0])
    elif len(values) == 3:
        try:
            A = np.array([float(v) for v in values], dtype=np.float64)
        except ValueError:
            raise ValueError(f"--airlight 的三个值应为小数，实际为 {list(values)}") from None
        if np.any(A > 1):
            raise ValueError(f"--airlight 的三个小数应在 (0, 1] 之间，实际为 {list(values)}")
    else:
        raise ValueError(f"--airlight 应为一个色号或三个小数，实际给了 {len(values)} 个值")
    if np.any(A <= 0):
        raise ValueError(f"大气光的三个通道都必须 > 0（作分母），实际为 {list(values)}")
    return A


def resolve_airlight(
    img: np.ndarray, airlight: Optional[Sequence[str]]
) -> Tuple[np.ndarray, str]:
    """返回 (A, 来源说明，含色号)。给了 airlight（色号或 R G B）就用它，否则用临时估计。"""
    if airlight is not None:
        A = parse_airlight(airlight)
        return A, f"user, {rgb_to_hex(A)}"
    A = temporary_airlight(img)
    return A, f"temporary (brightest 0.1% pixels), {rgb_to_hex(A)}"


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
