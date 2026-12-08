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

# 补充说明：
# - 不带参数直接运行 `python -m scripts.noise_experiment`，会对 pictures/ 下的两张测试图依次做实验，
#   结果保存在 results/noise/<图片名>/；--airlight 不给时使用临时估计（见 scripts/common.py）。
# - --airlight 可以写成一个色号（"#F6F4FE"，带 # 时要加引号，也可省略 #）或三个 (0, 1] 的小数 R G B。
# - τ 已定为 0.2（DehazeConfig.sky_tau），另外默认计算 0.15、0.25 作为对比（REPORT 6.3）。
# - 默认在论文的三档噪声之外再加一档 0.1，用来观察失效（REPORT 6.2）。
# - 除最终去雾图外，还统计拉伸前的 Ĵ（dehazed_raw），以及"用 t̂₀ 还原加噪图"的结果，
#   用于区分噪声来自 1/t̂ 放大还是来自透射率估计（REPORT 6.5 第 3 点）。

import argparse
import csv
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dehaze.config import DehazeConfig  # noqa: E402
from dehaze.dehaze import inverse_gamma, recover_radiance  # noqa: E402
from dehaze.metrics import l1_error, psnr, sky_mask  # noqa: E402
from dehaze.pipeline import DehazeResult, run_dehazing  # noqa: E402
from dehaze.preprocess import gamma_correct, load_image  # noqa: E402
from scripts.common import resolve_airlight, save_result_images  # noqa: E402

NOISE_LEVELS = (0.0, 0.01, 0.025, 0.05)
"""论文使用的噪声标准差（图像取值 [0, 1]）；0 为无噪声基准。可再加一档更大的观察失效。"""

SEEDS = (0, 1, 2)
"""每个噪声等级重复运行的随机种子。"""

DEFAULT_IMAGES = ("pictures/city_hazed.png", "pictures/forest_hazed.png")
EXTRA_LEVELS = (0.1,)
METRICS = (
    "L1_t_clipped",     # t̃_LB 相对 t̃_LB,0：正则化之前的稳定性
    "L1_t",             # t̂ 相对 t̂₀
    "L1_J",             # 最终去雾图（含对比度拉伸）
    "L1_J_raw",         # 拉伸前的去雾图
    "L1_J_raw_fixedT",  # 用 t̂₀ 还原加噪图（拉伸前），只反映 1/t̂ 对噪声的放大
    "PSNR_J",
    "PSNR_J_raw",
    "mean_confidence",  # 区域内 data_term_weight 的平均值
)


def parse_args() -> argparse.Namespace:
    defaults = DehazeConfig()
    p = argparse.ArgumentParser(description="Non-Local Image Dehazing：噪声鲁棒性实验（方式 A）")
    p.add_argument("--image", nargs="+", default=list(DEFAULT_IMAGES), help="一张或多张有雾图像")
    p.add_argument("--airlight", nargs="+", metavar="COLOR", default=None,
                   help="大气光 A（只能和单张 --image 一起用）：一个色号（如 \"#F6F4FE\"）或三个 (0, 1] "
                        "的小数 R G B；不给时每张图使用临时估计")
    p.add_argument("--out", default="results/noise", help="输出根目录，每张图一个子目录")
    p.add_argument("--sigmas", type=float, nargs="+",
                   default=[s for s in NOISE_LEVELS if s > 0] + list(EXTRA_LEVELS),
                   help="噪声标准差（不含 0）")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="随机种子")
    p.add_argument("--taus", type=float, nargs="+",
                   default=[0.15, defaults.sky_tau, 0.25], help="天空掩膜阈值（第一个之外用于对比）")
    args = p.parse_args()
    if args.airlight is not None and len(args.image) != 1:
        p.error("--airlight 只能和单张 --image 一起使用")
    return args


def region_masks(t_hat_ref: np.ndarray, taus: List[float]) -> Dict[str, Optional[np.ndarray]]:
    """统计区域：全图（None）以及每个 τ 下的非天空区域。"""
    regions: Dict[str, Optional[np.ndarray]] = {"full": None}
    for tau in taus:
        regions[f"nonsky_tau{tau:g}"] = ~sky_mask(t_hat_ref, tau)
    return regions


def evaluate(res: DehazeResult, ref: DehazeResult, J_raw_fixed_t: np.ndarray,
             mask: Optional[np.ndarray]) -> Dict[str, float]:
    """一次加噪运行相对参考的各项指标。"""
    assert res.dehazed_raw is not None and ref.dehazed_raw is not None
    conf = res.confidence if mask is None else res.confidence[mask]
    return {
        "L1_t_clipped": l1_error(res.t_clipped, ref.t_clipped, mask),
        "L1_t": l1_error(res.t_final, ref.t_final, mask),
        "L1_J": l1_error(res.dehazed, ref.dehazed, mask),
        "L1_J_raw": l1_error(res.dehazed_raw, ref.dehazed_raw, mask),
        "L1_J_raw_fixedT": l1_error(J_raw_fixed_t, ref.dehazed_raw, mask),
        "PSNR_J": psnr(res.dehazed, ref.dehazed, mask),
        "PSNR_J_raw": psnr(res.dehazed_raw, ref.dehazed_raw, mask),
        "mean_confidence": float(np.mean(conf)),
    }


def save_mask_overlays(img: np.ndarray, t_hat_ref: np.ndarray, taus: List[float], path: str) -> None:
    """把各 τ 的天空掩膜（红色）叠加在原图上，供人工检查（只看，不手动修改）。"""
    fig, ax = plt.subplots(1, len(taus), figsize=(4 * len(taus), 6))
    ax = np.atleast_1d(ax)
    for a, tau in zip(ax, taus):
        m = sky_mask(t_hat_ref, tau)
        ov = img.copy()
        ov[m] = 0.5 * ov[m] + 0.5 * np.array([1.0, 0.0, 0.0])
        a.imshow(np.clip(ov, 0, 1))
        a.set_title(f"tau={tau:g}  sky {100 * m.mean():.1f}%")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def save_comparison(rows: List[tuple], path: str) -> None:
    """对比大图：每行一个噪声等级，列为输入、t̃_LB、t̂、Ĵ（REPORT 6.4）。"""
    cols = ("input I", "t_LB (clipped initial)", "t_hat", "dehazed J")
    fig, ax = plt.subplots(len(rows), 4, figsize=(14, 5 * len(rows)))
    ax = np.atleast_2d(ax)
    for r, (sigma, res) in enumerate(rows):
        ims = (res.input_image, res.t_clipped, res.t_final, res.dehazed)
        for c, im in enumerate(ims):
            cmap = "gray" if im.ndim == 2 else None
            ax[r, c].imshow(np.clip(im, 0, 1), cmap=cmap, vmin=0, vmax=1)
            ax[r, c].set_title(f"sigma={sigma:g}  {cols[c]}")
            ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=60)
    plt.close(fig)


def summarize(records: List[dict]) -> List[dict]:
    """按 (σ, 区域) 汇总各指标的平均值与标准差（跨随机种子）。"""
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for rec in records:
        groups[(rec["sigma"], rec["region"])].append(rec)
    out = []
    for (sigma, region), recs in sorted(groups.items()):
        row = {"sigma": sigma, "region": region, "n_seeds": len(recs)}
        for m in METRICS:
            vals = np.array([rec[m] for rec in recs], dtype=np.float64)
            row[f"{m}_mean"] = float(vals.mean())
            row[f"{m}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def write_csv(path: str, rows: List[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_error_plot(summary: List[dict], regions: List[str], path: str, title: str) -> None:
    """折线图：横轴 σ_n，纵轴误差（σ = 0 时误差为 0），误差棒为跨种子的标准差。"""
    panels = (("L1_t_clipped", "L1 of t_LB"), ("L1_t", "L1 of t_hat"),
              ("L1_J_raw", "L1 of J (before adjust)"), ("L1_J_raw_fixedT", "L1 of J with fixed t_hat0"))
    fig, ax = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4))
    for a, (metric, label) in zip(ax, panels):
        for region in regions:
            rows = [r for r in summary if r["region"] == region]
            x = [0.0] + [r["sigma"] for r in rows]
            y = [0.0] + [r[f"{metric}_mean"] for r in rows]
            e = [0.0] + [r[f"{metric}_std"] for r in rows]
            a.errorbar(x, y, yerr=e, marker="o", capsize=3, label=region)
        a.set_xlabel("noise sigma")
        a.set_title(label)
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def run_one_image(image_path: str, airlight, args: argparse.Namespace) -> None:
    config = DehazeConfig()
    name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)

    img = load_image(image_path)
    A, source = resolve_airlight(img, airlight)
    print(f"== {image_path}: A = {np.round(A, 3)} ({source})", flush=True)
    with open(os.path.join(out_dir, "airlight.txt"), "w", encoding="utf-8") as f:
        f.write(f"A = {A[0]:.6f} {A[1]:.6f} {A[2]:.6f}\nsource = {source}\n")

    # 1. 无噪声参考
    t0 = time.perf_counter()
    ref = run_dehazing(img, A, config)
    print(f"   reference (sigma=0): {time.perf_counter() - t0:.1f} s", flush=True)
    save_result_images(ref, os.path.join(out_dir, "sigma_0"))

    # 2. 天空掩膜（只由无噪声结果计算一次，所有噪声等级共用）
    regions = region_masks(ref.t_final, args.taus)
    save_mask_overlays(img, ref.t_final, args.taus, os.path.join(out_dir, "sky_masks.png"))

    # 3–4. 各噪声等级 × 各随机种子
    records: List[dict] = []
    comparison_rows: List[tuple] = [(0.0, ref)]
    for sigma in args.sigmas:
        for seed in args.seeds:
            t0 = time.perf_counter()
            res = run_dehazing(img, A, config, noise_sigma=sigma, noise_seed=seed)
            # 用 t̂₀ 还原同一张加噪图：只剩 1/t̂ 对噪声的放大，不含透射率估计的变化
            img_corr = gamma_correct(res.input_image, config.gamma)
            J_fixed = inverse_gamma(
                recover_radiance(img_corr, ref.t_final, A, config.leave_haze, config.trans_min),
                config.gamma,
            )
            for region, mask in regions.items():
                rec = {"image": name, "sigma": sigma, "seed": seed, "region": region}
                rec.update(evaluate(res, ref, J_fixed, mask))
                records.append(rec)
            if seed == args.seeds[0]:
                save_result_images(res, os.path.join(out_dir, f"sigma_{sigma:g}_seed{seed}"))
                comparison_rows.append((sigma, res))
            full = records[-len(regions)]
            print(f"   sigma={sigma:g} seed={seed}: {time.perf_counter() - t0:.1f} s  "
                  f"L1_t={full['L1_t']:.4f}  L1_J_raw={full['L1_J_raw']:.4f}", flush=True)

    # 5. 保存表格和图
    summary = summarize(records)
    write_csv(os.path.join(out_dir, "errors_per_run.csv"), records)
    write_csv(os.path.join(out_dir, "errors_summary.csv"), summary)
    save_comparison(comparison_rows, os.path.join(out_dir, "comparison.png"))
    main_region = f"nonsky_tau{config.sky_tau:g}"
    plot_regions = ["full"] + ([main_region] if main_region in regions else [])
    save_error_plot(summary, plot_regions, os.path.join(out_dir, "errors_vs_sigma.png"),
                    f"{name}: error vs noise (reference = sigma 0)")

    print(f"   summary ({' / '.join(plot_regions)}), mean over seeds:")
    for row in summary:
        if row["region"] in plot_regions:
            print(f"     sigma={row['sigma']:<6g} {row['region']:<16} "
                  f"L1_tLB={row['L1_t_clipped_mean']:.4f}  L1_t={row['L1_t_mean']:.4f}  "
                  f"L1_J={row['L1_J_mean']:.4f}  L1_J_raw={row['L1_J_raw_mean']:.4f}  "
                  f"L1_J_raw_fixedT={row['L1_J_raw_fixedT_mean']:.4f}  PSNR_J_raw={row['PSNR_J_raw_mean']:.2f}")
    print(f"   saved to {out_dir}", flush=True)


def main() -> None:
    args = parse_args()
    for image_path in args.image:
        run_one_image(image_path, args.airlight, args)


if __name__ == "__main__":
    main()
