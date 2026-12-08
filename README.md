# Non-Local Image Dehazing（媒体计算课程大作业 第 13 题）

基于 Berman, Treibitz, Avidan, *Non-Local Image Dehazing*（CVPR 2016）的单幅图像去雾，用 Python 实现。给定一张有雾图像和大气光 $\mathbf{A}$，程序用 haze-line 先验估计每个像素的透射率，经置信度加权的空间正则化后反解出无雾图像，并提供噪声鲁棒性实验和分步演示 notebook。

- 算法分析、实现说明和实验结果：[report/REPORT.md](report/REPORT.md)
- 分步演示：[demo/demo.ipynb](demo/demo.ipynb)

## 目录结构

```
dehaze/                   算法实现（核心包）
  config.py               全部参数及默认值（来自论文与作者代码）
  preprocess.py           读图/存图、加噪声、gamma 校正、RGB 坐标平移到大气光
  sphere.py               单位球面采样点（自生成 Fibonacci 格点 / 备用 TR1000.txt）
  haze_lines.py           KD-Tree 分类、初始透射率、物理下界与截断
  confidence.py           置信度 data_term_weight（转写自作者 MATLAB 代码）
  regularization.py       构造 W 与 L，求解空间正则化
  dehaze.py               去雾公式、逆 gamma、对比度拉伸
  metrics.py              天空掩膜、L1 误差、PSNR
  pipeline.py             run_dehazing：串联以上全部步骤，返回所有中间结果
scripts/
  common.py               脚本共用：大气光（色号/小数）解析、临时估计、保存结果图
  run_single.py           单张图像去雾
  noise_experiment.py     噪声鲁棒性实验（一键运行）
demo/
  demo.ipynb              分步演示：每一步的中间结果图 + 解说
  results/                demo 产生的图片（运行后生成）
pictures/                 测试图像 city_hazed.png、forest_hazed.png
report/
  REPORT.md               课程报告：论文分析、代码实现、实验结果与分析
  figures/                报告引用的图片
results/                  脚本输出（运行后生成）
reference/                作者资料备份（TR1000.txt，不纳入版本管理）
```

`results/`、`demo/results/`、`tests/`、`reference/`、`pdf/` 在 `.gitignore` 中，不纳入版本管理。

## 环境

需要 Python 3.10 及以上（开发时使用 Python 3.15、NumPy 2.5、SciPy 1.18）。

```
python -m venv .venv
.venv\Scripts\activate          # Windows；Linux / macOS 用 source .venv/bin/activate
pip install -r requirements.txt
```

依赖：NumPy、SciPy（KD-Tree、稀疏矩阵与求解、连通区域标记）、Pillow（图像读写）、Matplotlib（绘图）、pytest（测试）、ipykernel（运行 notebook）。

以下命令都在**项目根目录**执行。

## 运行方法

### 1. 单张图像去雾

```
python -m scripts.run_single --image pictures/forest_hazed.png --airlight "#F6F4FE"
```

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--image` | 有雾图像路径 | `pictures/forest_hazed.png` |
| `--airlight` | 大气光 $\mathbf{A}$：一个色号（`"#F6F4FE"` 或 `F6F4FE`），或三个 $(0, 1]$ 的小数 `R G B` | 不给时用临时估计（见下文） |
| `--out` | 输出目录 | `results/<图片名>` |
| `--gamma` | gamma 校正指数 | 1.0 |
| `--lambda` | 正则化权重 $\lambda$ | 0.1 |
| `--sphere` | 球面采样点来源：`fibonacci` 或 `tr1000` | `fibonacci` |
| `--leave-haze` | 保留雾的系数（1 为完全去雾） | 1.06 |

输出：输入图、初始透射率 `t_initial.png`、物理下界 `t_lower_bound.png`、截断后 `t_clipped.png`、置信度 `confidence.png`、最终透射率 `t_final.png`（及数值 `t_final.npy`）、拉伸前后的去雾图 `dehazed_raw.png` / `dehazed.png`、五联总览图 `overview.png`，以及记录所用 $\mathbf{A}$ 的 `airlight.txt`。

每张约 70 万像素的图运行约 7–8 秒，其中约 7 秒是正则化的稀疏方程求解。

### 2. 噪声鲁棒性实验

```
python -m scripts.noise_experiment
```

不带参数时对 `pictures/` 下的两张测试图依次实验（约 4 分钟）：噪声 $\sigma_n = 0.01, 0.025, 0.05, 0.1$，随机种子 0、1、2，以无噪声结果为参考，统计全图和非天空区域（天空掩膜 $\hat{t}_0 < \tau$，$\tau = 0.15, 0.2, 0.25$）的误差。

| 参数 | 说明 |
|---|---|
| `--image` | 一张或多张图像 |
| `--airlight` | 大气光（只能和单张 `--image` 一起用），格式同上 |
| `--sigmas`、`--seeds`、`--taus` | 噪声等级、随机种子、天空掩膜阈值 |
| `--out` | 输出根目录，默认 `results/noise` |

输出（`results/noise/<图片名>/`）：`errors_per_run.csv`（每次运行）、`errors_summary.csv`（跨种子的平均值 ± 标准差）、`comparison.png`（各噪声等级的输入、$\tilde{t}_{LB}$、$\hat{t}$、$\hat{\mathbf{J}}$）、`errors_vs_sigma.png`（误差随噪声变化）、`sky_masks.png`（天空掩膜叠加图），以及每档噪声的中间结果图。

### 3. 分步演示 notebook

在 VS Code 中打开 [demo/demo.ipynb](demo/demo.ipynb)，内核选择项目的 `.venv`，从上到下逐块运行。参数单元中：

```python
IMAGE = "pictures/forest_hazed.png"   # 或 "pictures/city_hazed.png"
AIRLIGHT = None                        # 色号，例如 "#F6F4FE"；None 表示临时估计
```

色号写法可配合 VS Code 的调色盘插件选色。notebook 依次展示坐标平移、球面采样与 haze-line 分组、初始透射率与下界、置信度、正则化、去雾、调整 $\mathbf{A}$ 的影响和噪声小实验，完整运行约 1 分钟，图片保存到 `demo/results/<图片名>/`。

## 关于大气光 $\mathbf{A}$

$\mathbf{A}$ 作为可调输入。不指定时，程序使用**临时估计**：灰度最亮的 0.1% 像素的平均颜色。这只是一个简单的启发式方法，不是论文的方法。终端输出和 `airlight.txt` 会注明 $\mathbf{A}$ 的来源和对应色号。两张测试图的临时估计为：

| 图像 | 临时估计 $\mathbf{A}$ | 色号 |
|---|---|---|
| `city_hazed.png` | (0.855, 0.867, 0.894) | `#DADDE4` |
| `forest_hazed.png` | (0.965, 0.958, 0.998) | `#F6F4FE` |

命令行中色号带 `#` 时要加引号（`#` 之后可能被 shell 当成注释），也可以省略 `#`。

## 第三方资源与引用

- 论文：D. Berman, T. Treibitz, S. Avidan, *Non-Local Image Dehazing*, CVPR 2016。
- 球面采样点：自行生成的 Fibonacci 格点，方法见 Á. González, *Measurement of Areas on a Sphere Using Fibonacci and Latitude–Longitude Lattices*, Mathematical Geosciences 42(1), 2010。作者的 `TR1000.txt` 仅作备用和对比。
- 作者官方实现 [danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing)（仅限非商业用途）：按作业要求，置信度 `data_term_weight` 转写自 `non_local_dehazing.m`；灰度引导的平滑权重、置信度归一化、顶行边界条件、透射率截断、`leave_haze`、gamma 校正和 `adjust` 对比度拉伸等工程处理照搬自 `non_local_dehazing.m`、`wls_optimization.m`、`adjust.m`。其余流程为自行实现，具体对应关系见 [report/REPORT.md](report/REPORT.md) 第 1.4 节和第 2 部分。
- 第三方库只用于最近邻查询（`scipy.spatial.KDTree`）、稀疏线性方程求解（`scipy.sparse.linalg.spsolve`）、连通区域标记（`scipy.ndimage.label`）、数组运算、图像读写和绘图。
