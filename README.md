# Non-Local Image Dehazing（媒体计算课程大作业 第 13 题）

基于 Berman, Treibitz, Avidan, *Non-Local Image Dehazing*, CVPR 2016 的单幅图像去雾，用 Python 实现。算法说明与实验计划见 [REPORT.md](REPORT.md)。

> 当前状态：只搭好了项目框架，函数都还没有实现（会抛出 `NotImplementedError`）。

## 目录结构

```
dehaze/                 算法实现
  config.py             参数配置（默认值来自论文与作者代码）
  preprocess.py         步骤 1：读图、可选加噪声、gamma 校正、RGB 坐标平移
  sphere.py             步骤 2：球面采样点（Fibonacci 格点 / 备用 TR1000.txt）
  haze_lines.py         步骤 2：KD-Tree 分类、初始透射率、截断
  confidence.py         步骤 3：置信度 data_term_weight（转写自作者 MATLAB 代码）
  regularization.py     步骤 3：构造 W 与 L，求解正则化
  dehaze.py             步骤 4：去雾与对比度拉伸
  metrics.py            步骤 4：误差指标与天空掩膜
  pipeline.py           串联步骤 1–4 的完整流程
scripts/
  run_single.py         对单张图像去雾并保存结果
  noise_experiment.py   噪声鲁棒性实验
tests/                  单元测试
pictures/               测试图像
reference/              作者资料备份（不纳入版本管理）
```

## 环境

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## 运行（实现完成后）

```
python -m scripts.run_single --image pictures/forest_hazed.png --airlight R G B --out results/forest
python -m scripts.noise_experiment --image pictures/city_hazed.png --airlight R G B --out results/noise_city
python -m pytest tests
```

## 第三方资源

- 球面采样点：自行生成的 Fibonacci 格点（Á. González, *Mathematical Geosciences*, 2010）；作者的 `TR1000.txt` 仅作备用。
- 置信度 `data_term_weight` 及若干工程处理转写自作者官方实现 [danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing)，详见 REPORT.md 第 4.7.5、4.7.6、4.8 节。
- 依赖库：NumPy、SciPy（KD-Tree、稀疏矩阵与求解）、Pillow（图像读写）、Matplotlib（绘图）、pytest（测试）。
