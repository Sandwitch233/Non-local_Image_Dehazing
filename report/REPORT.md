# 基于 Non-Local Image Dehazing 的单幅图像去雾

> 媒体计算课程大作业 第 13 题
> 参考论文：D. Berman, T. Treibitz, S. Avidan, *Non-Local Image Dehazing*, CVPR 2016


# 第一部分 论文分析

## 1.1 要解决的问题

### 1.1.1 雾天成像模型

把图像看成从像素位置到颜色的函数：$\mathbf{x}$ 是像素坐标（第几行第几列），$\mathbf{I}(\mathbf{x})$ 是该像素的 RGB 颜色，即三维向量；代码中 $\mathbf{I}$ 是 $H \times W \times 3$ 的数组，$\mathbf{I}(\mathbf{x})$ 对应 `I[row, col, :]`。下标 $c \in \{R, G, B\}$ 表示颜色通道，$I_c$ 是向量 $\mathbf{I}$ 的一个分量。

论文采用的雾天成像模型（式 1、式 2）为

$$
\mathbf{I}(\mathbf{x}) = t(\mathbf{x})\,\mathbf{J}(\mathbf{x}) + \big[1 - t(\mathbf{x})\big]\,\mathbf{A},
\qquad
t(\mathbf{x}) = e^{-\beta\, d(\mathbf{x})}
\tag{1, 2}
$$

| 符号 | 含义 | 维度 | 已知 / 未知 |
|---|---|---|---|
| $\mathbf{I}(\mathbf{x})$ | 有雾照片的颜色 | RGB 三个数 | 已知（输入） |
| $\mathbf{J}(\mathbf{x})$ | 无雾时的真实颜色 | RGB 三个数 | 未知（要求的输出） |
| $t(\mathbf{x})$ | 透射率：物体的光穿过雾到达相机的比例，$0 \le t \le 1$ | 一个数 | 未知（要估计） |
| $\mathbf{A}$ | 大气光：雾本身的颜色，全图共用 | RGB 三个数 | 作为可调输入 |
| $d(\mathbf{x})$、$\beta$ | 物体到相机的距离、雾的浓度 | 各一个数 | 不需要求 |

式 1 说明相机收到的光是两部分的加权和：物体本身的光穿过雾后剩下 $t$ 的比例；雾把天光散射进视线，占剩下的 $1 - t$。所以有雾颜色就是 $\mathbf{J}$ 与 $\mathbf{A}$ 按 $t : (1 - t)$ 的混合。例如红砖 $\mathbf{J} = (0.6,\ 0.2,\ 0.1)$、灰白色的雾 $\mathbf{A} = (0.9,\ 0.9,\ 0.9)$、$t = 0.3$ 时，$\mathbf{I} = (0.81,\ 0.69,\ 0.66)$，是发白的淡红色。式 2 说明 $t$ 只由距离决定，距离越远 $t$ 越小，所以透射率图本质上就是一张深度图，算法只需求 $t$。


### 1.1.2 问题的输入、输出与困难

- **输入**：有雾图像 $\mathbf{I}$（$H \times W \times 3$）和大气光 $\mathbf{A}$（RGB 向量，可调）。
- **输出**：初始透射率 $\tilde{t}$、最终透射率 $\hat{t}$（$H \times W$）和去雾图像 $\hat{\mathbf{J}}$（$H \times W \times 3$）。
- **可调参数**：主要是 $\mathbf{A}$；其余参数（球面采样点数 1000、正则化权重 $\lambda = 0.1$ 等）取论文和作者代码的默认值。

**难点：** 每个像素已知 3 个数（$\mathbf{I}$ 的 RGB），未知 4 个数（$\mathbf{J}$ 的 RGB 和 $t$），3 个方程解不出 4 个未知数。而且"物体本来就是灰白色"和"物体被雾盖成了灰白色"在单个像素上无法区分。只要求出 $t$，$\mathbf{J}$ 就能由式 1 一步反解，所以整个问题的核心是**估计 $t$**，这需要额外的先验假设。

## 1.2 解决思路：haze-line 先验

**观察：** 一张无雾图像只需几百种颜色就能很好地近似。作者在 BSDS300 数据集上用 K-means 把每张图量化到 500 色，PSNR 在 36.6–52.6 dB 之间，肉眼几乎看不出差别。

**推论：** 同一种颜色的像素（例如所有树干）散布在整幅图中，离相机的距离各不相同。加雾后它们的 $t$ 不同、观测颜色不同，但在 RGB 空间中都落在从 $\mathbf{J}$ 指向 $\mathbf{A}$ 的一条直线上，这就是 **haze-line**。把式 1 两边减去 $\mathbf{A}$：

$$
\mathbf{I}_A(\mathbf{x}) \overset{\text{def}}{=} \mathbf{I}(\mathbf{x}) - \mathbf{A} = t(\mathbf{x})\,\big[\mathbf{J}(\mathbf{x}) - \mathbf{A}\big]
\tag{3, 4}
$$

相当于把 RGB 坐标原点挪到 $\mathbf{A}$。于是：

- $\mathbf{I}_A$ 的**方向**等于 $\mathbf{J} - \mathbf{A}$ 的方向，**与 $t$ 无关**，可以用来给像素分组；
- $\mathbf{I}_A$ 的**长度** $r = \lVert \mathbf{I}_A \rVert = t\,\lVert \mathbf{J} - \mathbf{A} \rVert$，**与 $t$ 成正比**，可以用来求 $t$。

直观地说，从 $\mathbf{A}$ 指向 $\mathbf{J}$ 画一根箭头：$t = 1$ 时像素颜色在箭头尖，$t = 0.5$ 在中点，$t = 0$ 缩回 $\mathbf{A}$。同一真实颜色的像素不论远近都在同一根箭头上。

## 1.3 详细计算步骤

| 步骤 | 输入 → 输出 | 依据 |
|---|---|---|
| 1 平移并分离方向与长度 | $\mathbf{I}, \mathbf{A} \to r$、单位方向 | 式 3–5 |
| 2 按方向分组 | 方向 → haze-line 编号 | 同一 $\mathbf{J}$ 的像素方向相同 |
| 3 初始透射率 | $r$、编号 $\to \tilde{t}$ | 式 8–12：每条线上离 $\mathbf{A}$ 最远的像素无雾 |
| 4 物理下界截断 | $\tilde{t} \to \tilde{t}_{LB}$ | 式 13–14：$\mathbf{J} \ge 0$ |
| 5 空间正则化 | $\tilde{t}_{LB}$、置信度、$\mathbf{I} \to \hat{t}$ | 式 15：$t$ 分段平滑 |
| 6 去雾 | $\hat{t}, \mathbf{I}, \mathbf{A} \to \hat{\mathbf{J}}$ | 式 16：式 1 反解 |

### 步骤 1：坐标平移

对每个像素计算 $\mathbf{I}_A = \mathbf{I} - \mathbf{A}$，长度 $r(\mathbf{x}) = \lVert \mathbf{I}(\mathbf{x}) - \mathbf{A} \rVert$。论文用球坐标 $[r, \theta, \phi]$ 表示（式 5）；实现时直接用单位向量 $\mathbf{I}_A / r$ 表示方向，它是单位球面上的一个点。

### 步骤 2：按方向分组

1. 在单位球面上**均匀**撒 1000 个点，每个点代表一个方向，即一条候选 haze-line。这些点与图像无关，可预先生成。
2. 用这 1000 个点建一棵 KD-Tree。
3. 每个像素用自己的单位方向查询最近的采样点，得到 haze-line 编号。

不在 $(\theta, \phi)$ 上直接均匀分格，是因为那样格子会在两极附近挤在一起；不用 K-means，是因为太慢，而 KD-Tree 查询的耗时与像素数成线性关系。1000 是上限，很多方向在一张图中没有像素落入。

### 步骤 3：初始透射率（式 8–12）

在同一条 haze-line 上，$\lVert \mathbf{J} - \mathbf{A} \rVert$ 是常数，所以 $r(\mathbf{x}) = t(\mathbf{x})\,\lVert \mathbf{J} - \mathbf{A} \rVert$ 与 $t$ 成正比，$t = 1$ 时取最大值 $r_{\max} = \lVert \mathbf{J} - \mathbf{A} \rVert$，于是 $t = r / r_{\max}$。$\mathbf{J}$ 未知，论文的关键假设是**每条 haze-line 上离 $\mathbf{A}$ 最远的像素无雾**：

$$
\hat{r}_{\max}(\mathbf{x}) = \max_{\mathbf{x} \in H} \{ r(\mathbf{x}) \},
\qquad
\tilde{t}(\mathbf{x}) = \frac{r(\mathbf{x})}{\hat{r}_{\max}(\mathbf{x})}
\tag{11, 12}
$$


**难点：$\hat{r}_{\max}$ 不是预先算好的，$\tilde{t}$ 也不是最终结果。** 预先生成、与图像无关的只有球面采样点。$\hat{r}_{\max}$ 依赖当前图像的像素和 $\mathbf{A}$，必须遍历两遍：先把**所有**像素分完组，再在每组内取最大 $r$，最后回到每个像素算 $\tilde{t}$。$\mathbf{A}$ 一变，所有方向和长度都变，整个流程要重算。另外，"最远的点无雾"并不总成立：有的线像素很少，有的线上根本没有无雾像素（如天空），有的线上像素都在相近距离、$r$ 变化很小。直接用 $\tilde{t}$ 去雾会有明显噪声和错误，所以还需要步骤 4、5。

### 步骤 4：物理下界截断（式 13–14）

$\tilde{t}$ 估得太小，意味着认为雾太多，去雾时减掉过多，$\mathbf{J}$ 的某些通道会变成负数。对每个通道 $c$，$I_c = t\,J_c + (1 - t)\,A_c$，其中物体贡献 $t\,J_c \ge 0$，所以雾的贡献不能超过观测值：

$$
(1 - t)\,A_c \le I_c
\quad \Longrightarrow \quad
t \ge 1 - \frac{I_c}{A_c}
$$

三个通道都要满足，取最严格的一个：

$$
t_{LB}(\mathbf{x}) = 1 - \min_{c \in \{R, G, B\}} \left\{ \frac{I_c(\mathbf{x})}{A_c} \right\},
\qquad
\tilde{t}_{LB}(\mathbf{x}) = \max\big\{ \tilde{t}(\mathbf{x}),\ t_{LB}(\mathbf{x}) \big\}
\tag{13, 14}
$$



### 步骤 5：空间正则化（式 15）

**为什么要让 $t$ 平滑：** $t$ 只由距离决定，同一物体表面相邻点的距离几乎相同，所以 $t$ 在物体内部应当平滑，只在物体边界处跳变。而 $\tilde{t}_{LB}$ 是逐像素估计的，同一片草地的草叶有亮有暗，会被分到不同的 haze-line，$\tilde{t}$ 一块高一块低。目标是：在尽量相信 $\tilde{t}_{LB}$ 的前提下抹平不合理的起伏，同时保留真正的物体边界。

**能量函数：** 目标是使能量最低，可理解为“扣分”函数。

$$
E(\hat{t}) =
\underbrace{\sum_{\mathbf{x}} w(\mathbf{x})\,\big[\hat{t}(\mathbf{x}) - \tilde{t}_{LB}(\mathbf{x})\big]^2}_{\text{数据项：偏离原估计要扣分}}
+ \lambda
\underbrace{\sum_{\mathbf{x}} \sum_{\mathbf{y} \in N_{\mathbf{x}}} \frac{\big[\hat{t}(\mathbf{x}) - \hat{t}(\mathbf{y})\big]^2}{\lVert \mathbf{I}(\mathbf{x}) - \mathbf{I}(\mathbf{y}) \rVert^2}}_{\text{平滑项：相邻像素不同要扣分}}
\tag{15}
$$

- $w(\mathbf{x})$ 是置信度。论文写作 $1/\sigma^2(\mathbf{x})$，$\sigma$ 为像素所在 haze-line 上 $\tilde{t}_{LB}$ 的标准差；本项目按作业要求使用作者代码的 `data_term_weight`（见 1.4.1）。$w$ 大的像素改动它要多扣分，$w$ 小的像素几乎可以随意改动，由邻居决定。
- $N_{\mathbf{x}}$ 是上下左右 4 个邻居。分母是相邻像素的颜色差：颜色很像（很可能是同一物体）时分母小，$t$ 不同就要重罚；颜色差很大（很可能是物体边界）时分母大，允许跳变。**哪里该平滑由原图颜色决定。**
- $\lambda$ 越大结果越平滑，论文取 0.1。

**求解：矩阵 $W$ 与 $L$。** 令 $E$ 对每个 $\hat{t}(\mathbf{x})$ 的偏导数为 0，得到

$$
\hat{t}(\mathbf{x}) =
\frac{w(\mathbf{x})\,\tilde{t}_{LB}(\mathbf{x}) + \lambda \sum_{\mathbf{y} \in N_{\mathbf{x}}} s_{\mathbf{x}\mathbf{y}}\,\hat{t}(\mathbf{y})}
{w(\mathbf{x}) + \lambda \sum_{\mathbf{y} \in N_{\mathbf{x}}} s_{\mathbf{x}\mathbf{y}}},
\qquad
s_{\mathbf{x}\mathbf{y}} = \frac{1}{\lVert \mathbf{I}(\mathbf{x}) - \mathbf{I}(\mathbf{y}) \rVert^2 + \varepsilon}
$$

即每个像素的最终值是"自己的估计"和"邻居的值"的加权平均。全图写成矩阵形式：

$$
(W + \lambda L)\,\hat{\mathbf{t}} = W\,\tilde{\mathbf{t}}_{LB}
$$

把 $H \times W$ 的图按行展开成长度 $N = HW$ 的向量（第 $r$ 行第 $c$ 列的编号 $i = rW + c$）。$W$ 是对角矩阵，对角元为各像素的置信度；$L$ 是图拉普拉斯矩阵：

$$
L_{ij} =
\begin{cases}
\displaystyle\sum_{k \in N_i} s_{ik}, & i = j \\[1.5ex]
-s_{ij}, & i \ne j \text{ 且 } i, j \text{ 相邻} \\[1ex]
0, & \text{其他}
\end{cases}
$$

以 2×2 图像为例，相邻对 $(0,1), (0,2), (1,3), (2,3)$ 的权重为 $a, b, c, d$：

$$
L =
\begin{bmatrix}
a+b & -a & -b & 0 \\
-a & a+c & 0 & -c \\
-b & 0 & b+d & -d \\
0 & -c & -d & c+d
\end{bmatrix}
$$

$L$ 对称、每行之和为 0、常数向量乘 $L$ 为零向量（全图同一个 $t$ 不受平滑惩罚），每行最多 5 个非零元，是稀疏矩阵，使用稀疏矩阵求解器。

### 步骤 6：去雾（式 16）

由式 1 反解：

$$
\hat{\mathbf{J}}(\mathbf{x}) = \frac{\mathbf{I}(\mathbf{x}) - \big[1 - \hat{t}(\mathbf{x})\big]\,\mathbf{A}}{\hat{t}(\mathbf{x})}
\tag{16}
$$

$\hat{t}$ 很小时除法会放大噪声，需要给 $\hat{t}$ 设最小值。去雾结果通常偏暗，论文显示时做了全局线性对比度拉伸。

## 1.4 工程处理方法

论文正文只描述了上面的核心算法，作者的公开实现（[danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing) 中的 `non_local_dehazing.m`、`wls_optimization.m`、`adjust.m`）还包含若干工程处理。作业要求置信度使用作者代码中的 `data_term_weight`，本项目据此决定**照搬作者的全部工程处理**，并在下表中逐项注明。它们属于工程实现，不是论文算法本身。

### 1.4.1 置信度 `data_term_weight`

作者代码（`non_local_dehazing.m` 第 89–100 行）中，像素 $\mathbf{x}$ 属于第 $k$ 条 haze-line、该线共 $n_k$ 个像素时：

$$
w(\mathbf{x}) = f_{\text{bin}}(n_k) \cdot f_r(\rho_k),
\qquad
f_{\text{bin}}(n) = \min\!\left(1,\ \frac{n}{50}\right),
\qquad
f_r(\rho) = \min\!\big(1,\ 3 \cdot \max(0.001,\ \rho - 0.1)\big)
$$

其中 $\rho_k = s_k / \max_j s_j$，$s_k$ 是该线上**半径 $r$** 的样本标准差（除以 $n_k - 1$，单像素线为 0）。

- **像素数可靠度** $f_{\text{bin}}$：像素数不少于 50 时为 1，否则按比例降低。像素太少的线，统计不可靠。
- **半径分散度可靠度** $f_r$：$\rho \le 0.1$ 时约为 0.003，$\rho \ge 0.1 + 1/3 \approx 0.433$ 时为 1，中间线性增长。半径分布太窄，说明这条线上看不到不同程度的雾，"最远的点无雾"不可信；常数 0.001 保证置信度不为 0。

![置信度的两个可靠度函数](figures/confidence_functions.png)


### 1.4.2 原项目工程处理

| 处理 | 做法 | 作用 | 出处 |
|---|---|---|---|
| 平滑权重用灰度差 | $s_{\mathbf{x}\mathbf{y}} = 1 / \big[(g(\mathbf{x}) - g(\mathbf{y}))^2 + 10^{-5}\big]$，$g = 0.2989R + 0.5870G + 0.1140B$（MATLAB `rgb2gray`），由未做 gamma 校正的原图计算 | 代替式 15 的 RGB 距离；$\varepsilon$ 防止除以 0 | `wls_optimization.m` |
| 置信度归一化 | $w \leftarrow (w - \min w) / (\max(w - \min w) + 10^{-5})$ | 把置信度拉到 $[0, 1]$ | `wls_optimization.m` |
| 顶行边界条件 | 第一行中置信度 $< 0.6$ 的像素，置信度改为 0.8，$\tilde{t}_{LB}$ 改为所在列的最小值 | 图像顶部通常是天空，天空所在的线不可信，若不处理，下方物体较大的 $t$ 会"渗"进天空；把列最小值以较高置信度钉在顶部，相当于告诉求解器"顶部是最远处" | `wls_optimization.m`（论文未提及） |
| 透射率截断 | 取下界前先把 $\tilde{t}$ 限制到 $[0.1, 1]$ | 防止过小的 $t$ | `non_local_dehazing.m` |
| 去雾公式 | $\hat{\mathbf{J}} = [\mathbf{I} - (1 - 1.06\,\hat{t})\,\mathbf{A}] / \max(\hat{t}, 0.1)$，结果截断到 $[0, 1]$ | `leave_haze = 1.06` 故意保留一点雾使结果更自然；分母下限 0.1 限制噪声放大 | `non_local_dehazing.m` |
| gamma 校正 | 输入做 $\mathbf{I}^{\gamma}$，输出做 $\hat{\mathbf{J}}^{1/\gamma}$，默认 $\gamma = 1$ | 式 1 是关于光强的线性关系，而照片像素值经过了相机的非线性编码；$\gamma$ 用来近似还原光强 | `non_local_dehazing.m` |
| 对比度拉伸 | 三通道统一归一化 → 每通道取累计 0.5% 和 99.5% 处的值 $\ell_c$、$h_c$ → 修正上下限 $h_c \leftarrow \max(h_c, 0.2)$、$h_c \leftarrow 0.2h_c + 0.8\max(h_c, \bar{h})$、$\ell_c \leftarrow 0.2\ell_c + 0.8\min(\ell_c, \bar{\ell})$ → 逐通道线性映射 | 提高去雾图的对比度；把各通道上下限往平均值拉，避免独立拉伸改变白平衡 | `adjust.m` |


### 1.4.3 其他工程处理

| 项目 | 做法 | 理由 |
|---|---|---|
| 球面采样点 | 自行生成 Fibonacci 格点：$z_i = 1 - (2i+1)/N$，$\rho_i = \sqrt{1 - z_i^2}$，$\varphi_i = i\,\pi(3 - \sqrt{5})$，$\mathbf{p}_i = (\rho_i \cos\varphi_i,\ \rho_i \sin\varphi_i,\ z_i)$ | 作业允许自行生成并注明来源（González, 2010）；作者的 `TR1000.txt` 仅作备用和对比（见 2.4） |
| $r = 0$ 的像素 | 方向设为 $(1, 1, 1)/\sqrt{3}$ | 颜色恰好等于 $\mathbf{A}$ 时方向无定义；此时 $\tilde{t} = 0$，之后会被截断到 0.1，方向取值不影响它自己的结果 |
| 整条线 $r$ 都为 0 | 取 $\tilde{t} = 0$ | 避免 0/0 |
| 所有线的半径标准差都为 0 | 置信度取 $f_{\text{bin}} \times 0.003$ | 与 MATLAB 中 `max(0.001, NaN) = 0.001` 的行为一致，避免 NaN |
| 加噪后的取值 | 截断到 $[0, 1]$ | 论文未说明 |

---

# 第二部分 项目代码实现

## 2.1 总体框架与数据流

项目用 Python 实现，核心算法在 `dehaze/` 包中，每个模块对应流程中的一步；`scripts/` 提供单图去雾和噪声实验两个命令行入口；`demo/demo.ipynb` 逐步调用各模块并画出中间结果。

```
              有雾图像 I, 大气光 A (色号或 RGB)
                          │
  preprocess  ── 读图 (RGBA→RGB) ─ 可选加噪声 ─ gamma 校正 ─ 平移: I_A, r, 单位方向
                          │
  sphere      ── 1000 个 Fibonacci 球面采样点
  haze_lines  ── KD-Tree 分组 → 编号 ind ─ t̃ = r / r̂_max ─ t_LB ─ 截断 → t̃_LB
                          │
  confidence  ── data_term_weight(ind, r) → w
  regularization ─ 归一化 w ─ 顶行边界条件 ─ 构造 W 和 λL ─ spsolve → t̂
                          │
  dehaze      ── J = [I − (1 − 1.06 t̂) A] / max(t̂, 0.1) ─ 逆 gamma ─ adjust
                          │
  pipeline.run_dehazing → DehazeResult（保留全部中间结果）
                          │
  metrics     ── 天空掩膜 t̂₀ < τ、L1 误差、PSNR（噪声实验）
```

数据约定：图像统一为 $(H, W, 3)$、取值 $[0, 1]$ 的 float64 数组；$\mathbf{A}$ 为 $(3,)$ 向量；需要展开时按行展开（编号 $i = rW + c$）；haze-line 编号从 0 开始。全部参数集中在 `config.py` 的 `DehazeConfig` 中，默认值注明出处。

## 2.2 模块说明

| 模块 | 主要函数 | 对应内容 |
|---|---|---|
| `config.py` | `DehazeConfig` | 参数：`gamma`、`n_points=1000`、`sphere_source`、`trans_min=0.1`、`bin_min_count=50`、`lambda_=0.1`、`smooth_eps=1e-5`、顶行边界条件阈值 0.6 与新值 0.8、`leave_haze=1.06`、`adjust_percent=(0.005, 0.995)`、天空掩膜阈值 `sky_tau=0.2` |
| `preprocess.py` | `load_image`、`save_image`、`add_gaussian_noise`、`gamma_correct`、`translate_to_airlight` | 步骤 1；读图时丢弃透明度通道，灰度图报错 |
| `sphere.py` | `fibonacci_sphere`、`load_tr1000`、`get_sphere_points` | 步骤 2 的采样点 |
| `haze_lines.py` | `assign_haze_lines`、`estimate_initial_transmission`、`transmission_lower_bound`、`clip_transmission` | 步骤 2–4；KD-Tree 用 `scipy.spatial.KDTree`，$\hat{r}_{\max}$ 用 `np.maximum.at` 按组取最大 |
| `confidence.py` | `data_term_weight`、`bin_eval_fun`、`radius_eval_fun` | 1.4.1 的置信度，逐行转写作者 MATLAB 代码 |
| `regularization.py` | `rgb_to_gray`、`normalize_weight`、`apply_top_row_boundary`、`build_data_matrix`、`build_laplacian`、`regularize_transmission` | 步骤 5；$W$、$\lambda L$ 用 SciPy 稀疏数组构造，`spsolve` 求解 |
| `dehaze.py` | `recover_radiance`、`inverse_gamma`、`stretchlim`、`adjust` | 步骤 6 与对比度拉伸；`stretchlim` 按 MATLAB 文档复现 256 级直方图求百分位 |
| `metrics.py` | `sky_mask`、`l1_error`、`psnr` | 噪声实验的评价；`sky_mask` 可选去除小于给定面积的孤立区域 |
| `pipeline.py` | `run_dehazing`、`DehazeResult` | 串联全部步骤，可选加噪声，返回 $r$、编号、$\tilde{t}$、$t_{LB}$、$\tilde{t}_{LB}$、置信度、$\hat{t}$、拉伸前后的 $\hat{\mathbf{J}}$ |

**关键实现细节。**

- **$\hat{r}_{\max}$ 的两遍计算**：先对所有像素查询 KD-Tree 得到编号，再用 `np.maximum.at(r_max, ind, r)` 一次求出每组最大半径，最后 `r / r_max[ind]`。
- **拉普拉斯矩阵**：分别取出所有左右相邻对和上下相邻对，每对只算一次，计算 $s_{ij} = \lambda / [(g_i - g_j)^2 + \varepsilon]$；非对角元对称地填入 $-s_{ij}$，对角元用 `np.bincount` 累加。全部向量化，不使用 Python 循环。
- **MATLAB → Python 转写要点**：下标从 1 改为 0；`accumarray(ind, 1)` 对应 `np.bincount`；`accumarray(ind, radius, [], @std)` 先求组均值、再求偏差平方和除以 $n - 1$（避免 $E[r^2] - E[r]^2$ 写法的数值误差）；单元素组的 std 设为 0；MATLAB 的 `max` 忽略 NaN，对应 `np.fmax` 而非 `np.maximum`。

## 2.3 运行入口

| 入口 | 功能 |
|---|---|
| `python -m scripts.run_single` | 单张图去雾，保存全部中间结果图和总览图 |
| `python -m scripts.noise_experiment` | 噪声鲁棒性实验，输出误差表（CSV）、对比大图和误差折线图 |
| `demo/demo.ipynb` | 分 10 步展示中间结果并配解说，可调整 $\mathbf{A}$ |

大气光可以用色号（如 `"#F6F4FE"`，配合 VS Code 调色盘插件选色）或三个 $(0, 1]$ 小数给出，程序按 $A_c = \text{十六进制值} / 255$ 换算。运行方法详见 [README.md](../README.md)。

# 第三部分 实验结果与分析

## 3.1 实验设置

| 项目 | 设置 |
|---|---|
| 测试图像 | `city_hazed.png`（浓雾中的高楼，左侧大片天空）、`forest_hazed.png`（雾中的林间道路），均为 682×1024 |
| 大气光 $\mathbf{A}$ | 灰度最亮 0.1% 像素的平均颜色：city 为 (0.855, 0.867, 0.894)，色号 `#DADDE4`；forest 为 (0.965, 0.958, 0.998)，色号 `#F6F4FE` |
| 其他参数 | 全部为 `DehazeConfig` 默认值（1000 个 Fibonacci 采样点，$\lambda = 0.1$，$\gamma = 1$，`leave_haze` 1.06） |
| 运行时间 | 每张图约 7.5 秒，其中稀疏方程求解约 7 秒，其余步骤合计不到 0.5 秒 |

说明：论文假设 $\mathbf{A}$ 已知，作业要求将其作为可调输入。本项目的 $\mathbf{A}$ 采用上述简单启发式，不是论文的方法，其对结果的影响见 3.3 节；更换 $\mathbf{A}$ 后重新运行两个脚本即可得到对应结果。

## 3.2 无噪声去雾结果

### 3.2.1 forest：逐步中间结果

**步骤 1–2：坐标平移与分组。** 平移后像素的单位方向集中在球面的一小块区域。1000 个方向中只有 155 个有像素落入，其中 135 个不足 50 个像素；但这些小线合计只占全部像素的 0.16%。

![RGB 空间中的像素与单位方向](figures/forest_02_rgb_space.png)

![球面采样点与每条 haze-line 的像素数](figures/forest_03_sphere_and_counts.png)

把编号着色画回图像可以看到 non-local 的特点：同一条线的像素散布在图像各处。像素最多的一条线（#808）包含 588,841 个像素，约占全图 84%，覆盖了几乎所有树木和路面。这些像素在 RGB 空间中确实排成一条从 $\mathbf{A}$ 指向黑色的直线，验证了 haze-line 的共线性。不过这同时也说明，这张图的景物大多是深灰色、接近黑色，$\mathbf{A}$ 接近白色，"深灰色物体"和"被雾冲淡的深灰色物体"都落在同一条灰色对角线上。这正是方法的局限之一：颜色饱和度低、大气光很亮时，haze-line 难以区分。

![haze-line 编号图](figures/forest_04_haze_line_map.png)

![像素最多的一条 haze-line](figures/forest_05_one_haze_line.png)

**步骤 3–4：初始透射率与下界。** $\tilde{t}$ 已经大致反映出近处亮、远处暗的深度关系，但逐像素起伏明显；13.5% 的像素 $\tilde{t} < 0.1$，被截断到 0.1；41.7% 的像素被下界 $t_{LB}$ 抬高，主要分布在路面和深色树木上。这些像素很暗，$\min_c I_c / A_c$ 很小，下界接近 1；推测是同一条线上更暗的像素（图中有纯黑像素）把 $\hat{r}_{\max}$ 拉高，使 $\tilde{t}$ 略小于下界（未逐像素验证）。

![初始透射率、下界与截断](figures/forest_06_initial_transmission.png)

**步骤 4：置信度。** 94.6% 的像素置信度为 1，低置信度区域集中在中间远处的雾区，这里像素颜色接近 $\mathbf{A}$，所在线的半径分布窄。

![置信度](figures/forest_07_confidence_maps.png)

**步骤 5：正则化。** 正则化后的 $\hat{t}$ 像一张深度图：两侧近处的树和路面亮，中间远处的树林和天空暗，从近到远平滑过渡，树的轮廓清晰。相邻像素透射率差的平均值从 0.0333 降到 0.0046。下图取第 512 行：$\tilde{t}_{LB}$ 在 0.1–0.9 之间剧烈跳动，$\hat{t}$ 把这些起伏抹平，同时在左右两处树冠边缘保留了陡峭的跳变，正是 1.3 节三像素例子中"不可信处抹平、颜色边界处保留"的效果。

![正则化前后](figures/forest_08_regularization.png)

![第 512 行的透射率剖面](figures/forest_09_row_profile.png)

**步骤 6：去雾。** 原本被雾遮住的远处树木显露出来，路面和落叶的颜色更清楚。存在的问题：中间远处一棵树的颜色变成过于鲜艳的紫红色（原图中隐约为淡粉色，颜色方向一致但饱和度被过度放大）；天空出现一块偏黄绿、带颗粒噪声的区域；整张图偏暗，拉伸前有 9.35% 的通道值小于 0 被截断。

![去雾结果](figures/forest_10_dehazed.png)

### 3.2.2 city：总览

![city 总览](figures/city_overview.png)

- **透射率**：$\tilde{t}_{LB}$ 的天空中出现明显的弧形图案。天空颜色与 $\mathbf{A}$ 很接近，$r$ 很小，方向对微小的颜色变化非常敏感，天空的平缓渐变被切成了一圈圈不同的 haze-line。这些区域的置信度大多接近 0（图中黑色弧形），正则化后的 $\hat{t}$ 中该图案基本消失，说明置信度与正则化起到了预期作用。city 的非空 haze-line 只有 96 条；置信度低于 0.01 的像素占 15.0%，远多于 forest 的 2.9%，与天空面积大、颜色单一相符。
- **去雾结果**：楼体的红砖、窗户和楼顶结构明显变清楚，颜色得到恢复；对比度（标准差）从 0.232 提高到 0.303。
- **问题**：天空中上部出现大片发白的光晕，周围偏蓝绿并有明显噪点，四周有一圈暗角。天空的 $\hat{t}$ 只有 0.12–0.15，去雾时噪声被放大约 7–8 倍（$1/\hat{t}$）；发白的区域则是天空中比 $\mathbf{A}$ 更亮的像素，去雾后被推向最亮。$\hat{t}$ 在楼体上还呈现与窗户、墙面分块对应的方块状斑块，这是灰度引导的平滑在颜色边界处停止造成的。

## 3.3 大气光 $\mathbf{A}$ 的影响

下图对比 forest 在三个 $\mathbf{A}$ 下的结果：当前值 `#F6F4FE`、整体偏暗的 $0.9\,\mathbf{A}$（`#DDDCE5`）和偏蓝（`#E9EFFF`）。

![不同大气光的结果](figures/forest_11_airlight_variants.png)

- $0.9\,\mathbf{A}$ 时 $\hat{t}$ 整体变暗（认为雾更浓），天空中的像素普遍比 $\mathbf{A}$ 亮，去雾后过曝成纯白；但天空的偏绿噪点斑块消失了，远处那棵树的颜色也更接近原图的淡粉色。
- 偏蓝的 $\mathbf{A}$ 使天空偏向粉色，即 $\mathbf{A}$ 偏差方向的互补色：去雾时减去的是偏蓝的雾，剩下的颜色就偏红。

$\mathbf{A}$ 决定 haze-line 的原点，对天空等接近 $\mathbf{A}$ 的区域影响最大。3.2 节中两张图天空的偏色、噪点和光晕，都与 $\mathbf{A}$ 的取值直接相关。本项目使用的启发式取法偏向图中最亮的一小块区域，很可能使 $\mathbf{A}$ 偏亮，这是后续最值得改进的地方。

## 3.4 噪声鲁棒性实验

### 3.4.1 实验方法

按论文 5.1 节，在 $[0, 1]$ 范围的输入上加独立同分布的零均值高斯噪声 $n_c(\mathbf{x}) \sim \mathcal{N}(0, \sigma_n^2)$，加噪后截断到 $[0, 1]$。噪声等级取论文的 $\sigma_n = 0.01, 0.025, 0.05$，另加一档 0.1 观察失效；每个等级用 3 个随机种子，报告平均值。所有噪声等级使用同一个 $\mathbf{A}$ 和相同参数，使差异只来自噪声。

论文在带真值的合成数据集上计算误差。本项目使用真实照片，没有真值，因此**以无噪声运行的结果 $\hat{t}_0$、$\hat{\mathbf{J}}_0$ 为参考**，计算

$$
\text{L1}_t = \frac{1}{|\Omega|} \sum_{\mathbf{x} \in \Omega} \big| \hat{t}_{\sigma}(\mathbf{x}) - \hat{t}_0(\mathbf{x}) \big|,
\qquad
\text{L1}_J = \frac{1}{3|\Omega|} \sum_{\mathbf{x} \in \Omega} \sum_{c} \big| \hat{J}_{\sigma,c}(\mathbf{x}) - \hat{J}_{0,c}(\mathbf{x}) \big|
$$

以及 PSNR。它衡量的是**稳定性**（因噪声偏离了多少），不是绝对准确度。

**天空掩膜：** 论文只在非天空像素上统计。本项目不手动绘制掩膜，而是由 $\hat{t}_0$ 计算：$\Omega_{\text{sky}} = \{\mathbf{x} \mid \hat{t}_0(\mathbf{x}) < \tau\}$，所有噪声等级共用。看过两张图的 $\hat{t}_0$ 直方图后取 $\tau = 0.2$，并用 0.15 和 0.25 检验结论是否依赖 $\tau$。$\tau = 0.2$ 时天空在 city 中占 33.3%、在 forest 中占 15.2%，两张图的掩膜都没有盖到建筑或树木。需要说明的是，city 的 $\hat{t}_0$ 在天空中自上而下逐渐变大（顶行边界条件把顶部钉在最小值后向下平滑过渡），掩膜只覆盖了天空上部，它代表的是"$\hat{t}_0$ 很小的区域"，不完全等于语义上的天空。

![city 天空掩膜](figures/city_sky_masks.png)

![forest 天空掩膜](figures/forest_sky_masks.png)

为区分去雾误差的来源，还计算了"用无噪声的 $\hat{t}_0$ 还原加噪图"的误差 $\text{L1}_J(\hat{t}_0)$：由式 16，

$$
\hat{\mathbf{J}} = \frac{\mathbf{I} + \mathbf{n} - (1 - \hat{t})\,\mathbf{A}}{\hat{t}} = \frac{\mathbf{I} - (1 - \hat{t})\,\mathbf{A}}{\hat{t}} + \frac{\mathbf{n}}{\hat{t}}
$$

固定 $\hat{t} = \hat{t}_0$ 时，误差只剩 $1/\hat{t}$ 对噪声的放大，不含透射率估计的变化。去雾图的误差均在对比度拉伸**之前**统计，避免拉伸参数随噪声变化带来的干扰。

### 3.4.2 结果

下表为 3 个种子的平均值，每格为"全图 / 非天空（$\tau = 0.2$）"。

**city_hazed**

| $\sigma_n$ | L1 $\tilde{t}_{LB}$ | L1 $\hat{t}$ | L1 $\hat{\mathbf{J}}$ | L1 $\hat{\mathbf{J}}$（用 $\hat{t}_0$） | PSNR $\hat{\mathbf{J}}$ (dB) |
|---|---|---|---|---|---|
| 0.01 | 0.112 / 0.052 | 0.025 / 0.030 | 0.055 / 0.051 | 0.031 / 0.017 | 21.6 / 21.4 |
| 0.025 | 0.125 / 0.063 | 0.029 / 0.034 | 0.089 / 0.068 | 0.074 / 0.042 | 18.2 / 20.2 |
| 0.05 | 0.146 / 0.086 | 0.057 / 0.043 | 0.123 / 0.103 | 0.132 / 0.082 | 15.8 / 17.3 |
| 0.1 | 0.193 / 0.105 | 0.098 / 0.038 | 0.167 / 0.154 | 0.212 / 0.149 | 13.4 / 13.9 |

**forest_hazed**

| $\sigma_n$ | L1 $\tilde{t}_{LB}$ | L1 $\hat{t}$ | L1 $\hat{\mathbf{J}}$ | L1 $\hat{\mathbf{J}}$（用 $\hat{t}_0$） | PSNR $\hat{\mathbf{J}}$ (dB) |
|---|---|---|---|---|---|
| 0.01 | 0.032 / 0.013 | 0.007 / 0.005 | 0.021 / 0.013 | 0.019 / 0.011 | 28.5 / 34.2 |
| 0.025 | 0.056 / 0.026 | 0.020 / 0.016 | 0.048 / 0.032 | 0.045 / 0.026 | 22.2 / 27.0 |
| 0.05 | 0.087 / 0.049 | 0.043 / 0.037 | 0.085 / 0.065 | 0.080 / 0.049 | 18.2 / 21.1 |
| 0.1 | 0.136 / 0.089 | 0.085 / 0.074 | 0.141 / 0.122 | 0.128 / 0.088 | 14.4 / 15.8 |

不同种子之间的差别很小：L1 $\hat{t}$ 的标准差在 city 中不超过 0.0017，在 forest 中不超过 0.0004。

![city 误差随噪声的变化](figures/city_errors_vs_sigma.png)

![forest 误差随噪声的变化](figures/forest_errors_vs_sigma.png)

![city 各噪声等级的结果](figures/city_noise_comparison.png)

**$\tau$ 的影响**（$\sigma_n = 0.05$，非天空区域）：

| $\tau$ | city L1 $\hat{t}$ | city L1 $\hat{\mathbf{J}}$ | forest L1 $\hat{t}$ | forest L1 $\hat{\mathbf{J}}$ |
|---|---|---|---|---|
| 0.15 | 0.043 | 0.109 | 0.038 | 0.068 |
| 0.2 | 0.043 | 0.103 | 0.037 | 0.065 |
| 0.25 | 0.044 | 0.098 | 0.036 | 0.063 |

$\tau$ 越大，排除的浓雾像素越多，去雾图误差略有下降，但各指标随噪声的变化趋势和两张图之间的相对关系在三个 $\tau$ 下都不变，结论不依赖 $\tau$ 的具体取值。

### 3.4.3 分析

**(1) 误差随噪声单调增大，浓雾区域更敏感。** 除下面 (4) 中的一处外，各项误差都随 $\sigma_n$ 单调增大。多数情况下全图误差大于非天空区域，forest 在 $\sigma_n = 0.01$ 时去雾图 PSNR 全图 28.5 dB、非天空 34.2 dB。原因是浓雾处颜色接近 $\mathbf{A}$，$r$ 很小，同样大小的噪声使方向偏转更多，像素更容易被分错 haze-line。city 的 $\tilde{t}_{LB}$ 在 $\sigma_n = 0.01$ 时全图误差就已达到 0.112，主要来自 3.2.2 节中天空那片对颜色极其敏感的区域：在对比图中可以看到，即使是最小的噪声也把天空的弧形图案打散成了随机噪点。

**(2) 空间正则化显著提高稳定性，但优势随噪声增大而减弱。** $\hat{t}$ 的误差远小于 $\tilde{t}_{LB}$：全图误差之比在 city 中为 0.22（$\sigma_n = 0.01$）到 0.51（$\sigma_n = 0.1$），在 forest 中为 0.21 到 0.63。从对比图看，$\tilde{t}_{LB}$ 随噪声迅速变成颗粒状，而 $\hat{t}$ 在 $\sigma_n \le 0.05$ 时仍保持清晰的结构。噪声越大，置信度和邻域平均越难区分信号与噪声，正则化的作用逐渐减弱；到 $\sigma_n = 0.1$ 时，city 的 $\hat{t}$ 中天空与楼体的边界已明显模糊，可以视为失效点。

**(3) 去雾图的误差主要来自 $1/\hat{t}$ 对噪声的放大。** 在非天空区域，固定 $\hat{t}_0$ 时的误差已占实际误差的大部分：$\sigma_n = 0.05$ 时，city 为 $0.082 / 0.103 \approx 80\%$，forest 为 $0.049 / 0.065 \approx 76\%$。也就是说，即使透射率估计完全不受噪声影响，去雾图仍会有大部分误差，这是式 16 中除以 $\hat{t}$ 的固有代价，远处（$\hat{t}$ 小）尤其严重，与 3.4.1 节对式 16 的分析一致，也解释了去雾图误差（约 0.1）显著大于透射率误差（约 0.04）的原因。

**(4) 噪声使天空和暗处的透射率被系统性高估。** 表中有两处现象与"噪声越大越差"的直觉不符：

- city 全图在 $\sigma_n \ge 0.05$ 时，用 $\hat{t}_0$ 还原的误差反而**大于**用加噪图自己估计的 $\hat{t}$ 还原的误差（0.132 对 0.123、0.212 对 0.167）；
- city 非天空区域的 L1 $\hat{t}$ 在 $\sigma_n = 0.1$ 时（0.038）反而**小于** $\sigma_n = 0.05$ 时（0.043）。

为查明原因，统计了种子 0 下 $\hat{t}$ 的平均值：

| $\sigma_n$ | 0 | 0.01 | 0.025 | 0.05 | 0.1 |
|---|---|---|---|---|---|
| city 天空 $\hat{t}$ 均值 | 0.134 | 0.132 | 0.143 | 0.222 | 0.355 |
| city 非天空 $\hat{t}$ 均值 | 0.552 | 0.526 | 0.520 | 0.517 | 0.563 |
| forest 天空 $\hat{t}$ 均值 | 0.123 | 0.139 | 0.166 | 0.199 | 0.268 |
| forest 非天空 $\hat{t}$ 均值 | 0.718 | 0.721 | 0.732 | 0.754 | 0.792 |
| forest 非天空 $t_{LB}$ 均值 | 0.714 | 0.718 | 0.729 | 0.750 | 0.787 |

- **天空的 $\hat{t}$ 随噪声显著升高。** 天空像素接近 $\mathbf{A}$，$r$ 很小。加噪后 $\mathbb{E}\,\lVert \mathbf{I}_A + \mathbf{n} \rVert^2 = r^2 + 3\sigma_n^2$，噪声把颜色"推离"$\mathbf{A}$，$r$ 变大，$\tilde{t} = r / \hat{r}_{\max}$ 随之变大。$\sigma_n = 0.1$ 时 $\sqrt{3}\,\sigma_n \approx 0.17$，已远大于天空原本的 $r$。算法把噪声误认为"雾更少"，天空的 $\hat{t}$ 从 0.13 左右升到 0.36。$\hat{t}$ 变大后 $1/\hat{t}$ 的放大倍数变小，这就是第一处反常的原因：用自己的 $\hat{t}$ 还原误差更小，并不是估计更准确，而是去雾不足掩盖了噪声放大。
- **下界 $t_{LB}$ 随噪声升高。** $t_{LB} = 1 - \min_c \{I_c / A_c\}$ 取三个通道的最小值，三个通道各自加上噪声后，最小值有系统性的向下偏差，于是 $t_{LB}$ 偏高。forest 有 41.7% 的像素由下界决定，它的非天空 $\hat{t}$ 与 $t_{LB}$ 同步升高：$\sigma_n = 0.05$ 时分别升高 0.036 和 0.035，几乎相等。
- **city 非天空区域的抵消。** city 在无噪声时下界从未起作用，$\sigma_n \le 0.05$ 时非天空 $\hat{t}$ 反而略有下降（约 −0.03）。这与"取最大值对噪声敏感，$\hat{r}_{\max}$ 被拉高、$\tilde{t}$ 整体偏小"的预期相符，但本项目没有单独统计 $\hat{r}_{\max}$ 的变化来验证。到 $\sigma_n = 0.1$ 时，天空 $\hat{t}$ 的大幅升高经正则化扩散到相邻区域，再加上下界升高，把非天空的平均值重新推高（+0.011），两种方向相反的偏差相互抵消，L1 误差因而变小。这是第二处反常的原因，同样不代表结果更稳定；从对比图看，此时 $\hat{t}$ 的结构已经明显退化。

**(5) 小结：** 在论文的三档噪声（$\sigma_n \le 0.05$）下，算法的透射率估计基本稳定，非天空区域 L1 $\hat{t}$ 不超过 0.043；去雾图的误差主要由 $1/\hat{t}$ 的噪声放大决定。$\sigma_n = 0.1$ 时，天空和物体边界附近开始失效。浓雾区域（天空、远景）对噪声最敏感，且噪声带来的不只是随机误差，还有透射率被高估的系统性偏差。

## 3.5 问题与局限

- **大气光取值**：本项目的 $\mathbf{A}$ 采用简单启发式，两张图天空的偏色、噪点和光晕都与之相关（3.3 节）。更合理的 $\mathbf{A}$ 估计方法需要另行实现。
- **天空区域**：天空所在的 haze-line 上没有无雾像素，最大半径假设不成立，只能依靠置信度和正则化从其他区域传播信息；顶行边界条件对 city 这种天空大面积延伸到画面中部的图像只能部分起作用。
- **低饱和度场景**：forest 中 84% 的像素落在同一条线上，与 $\mathbf{A}$ 共线的不同颜色（式 7：$\mathbf{J}_1 = (1 - \alpha)\,\mathbf{A} + \alpha\,\mathbf{J}_2$）无法区分，会被还原成相近的颜色。这是所有单幅图像去雾方法共有的问题。
- **噪声实验的参考**：以无噪声结果为参考只能衡量稳定性，不能衡量准确度；city 的天空掩膜只覆盖天空上部。
- **运行速度**：正则化的稀疏直接求解每张图约 7 秒，交互调整 $\mathbf{A}$ 时响应较慢；可以考虑共轭梯度等迭代解法，或先在缩小的图像上预览。

## 3.6 结论

本项目用 Python 完整实现了 Non-Local Image Dehazing：利用"同一颜色的像素在 RGB 空间中构成指向大气光的直线"这一全局先验，由每条 haze-line 上的最大半径估计透射率，经物理下界截断和置信度加权、灰度引导的空间正则化，得到平滑且保留物体边界的透射率图，再反解出去雾图像。按作业要求，置信度转写自作者代码，其余工程处理照搬作者实现，并通过 57 个单元测试和手算例子验证。实验表明：算法在近景物体上去雾效果明显，透射率图符合场景深度；噪声实验显示正则化使透射率的误差降为正则化前的约 0.2–0.6 倍，去雾图的误差主要来自 $1/\hat{t}$ 的噪声放大，浓雾区域对噪声最敏感，且噪声会使其透射率被系统性高估。天空区域的效果受大气光取值影响很大，是本实现最主要的不足。

---

## 参考文献

1. D. Berman, T. Treibitz, S. Avidan. Non-Local Image Dehazing. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.
2. D. Berman. non-local-dehazing（作者官方 MATLAB 实现）. https://github.com/danaberman/non-local-dehazing
3. Á. González. Measurement of Areas on a Sphere Using Fibonacci and Latitude–Longitude Lattices. *Mathematical Geosciences*, 42(1), 2010.
4. R. Fattal. Dehazing Using Color-Lines. *ACM Transactions on Graphics*, 34(1), 2014.
