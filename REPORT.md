# Non-Local Image Dehazing 实验思路梳理

> 参考论文：Dana Berman, Tali Treibitz, Shai Avidan, *Non-Local Image Dehazing*, CVPR 2016。
> 本文档整理论文的算法原理和本项目的实验思路，是后续实现的依据。标注"待核实"的内容需要在读作者代码或实际运行后确认。
> 公式使用 LaTeX 书写（`$...$` 为行内公式，`$$...$$` 为独立公式），需在支持数学公式的 Markdown 预览中查看（如 VS Code 内置预览、GitHub、Typora）。

---

## 1. 项目目标

给定一张有雾照片和雾的颜色（大气光）$\mathbf{A}$，估计每个像素被雾遮挡的程度（透射率 $t$），再把雾"减掉"，还原无雾图像 $\mathbf{J}$。

作业评分（共 60 分，单人得分 ×110%，上限 60 分）：

| 部分 | 分值 | 内容 |
|---|---|---|
| Haze-Line 透射率估计 | 14 | Haze-Line 分组，估计初始透射率（第 4.3–4.5 节） |
| 透射率正则化与去雾 | 14 | 使用作者代码中的置信度 `data_term_weight` 做空间正则化，再恢复去雾图（第 4.6–4.8 节） |
| 结果展示与参数调整 | 7 | 显示输入、透射率和去雾结果，能调整大气光 $\mathbf{A}$ 并保存结果 |
| 额外：噪声鲁棒性 | 3 + 2 | 按论文 5.1 节加噪声，分别运行完整流程，再比较分析（第 6 节） |
| 课程报告 / 课堂展示 | 10 + 10 | — |

实现要求：允许调用 KD-Tree / 最近邻查询、稀疏线性方程求解器、数组运算、图像读写和绘图函数；球面采样点可以自己生成或读取，但要注明来源；去雾整体流程须自己实现；大气光作为可调的 RGB 向量输入；不能直接使用作者的核心算法代码。

---

## 2. 基础概念与符号

### 2.1 $\mathbf{I}(\mathbf{x})$ 这种写法是什么意思

把图像看成一个函数：输入像素位置，输出该像素的颜色。

- $\mathbf{x}$：像素坐标，即第几行第几列，例如 $\mathbf{x} = (100, 200)$。粗体表示向量。
- $\mathbf{I}(\mathbf{x})$：图像 $\mathbf{I}$ 在像素 $\mathbf{x}$ 处的颜色。彩色像素有 R、G、B 三个值，所以 $\mathbf{I}(\mathbf{x})$ 是一个三维向量，例如 $(0.8,\ 0.8,\ 0.85)$。
- 对应到代码：$\mathbf{I}$ 是 $H \times W \times 3$ 的数组，$\mathbf{I}(\mathbf{x})$ 相当于 `I[row, col, :]`。

"$\mathbf{I}(\mathbf{x})$" 读作"图像 $\mathbf{I}$ 在像素 $\mathbf{x}$ 处的值"，和数学里 $f(x)$ 的含义相同。

### 2.2 下标 $c$

$c$ 表示颜色通道，$c \in \{R, G, B\}$。$I_c$ 是向量 $\mathbf{I}$ 的某个分量，例如 $\mathbf{I} = (0.81,\ 0.69,\ 0.66)$ 时，$I_R = 0.81$，$I_G = 0.69$，$I_B = 0.66$。

### 2.3 符号总表

| 符号 | 含义 | 维度 | 已知 / 未知 |
|---|---|---|---|
| $\mathbf{I}(\mathbf{x})$ | 有雾照片在像素 $\mathbf{x}$ 的颜色 | RGB 三个数 | 已知（输入） |
| $\mathbf{J}(\mathbf{x})$ | 无雾时像素 $\mathbf{x}$ 的真实颜色 | RGB 三个数 | 未知（要求的去雾结果） |
| $t(\mathbf{x})$ | 透射率：物体的光穿过雾到达相机的比例 | 一个数，$0 \le t \le 1$ | 未知（要估计） |
| $\mathbf{A}$ | 大气光：雾本身的颜色 | RGB 三个数，全图共用 | 已知（作为可调输入） |
| $d(\mathbf{x})$ | 像素 $\mathbf{x}$ 所拍物体到相机的实际距离 | 一个数 | 不需要求 |
| $\beta$ | 大气衰减系数（雾的浓度） | 一个数 | 不需要求 |

带 $(\mathbf{x})$ 的量每个像素各有一个值；$\mathbf{A}$ 不带 $(\mathbf{x})$，整张图只有一个。

---

## 3. 雾天成像模型（论文式 1、2）

### 3.1 式 1

$$
\mathbf{I}(\mathbf{x}) = t(\mathbf{x})\,\mathbf{J}(\mathbf{x}) + \big[1 - t(\mathbf{x})\big]\,\mathbf{A}
\tag{1}
$$

相机在像素 $\mathbf{x}$ 收到的光由两部分组成：

- $t\,\mathbf{J}$：物体本身的光，穿过雾时被削弱，只剩比例 $t$；
- $(1 - t)\,\mathbf{A}$：雾把周围的天光散射进视线，占剩下的 $1 - t$。

两部分权重之和为 1，所以有雾颜色就是 $\mathbf{J}$ 和 $\mathbf{A}$ 按比例混合：

- $t = 1$：没有雾，$\mathbf{I} = \mathbf{J}$；
- $t = 0$：雾完全挡住物体，$\mathbf{I} = \mathbf{A}$；
- $t = 0.3$：30% 物体色加 70% 雾色。

**例子**：红砖 $\mathbf{J} = (0.6,\ 0.2,\ 0.1)$，灰白色雾 $\mathbf{A} = (0.9,\ 0.9,\ 0.9)$，$t = 0.3$，则

$$
\mathbf{I} = 0.3 \times (0.6,\ 0.2,\ 0.1) + 0.7 \times (0.9,\ 0.9,\ 0.9) = (0.81,\ 0.69,\ 0.66)
$$

结果是发白、发灰的淡红色，即"雾蒙蒙"的效果。

式 1 是向量等式，等价于三个通道各自成立（三个通道共用同一个 $t$，论文假设透射率与波长无关）：

$$
I_c = t\,J_c + (1 - t)\,A_c, \qquad c \in \{R, G, B\}
$$

### 3.2 式 2：透射率与距离

$$
t(\mathbf{x}) = e^{-\beta\, d(\mathbf{x})}
\tag{2}
$$

- $d(\mathbf{x})$：物体到相机的距离。近处的树 $d$ 小，远处的山 $d$ 大。
- $\beta$：雾的浓度，雾越浓 $\beta$ 越大。
- 距离越远，光在雾里走得越长，被削弱得越多，$t$ 越小，看起来越"灰"。

所以 $t$ 本质上编码了深度。算法只需要求 $t$，不需要单独求 $d$。

### 3.3 为什么 $\mathbf{A}$ 是一个颜色

$\mathbf{A}$ 是 RGB 三维向量，和像素颜色同一种格式。物理上，雾中的水滴和尘埃把天光向四面八方散射，其中进入相机视线的那部分光的颜色就是 $\mathbf{A}$。论文把它定义为 $t = 0$ 处（无穷远处）的颜色：由式 1，$t = 0$ 时 $\mathbf{I} = \mathbf{A}$，所以照片里雾最浓、看不到物体的地方（如地平线处的天空）拍到的颜色就是 $\mathbf{A}$。白天的雾通常是灰白色，傍晚的雾可能偏黄。正因为 $\mathbf{A}$ 是三个数，作业可以用三个滑块来调它。

### 3.4 为什么这个问题难

每个像素已知 3 个数（$\mathbf{I}$ 的 RGB），未知 4 个数（$\mathbf{J}$ 的 RGB 加 $t$），3 个方程解不出 4 个未知数。而且"物体本来就是灰白色"和"物体被雾盖成灰白色"从单个像素上无法区分。因此必须引入额外假设（先验）。

---

## 4. 算法流程

### 4.1 输入、输出与参数

| 类别 | 内容 |
|---|---|
| 输入 | 有雾图像 $\mathbf{I}$（$H \times W \times 3$）；大气光 $\mathbf{A}$（RGB 向量） |
| 输出 | 初始透射率 $\tilde{t}$、最终透射率 $\hat{t}$（$H \times W$）；去雾图像 $\hat{\mathbf{J}}$（$H \times W \times 3$） |
| 参数 | 大气光 $\mathbf{A}$（演示时主要调它）；球面采样点数（论文 1000）；正则化权重 $\lambda$（论文 0.1）；置信度中的常数（50、0.1、3，来自作者代码，见 4.7.5） |

核心未知量只有 $t$：求出 $t$ 后，$\mathbf{J}$ 由一步代数运算得到。算法的主要工作都在估计 $t$。

流程总览：

1. $\mathbf{I}_A = \mathbf{I} - \mathbf{A}$，求长度 $r$ 和方向；
2. 按方向分到 haze-line；
3. 每条线取最大 $r$ 作为 $\hat{r}_{\max}$，得到 $\tilde{t} = r / \hat{r}_{\max}$；
4. 用物理下界截断，得到 $\tilde{t}_{LB}$；
5. 带置信度的空间正则化，得到 $\hat{t}$；
6. $\hat{\mathbf{J}} = \big[\mathbf{I} - (1 - \hat{t})\,\mathbf{A}\big] / \hat{t}$；
7. 显示并保存。

### 4.2 先验：Haze-Line

**观察**：一张无雾图像只需几百种颜色就能很好地近似。作者在 BSDS300 数据集上用 K-means 把每张图量化到 500 色，PSNR 在 36.6–52.6 dB 之间，肉眼几乎看不出差别。

**推论**：同一种颜色的像素（比如所有树干）散布在整幅图中，离相机的距离各不相同。加雾后，它们的 $t$ 不同，观测颜色也不同，但在 RGB 空间中都落在一条从 $\mathbf{J}$ 指向 $\mathbf{A}$ 的直线上，这就是 **haze-line**。

**几何直觉**：式 1 两边减去 $\mathbf{A}$，得到

$$
\mathbf{I}_A(\mathbf{x}) \overset{\text{def}}{=} \mathbf{I}(\mathbf{x}) - \mathbf{A} = t(\mathbf{x})\,\big[\mathbf{J}(\mathbf{x}) - \mathbf{A}\big]
\tag{3, 4}
$$

这相当于把 RGB 坐标系的原点挪到 $\mathbf{A}$。由此可知：

- $\mathbf{I}_A$ 的**方向** = $\mathbf{J} - \mathbf{A}$ 的方向，**与 $t$ 无关**；
- $\mathbf{I}_A$ 的**长度** $\lVert \mathbf{I}_A \rVert = t\,\lVert \mathbf{J} - \mathbf{A} \rVert$，**与 $t$ 成正比**。

可以想象从 $\mathbf{A}$ 指向 $\mathbf{J}$ 画一根箭头：$t = 1$ 时像素颜色在箭头尖（就是 $\mathbf{J}$），$t = 0.5$ 在中点，$t = 0$ 缩回 $\mathbf{A}$。同一种真实颜色的像素，不论远近，都在同一根箭头上，只是离 $\mathbf{A}$ 的远近不同。

和 Fattal 的 color-lines 的区别：color-lines 是局部 patch 内由明暗变化形成的线；haze-line 由散布在全图的像素构成，变化来自透射率不同。所以本方法是全局的、逐像素的，不需要划分 patch。

### 4.3 第 1 步：平移并分离方向和长度（式 3、5）

对每个像素计算 $\mathbf{I}_A(\mathbf{x}) = \mathbf{I}(\mathbf{x}) - \mathbf{A}$，然后分解为：

- **长度** $r(\mathbf{x}) = \lVert \mathbf{I}(\mathbf{x}) - \mathbf{A} \rVert$，即像素颜色到大气光的距离；
- **方向**：论文写成球坐标 $\mathbf{I}_A(\mathbf{x}) = [r(\mathbf{x}),\ \theta(\mathbf{x}),\ \phi(\mathbf{x})]$，其中 $\theta$ 为经度、$\phi$ 为纬度。实现时不必算角度，直接用单位向量 $\mathbf{I}_A / r$ 表示方向，它是单位球面上的一个点。

> **注意：$r$ 不是亮度。** $r$ 是到 $\mathbf{A}$ 的距离，亮度可以理解为到黑色 $(0, 0, 0)$ 的距离。由于 $\mathbf{A}$ 通常很亮，离 $\mathbf{A}$ 最远的像素往往是**更暗、更鲜艳**的那个。

### 4.4 第 2 步：按方向分组，找 haze-line

1. 在单位球面上**均匀**撒 1000 个点，每个点代表一个方向，也就是一条候选 haze-line。这些点与图像无关，可以预先生成（来源需注明）。
2. 用这 1000 个点建一棵 KD-Tree。
3. 每个像素用自己的单位方向向量查询最近的采样点，得到所属 haze-line 的编号。

说明：

- 不对 $\theta, \phi$ 直接在 $[0, 2\pi] \times [0, \pi]$ 上均匀分格，因为那样在两极附近格子会挤在一起，采样不均匀；
- 不用 K-means，因为太慢，KD-Tree 查询对像素数是线性的；
- 1000 是上限，很多方向在一张图中没有像素落入，实际非空的 haze-line 会更少。

**本项目的球面采样点：自行生成（Fibonacci 球面格点）**

用 Fibonacci 格点（又称黄金螺旋）在单位球面上生成 $N = 1000$ 个近似均匀分布的点。对 $i = 0, 1, \dots, N-1$：

$$
z_i = 1 - \frac{2i + 1}{N},
\qquad
\rho_i = \sqrt{1 - z_i^2},
\qquad
\varphi_i = i \cdot \psi, \quad \psi = \pi\,(3 - \sqrt{5})
$$

$$
\mathbf{p}_i = \big(\rho_i \cos\varphi_i,\ \rho_i \sin\varphi_i,\ z_i\big)
$$

- 思路：$z$ 在 $(-1, 1)$ 上等间隔取值，保证每条等宽"纬度带"分到的点数和面积成正比；相邻两点绕 $z$ 轴转一个黄金角 $\psi \approx 137.5^\circ$，使点在经度方向上错开、不扎堆。
- 来源（报告中注明）：Á. González, *Measurement of Areas on a Sphere Using Fibonacci and Latitude–Longitude Lattices*, Mathematical Geosciences, 42(1), 2010。
- 验证：所有点的模长应为 1；统计每个点到最近邻点的距离，分布应集中（无明显扎堆或空洞），并与作者的 `TR1000.txt` 对比。
- **备用**：作者的 `TR1000.txt`（1000 个点的预计算均匀剖分）已保存在 `reference/author_sphere/TR1000.txt`，来源为作者仓库 [danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing)。自生成的点出现问题时可改用它，或用来做对比实验。

### 4.5 第 3 步：初始透射率（式 8–12）

在同一条 haze-line 上，$\lVert \mathbf{J} - \mathbf{A} \rVert$ 是常数，所以

$$
r(\mathbf{x}) = t(\mathbf{x})\,\lVert \mathbf{J} - \mathbf{A} \rVert, \qquad 0 \le t(\mathbf{x}) \le 1
\tag{8}
$$

与 $t$ 成正比。$t = 1$ 时长度最大：

$$
r_{\max} \overset{\text{def}}{=} \lVert \mathbf{J} - \mathbf{A} \rVert
\tag{9}
$$

于是

$$
t(\mathbf{x}) = \frac{r(\mathbf{x})}{r_{\max}}
\tag{10}
$$

$\mathbf{J}$ 未知，所以 $r_{\max}$ 也未知。论文的关键假设：**每条 haze-line 上离 $\mathbf{A}$ 最远的像素是无雾的（$t \approx 1$）**。于是对每条 haze-line $H$：

$$
\hat{r}_{\max}(\mathbf{x}) = \max_{\mathbf{x} \in H} \{ r(\mathbf{x}) \}
\tag{11}
$$

$$
\tilde{t}(\mathbf{x}) = \frac{r(\mathbf{x})}{\hat{r}_{\max}(\mathbf{x})}
\tag{12}
$$

**例子**：一条 haze-line 上 4 个像素的 $r$ 为 0.50、0.40、0.25、0.10，则 $\hat{r}_{\max} = 0.50$，$\tilde{t}$ 分别为 1.0、0.8、0.5、0.2。

**"离 $\mathbf{A}$ 最远"而不是"最亮"的例子**：$\mathbf{A} = (0.9,\ 0.9,\ 0.9)$，同一条线上有：

- 近处的树干 $\mathbf{I} = (0.3,\ 0.25,\ 0.2)$，较暗，$r \approx 1.13$；
- 远处的树干 $\mathbf{I} = (0.6,\ 0.58,\ 0.55)$，被雾冲淡后更亮，$r \approx 0.56$。

$\hat{r}_{\max}$ 来自较暗的近处树干。如果按"最亮"去找，就会选到被雾冲淡的那个，结果完全相反。

**计算顺序**（要遍历两遍）：

1. 对**所有**像素算 $\mathbf{I}_A$，用 KD-Tree 查出各自的 haze-line 编号；
2. 全部分完组后，在每组内取最大的 $r$，得到 $\hat{r}_{\max}$；
3. 回到每个像素，计算 $\tilde{t} = r / \hat{r}_{\max}$。

$\hat{r}_{\max}$ 依赖当前图像的像素，也依赖 $\mathbf{A}$。$\mathbf{A}$ 改变后，所有方向和长度都会变，必须整个流程重算。

**这里得到的 $\tilde{t}$ 不是最终结果。** 最大半径假设并不总是成立：有的 haze-line 像素很少，有的线上根本没有无雾像素（如天空），有的线上像素都在相近距离、$r$ 变化很小。直接用 $\tilde{t}$ 去雾会有明显的噪声和错误，所以还需要第 4、5 步。

### 4.6 第 4 步：物理下界截断（式 13–14）

**要解决的问题**：$\tilde{t}$ 估得太小，意味着认为雾太多，去雾时减掉的雾过量，$\mathbf{J}$ 的某些通道会变成负数。颜色不可能为负，所以要求出 $t$ 至少要多大，把过小的 $\tilde{t}$ 抬上去。

**推导**：对每个通道 $c$，

$$
I_c = \underbrace{t\,J_c}_{\text{物体贡献}\ \ge\ 0} + \underbrace{(1 - t)\,A_c}_{\text{雾贡献}}
$$

物体贡献的光因为 $t \ge 0$、$J_c \ge 0$ 而非负，因此雾贡献不能超过观测值：

$$
(1 - t)\,A_c \le I_c
\quad \Longrightarrow \quad
t \ge 1 - \frac{I_c}{A_c}
$$

直观地说，照片上这个通道只有 $I_c$ 这么亮，雾最多也只能占满这么多。

三个通道各给出一个下界，$t$ 必须同时满足，所以取其中最大的那个。$1 - \dfrac{I_c}{A_c}$ 最大，就是比值 $\dfrac{I_c}{A_c}$ 最小时：

$$
t_{LB}(\mathbf{x}) = 1 - \min_{c \in \{R, G, B\}} \left\{ \frac{I_c(\mathbf{x})}{A_c} \right\}
\tag{13}
$$

$$
\tilde{t}_{LB}(\mathbf{x}) = \max\big\{ \tilde{t}(\mathbf{x}),\ t_{LB}(\mathbf{x}) \big\}
\tag{14}
$$

即 $\tilde{t}$ 不低于下界时保持不变，低于下界时抬到下界。

**例子**（沿用红砖，真实 $t = 0.3$，$\mathbf{I} = (0.81,\ 0.69,\ 0.66)$，$\mathbf{A} = (0.9,\ 0.9,\ 0.9)$）：

- $\dfrac{I_R}{A_R} = 0.900,\quad \dfrac{I_G}{A_G} \approx 0.767,\quad \dfrac{I_B}{A_B} \approx 0.733$，最小值为 $0.733$；
- $t_{LB} = 1 - 0.733 \approx 0.267$，真实 $t = 0.3$ 满足下界；
- 若 $\tilde{t}$ 被估成 $0.2$：

$$
\mathbf{J} = \frac{\mathbf{I} - 0.8\,\mathbf{A}}{0.2} = \frac{(0.81,\ 0.69,\ 0.66) - (0.72,\ 0.72,\ 0.72)}{0.2} = (0.45,\ -0.15,\ -0.30)
$$

出现负值；

- 截断到 $0.267$ 后：

$$
\mathbf{J} \approx \frac{(0.81,\ 0.69,\ 0.66) - (0.66,\ 0.66,\ 0.66)}{0.267} \approx (0.56,\ 0.11,\ 0.00)
$$

没有负值，且接近真实值 $(0.6,\ 0.2,\ 0.1)$。

$t$ 恰好等于下界时，最暗的通道去雾后正好为 0。下界的含义就是"$t$ 再小一点，最暗的通道就会变负"。

**注意事项**：

- 只限制下限，$\tilde{t}$ 偏大（去雾不足）时无能为力，要靠第 5 步修正；
- 像素在三个通道上都比 $\mathbf{A}$ 亮时，$\dfrac{I_c}{A_c} > 1$，$t_{LB} < 0$，约束自动失效；
- 它和暗通道先验的思路相近，但本文只把它当作保险，主要估计仍来自 haze-line；
- $A_c$ 是分母，代码中要防止用户把某个通道调到 0。

### 4.7 第 5 步：空间正则化（式 15）

#### 4.7.1 为什么要让 $t$ 平滑

- **物理原因**：$t$ 只由距离决定。同一物体表面上相邻点的距离几乎相同，所以 $t$ 在物体内部应当平滑变化，只在物体边界处跳变。
- **$\tilde{t}$ 的问题**：$\tilde{t}$ 是逐像素估计的，相邻像素之间没有联系。同一片草地的草叶有亮有暗，会被分到不同的 haze-line，$\tilde{t}$ 就一块高一块低（论文图 6g）。个别像素所在的线不可靠时，$\tilde{t}$ 还会和周围明显不符。
- **目标**：在尽量相信 $\tilde{t}_{LB}$ 的前提下抹平不合理的起伏，同时**保留真正的物体边界**（论文图 6h）。

#### 4.7.2 思路：扣分函数

"能量" $E$ 就是一个**扣分函数**：给一整张候选透射率图 $\hat{t}$ 打分，扣分越少越好，最终答案是扣分最少的那张。扣分规则有两条：

1. **偏离原估计要扣分**（数据项）：$\hat{t}$ 与 $\tilde{t}_{LB}$ 差得越多扣得越多，按置信度加权；
2. **相邻像素不同要扣分**（平滑项）：相邻像素的 $\hat{t}$ 差得越多扣得越多，按颜色相似度加权。

两条规则互相拉扯：照抄 $\tilde{t}_{LB}$ 时第 1 条不扣分，但第 2 条扣很多；全图涂成同一个值时正好相反。最优解是两者的折中。

#### 4.7.3 式 15 与符号

$$
E(\hat{t}) =
\underbrace{\sum_{\mathbf{x}} \frac{\big[\hat{t}(\mathbf{x}) - \tilde{t}_{LB}(\mathbf{x})\big]^2}{\sigma^2(\mathbf{x})}}_{\text{数据项}}
+ \lambda
\underbrace{\sum_{\mathbf{x}} \sum_{\mathbf{y} \in N_{\mathbf{x}}} \frac{\big[\hat{t}(\mathbf{x}) - \hat{t}(\mathbf{y})\big]^2}{\lVert \mathbf{I}(\mathbf{x}) - \mathbf{I}(\mathbf{y}) \rVert^2}}_{\text{平滑项}}
\tag{15}
$$

把置信度记为 $w(\mathbf{x})$，数据项写成 $\sum_{\mathbf{x}} w(\mathbf{x})\,\big[\hat{t}(\mathbf{x}) - \tilde{t}_{LB}(\mathbf{x})\big]^2$。论文写的是 $w = 1/\sigma^2$；**本项目按作业要求使用作者代码中的 `data_term_weight` 作为 $w$**，两者的定义并不相同，见 4.7.5。

| 符号 | 含义 |
|---|---|
| $\mathbf{x}$ | 某个像素 |
| $\sum_{\mathbf{x}}$ | 对全图所有像素求和 |
| $\hat{t}(\mathbf{x})$ | 要求的最终透射率（未知数） |
| $\tilde{t}_{LB}(\mathbf{x})$ | 第 4 步得到的估计（已知） |
| $w(\mathbf{x})$ | 置信度，取值 $[0, 1]$。本项目使用作者代码的 `data_term_weight`（见 4.7.5） |
| $\sigma(\mathbf{x})$ | 论文中：像素 $\mathbf{x}$ 所在 haze-line 上 $\tilde{t}_{LB}$ 值的标准差。本项目不直接使用 |
| $N_{\mathbf{x}}$ | 像素 $\mathbf{x}$ 的上、下、左、右 4 个邻居 |
| $\sum_{\mathbf{y} \in N_{\mathbf{x}}}$ | 对 $\mathbf{x}$ 的每个邻居 $\mathbf{y}$ 求和 |
| $\lVert \mathbf{I}(\mathbf{x}) - \mathbf{I}(\mathbf{y}) \rVert^2$ | 两个相邻像素在原图中的颜色差的平方。论文写的是 RGB 距离；作者代码实际用的是**灰度**差的平方（见 4.7.6） |
| $\lambda$ | 平滑项的权重，论文取 0.1。$\lambda$ 越大结果越平滑，越小越接近 $\tilde{t}_{LB}$ |

- **用平方的原因**：差值可正可负，平方后都为正，而且差得越多扣分增长越快。
- **置信度 $w$ 的作用**：$w$ 大，表示估计可信，改动它要多扣分；$w$ 小，表示估计不可信，改动它几乎不扣分，由邻居来决定。
- **颜色差作分母的作用**：相邻像素颜色很像（很可能是同一物体）时分母小，$t$ 不同就要重罚，强制平滑；颜色差很大（很可能是物体边界）时分母大，$t$ 不同也几乎不罚，允许跳变。**哪里该平滑，由原图颜色决定。** 实现时分母要加一个很小的 $\varepsilon$，防止除以 0。

#### 4.7.4 三像素的例子

一行 3 个相邻像素，$\tilde{t}_{LB} = [0.5,\ 0.9,\ 0.5]$，中间的 0.9 可疑。把 $\lambda$ 与颜色项合并记作平滑权重 $s$，此时

$$
E = \sum_{i=1}^{3} w_i\,(\hat{t}_i - \tilde{t}_{LB,i})^2 + s_{12}\,(\hat{t}_1 - \hat{t}_2)^2 + s_{23}\,(\hat{t}_2 - \hat{t}_3)^2
$$

比较两个候选：

- 候选 A：照抄，$\hat{t} = [0.5,\ 0.9,\ 0.5]$
- 候选 B：抹平，$\hat{t} = [0.5,\ 0.5,\ 0.5]$

**情形 1**：像素 2 不可信（$w_2 = 0.01$，$w_1 = w_3 = 1$），三个像素颜色很像（$s_{12} = s_{23} = 1$）：

$$
E_A = 0 + (0.4^2 + 0.4^2) = 0.32, \qquad E_B = 0.01 \times 0.4^2 + 0 = 0.0016
$$

B 胜出：可疑值被拉回约 0.5。

**情形 2**：像素 2 可信（$w_2 = 1$），它与左右颜色差别大（$s_{12} = s_{23} = 0.01$）：

$$
E_A = 0 + 0.01 \times 0.32 = 0.0032, \qquad E_B = 1 \times 0.4^2 + 0 = 0.16
$$

A 胜出：真实的距离跳变被保留。

同一个公式，根据置信度和颜色差，自动决定该抹平还是保留。

#### 4.7.5 置信度 $w$：论文的 $1/\sigma^2$ 与作者代码的 `data_term_weight`

**(1) 论文的写法**

论文中 $w = 1/\sigma^2(\mathbf{x})$，$\sigma(\mathbf{x})$ 是像素所在 haze-line 上 $\tilde{t}_{LB}$ 值的标准差，$\sigma$ 越大越不可信。设第 $k$ 条 haze-line 为 $H_k$，含 $n_k$ 个像素：

$$
m_k = \frac{1}{n_k} \sum_{\mathbf{x} \in H_k} \tilde{t}_{LB}(\mathbf{x}),
\qquad
\sigma_k = \sqrt{\frac{1}{n_k} \sum_{\mathbf{x} \in H_k} \big[\tilde{t}_{LB}(\mathbf{x}) - m_k\big]^2}
$$

例如某线上 $\tilde{t}_{LB} = 0.2,\ 0.4,\ 0.6,\ 0.8$，则 $m = 0.5$，$\sigma = \sqrt{0.05} \approx 0.224$。

**(2) 作者代码的实际做法（本项目采用）**

来源：作者官方仓库 [danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing) 中 `non_local_dehazing.m` 第 89–100 行：

```matlab
bin_count       = accumarray(ind,1,[n_points,1]);
bin_count_map   = reshape(bin_count(ind),h,w);
bin_eval_fun    = @(x) min(1, x/50);

K_std = accumarray(ind,radius(:),[n_points,1],@std);
radius_std = reshape( K_std(ind), h, w);
radius_eval_fun = @(r) min(1, 3*max(0.001, r-0.1));
radius_reliability = radius_eval_fun(radius_std./max(radius_std(:)));
data_term_weight   = bin_eval_fun(bin_count_map).*radius_reliability;
```

`ind` 是每个像素的 haze-line 编号，`radius` 是每个像素的 $r(\mathbf{x}) = \lVert \mathbf{I}(\mathbf{x}) - \mathbf{A} \rVert$。写成公式，对像素 $\mathbf{x} \in H_k$：

$$
w(\mathbf{x}) = f_{\text{bin}}(n_k) \cdot f_{r}(\rho_k)
$$

- **像素数可靠度**：

  $$
  f_{\text{bin}}(n) = \min\!\left(1,\ \frac{n}{50}\right)
  $$

  像素数不少于 50 时为 1，否则按比例降低。代码注释的理由是：少于 50 个像素的 haze-line 不满足模型假设。

- **半径分散度可靠度**：

  $$
  s_k = \sqrt{\frac{1}{n_k - 1} \sum_{\mathbf{x} \in H_k} \big[r(\mathbf{x}) - \bar{r}_k\big]^2},
  \qquad
  \rho_k = \frac{s_k}{\max_j s_j},
  \qquad
  f_{r}(\rho) = \min\!\big(1,\ 3 \cdot \max(0.001,\ \rho - 0.1)\big)
  $$

  $s_k$ 是第 $k$ 条线上**半径 $r$** 的样本标准差（MATLAB 的 `std` 默认除以 $n - 1$；只有 1 个像素时结果为 0），$\bar{r}_k$ 是该线上 $r$ 的平均值。$\rho_k$ 是除以全图最大值后的归一化结果。$f_r$ 在 $\rho \le 0.1$ 时约为 0.003，$\rho \ge 0.433$ 时为 1，中间线性增长。

**(3) 两者的区别**

| | 论文 $1/\sigma^2$ | 作者代码 `data_term_weight` |
|---|---|---|
| 统计的量 | $\tilde{t}_{LB}$ 的标准差 | 半径 $r$ 的标准差，以及像素数 |
| 分散度与权重的关系 | 越分散，权重越**小** | 越分散，权重越**大** |

作者代码的逻辑对应论文的另一句话："如果一条 haze-line 上半径分布很窄，就看不到不同程度的雾，haze-line 假设不成立。"半径分散，说明这条线上既有近处也有远处的像素，"最远的点无雾"才可信；像素太少则统计不可靠。**本项目以作者代码为准。**

**(4) Python 转写计划**

计划把上面这段算法**原封不动地**转写成 Python 函数，作为第 5 步的置信度输入。注意：这里只转写 `data_term_weight` 本身；正则化求解（构造 $W$、$L$ 并求解）仍按 4.7.6 自己实现。

计划的接口与草稿（尚未写入代码仓库）：

```python
import numpy as np

def data_term_weight(ind, radius, n_points=1000):
    """转写自作者 MATLAB 代码 non_local_dehazing.m 第 89-100 行。
    ind:    (N,) int，每个像素的 haze-line 编号，取值 0..n_points-1
    radius: (N,) float，每个像素到大气光的距离 r
    返回:   (N,) float，每个像素的置信度
    """
    # accumarray(ind,1): 每条线的像素数
    bin_count = np.bincount(ind, minlength=n_points)
    bin_eval = np.minimum(1.0, bin_count[ind] / 50.0)

    # accumarray(ind,radius,@std): 每条线上 r 的样本标准差 (ddof=1)
    n = bin_count
    mean = np.bincount(ind, weights=radius, minlength=n_points) / np.maximum(n, 1)
    dev2 = (radius - mean[ind]) ** 2
    var = np.bincount(ind, weights=dev2, minlength=n_points) / np.maximum(n - 1, 1)
    k_std = np.where(n > 1, np.sqrt(var), 0.0)   # MATLAB: 单个元素的 std 为 0

    radius_std = k_std[ind]
    radius_reliability = np.minimum(1.0, 3 * np.maximum(0.001, radius_std / radius_std.max() - 0.1))
    return bin_eval * radius_reliability
```

MATLAB → Python 转写时要注意：

| 项目 | MATLAB | Python 中的处理 |
|---|---|---|
| 下标 | 从 1 开始 | 从 0 开始，`ind` 取值 0..999 |
| `accumarray(ind, 1)` | 按编号计数 | `np.bincount(ind, minlength=n_points)` |
| `accumarray(ind, radius, [], @std)` | 按编号求标准差，默认除以 $n-1$ | 先求每组平均，再求偏差平方和除以 $n-1$；不用 `E[r^2]-E[r]^2` 的写法，避免数值误差 |
| 单元素组的 `std` | 返回 0 | `n == 1` 时手动设为 0（`ddof=1` 会得到 NaN） |
| 空组 | 填 0 | `bincount` 自动为 0，空组不会被任何像素索引到，不影响结果 |
| `reshape` 顺序 | 按列 | 按行。只要编号和像素一一对应，逐像素结果相同 |
| `max(radius_std(:))` | 全图最大值 | `radius_std.max()`；若为 0（例如整张图颜色相同）会除以 0，需要加保护 |

`radius` 应当用和作者一致的方式计算：先对图像做 gamma 校正（默认 $\gamma = 1$，即不变），再求 $r = \lVert \mathbf{I} - \mathbf{A} \rVert$。

**验证计划**：

1. 构造只有几条 haze-line、几个像素的小例子，手算 $f_{\text{bin}}$、$s_k$、$\rho_k$、$f_r$，与函数输出逐项比对；
2. 覆盖边界情况：像素数 1（std 为 0）、像素数恰为 50、$\rho$ 恰好落在 0.1 和 0.433 附近；
3. 如有条件，用 MATLAB 或 GNU Octave 对同一组 `ind`、`radius` 运行作者的这几行代码，与 Python 结果比较最大误差。

#### 4.7.6 求解：$W$ 与 $L$

**求最小值**：$E$ 由平方项相加而成，形状像一个碗，只有一个最低点。在最低点，$E$ 对每个 $\hat{t}(\mathbf{x})$ 的偏导数都为 0：

$$
\frac{\partial E}{\partial \hat{t}(\mathbf{x})} = 0, \qquad \forall\, \mathbf{x}
$$

记相邻像素的平滑权重

$$
s_{\mathbf{x}\mathbf{y}} = \frac{1}{\lVert \mathbf{I}(\mathbf{x}) - \mathbf{I}(\mathbf{y}) \rVert^2 + \varepsilon}
$$

> 作者代码 `wls_optimization.m` 中的实际写法是 $s_{\mathbf{x}\mathbf{y}} = 1 / \big[(g(\mathbf{x}) - g(\mathbf{y}))^2 + 10^{-5}\big]$，其中 $g$ 是有雾图转成的灰度图（`rgb2gray`），即用**灰度差**代替 RGB 距离，$\varepsilon = 10^{-5}$。**本项目照搬作者做法，使用灰度差。** 注意灰度图由未做 gamma 校正的原图计算（作者代码如此）；MATLAB `rgb2gray` 的系数为 $g = 0.2989\,R + 0.5870\,G + 0.1140\,B$，Python 中按此系数计算。

对某个像素整理后得到：

$$
\hat{t}(\mathbf{x}) =
\frac{w(\mathbf{x})\,\tilde{t}_{LB}(\mathbf{x}) + \lambda \sum_{\mathbf{y} \in N_{\mathbf{x}}} s_{\mathbf{x}\mathbf{y}}\,\hat{t}(\mathbf{y})}
{w(\mathbf{x}) + \lambda \sum_{\mathbf{y} \in N_{\mathbf{x}}} s_{\mathbf{x}\mathbf{y}}}
$$

含义是：**每个像素的最终值，是它自己的估计和邻居的值的加权平均**。自己可信就更多保持自己，和邻居颜色像就更多向邻居靠拢。

全图每个像素有一个这样的方程，合起来写成矩阵形式：

$$
(W + \lambda L)\,\hat{\mathbf{t}} = W\,\tilde{\mathbf{t}}_{LB}
$$

**拉直图像**：把 $H \times W$ 的图按行展开成长度 $N = H \times W$ 的列向量，第 $r$ 行第 $c$ 列的像素编号 $i = r \cdot W + c$。2×2 图像的编号为：

$$
\begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}
\qquad
\hat{\mathbf{t}} = [\hat{t}_0,\ \hat{t}_1,\ \hat{t}_2,\ \hat{t}_3]^{\mathsf{T}}
$$

**矩阵 $W$**：$N \times N$ 对角矩阵，第 $i$ 个对角元为像素 $i$ 的置信度 $w_i$，其余为 0：

$$
W =
\begin{bmatrix}
w_0 & 0 & 0 & 0 \\
0 & w_1 & 0 & 0 \\
0 & 0 & w_2 & 0 \\
0 & 0 & 0 & w_3
\end{bmatrix}
$$

**矩阵 $L$（图拉普拉斯矩阵）**：

$$
L_{ij} =
\begin{cases}
\displaystyle\sum_{k \in N_i} s_{ik}, & i = j \\[2ex]
-s_{ij}, & i \ne j \text{ 且 } i, j \text{ 相邻} \\[1ex]
0, & \text{其他}
\end{cases}
$$

2×2 例子，相邻对 $(0,1), (0,2), (1,3), (2,3)$ 的权重分别为 $a, b, c, d$（0 和 3 是对角方向，不算邻居）：

$$
L =
\begin{bmatrix}
a+b & -a & -b & 0 \\
-a & a+c & 0 & -c \\
-b & 0 & b+d & -d \\
0 & -c & -d & c+d
\end{bmatrix}
$$

数值例子：像素 0、1、2 颜色几乎相同（$a = b = 100$），像素 3 颜色差别很大（$c = d = 1$）：

$$
L =
\begin{bmatrix}
200 & -100 & -100 & 0 \\
-100 & 101 & 0 & -1 \\
-100 & 0 & 101 & -1 \\
0 & -1 & -1 & 2
\end{bmatrix}
$$

0、1、2 之间连接很强，会被拉成相近的 $t$；它们与 3 的连接很弱，3 可以保持不同的值，边界由此得以保留。

$L$ 的性质：

- 对称：$L_{ij} = L_{ji}$；
- 每行之和为 0；
- $(L\hat{\mathbf{t}})_i = \sum_{j \in N_i} s_{ij}\,(\hat{t}_i - \hat{t}_j)$，$\hat{\mathbf{t}}$ 为常数时 $L\hat{\mathbf{t}} = \mathbf{0}$，不产生惩罚；
- 每行最多 5 个非零元（边缘像素 3 个邻居，角点 2 个），是稀疏矩阵。

**组装与求解**：系数矩阵 $W + \lambda L$ 仍是对称稀疏矩阵，右端是长度 $N$ 的向量，第 $i$ 个元素为 $w_i\,\tilde{t}_{LB,i}$。交给稀疏线性方程求解器解出 $\hat{\mathbf{t}}$，再按行排回 $H \times W$。一张 1000×750 的图 $N = 75$ 万，非零元约 $5N \approx 375$ 万个。实现时只记录非零元的行号、列号和值，用稀疏矩阵库构造。

**关于 $\lambda$ 的系数（已核实）**：如果严格按式 15 的写法，$\sum_{\mathbf{x}} \sum_{\mathbf{y} \in N_{\mathbf{x}}}$ 会把每对邻居 $(\mathbf{x}, \mathbf{y})$ 和 $(\mathbf{y}, \mathbf{x})$ 各算一次，求导后 $L$ 前面的系数是 $2\lambda$。作者代码构造拉普拉斯矩阵时每对邻居只算一次，方程就是上面的 $(W + \lambda L)\,\hat{\mathbf{t}} = W\,\tilde{\mathbf{t}}_{LB}$，$\lambda = 0.1$ 直接使用。**本项目沿用作者的约定。**

**作者求解器中的其他处理**（`wls_optimization.m`，**本项目照搬**）：

- 传入的置信度先做 min-max 归一化到 $[0, 1]$；
- **顶行边界条件**：第一行中置信度 $< 0.6$ 的像素，置信度改为 $0.8$，$\tilde{t}_{LB}$ 改为所在列的最小值。目的是给图像顶部（通常是天空）一个边界条件。论文没有提到这一点；
- 用稀疏直接求解（MATLAB 的 `A\b`）。Python 中对应 `scipy.sparse.linalg.spsolve`。

### 4.8 第 6 步：去雾（式 16）

由式 1 反解：

$$
\hat{\mathbf{J}}(\mathbf{x}) = \frac{\mathbf{I}(\mathbf{x}) - \big[1 - \hat{t}(\mathbf{x})\big]\,\mathbf{A}}{\hat{t}(\mathbf{x})}
\tag{16}
$$

$\hat{t}$ 很小时除法会放大噪声，需要给 $\hat{t}$ 设一个最小值。论文显示结果时还做了全局线性对比度拉伸（两端各裁掉 0.5% 的像素），因为去雾结果通常比较暗。

作者代码 `non_local_dehazing.m` 中的相关处理（**本项目照搬**）：

- **$\tilde{t}$ 的截断**：在和下界 $t_{LB}$ 取最大值之前，先把 $\tilde{t}$ 限制在 $[0.1, 1]$（`trans_min = 0.1`）；
- **去雾公式**：$\hat{\mathbf{J}} = \big[\mathbf{I} - (1 - 1.06\,\hat{t})\,\mathbf{A}\big] / \max(\hat{t},\ 0.1)$。其中 `leave_haze = 1.06` 是故意保留一点雾，让结果更自然（设为 1 即完全去雾）；分母的 0.1 就是 $\hat{t}$ 的最小值。结果再截断到 $[0, 1]$；
- **gamma 校正**：输入先做 $\mathbf{I}^{\gamma}$，输出再做 $\hat{\mathbf{J}}^{1/\gamma}$，默认 $\gamma = 1$（即不做校正）。作者 README 建议新图片先用 $\gamma = 1$；
- **对比度拉伸**（作者的 `adjust.m`，参数 `[0.005, 0.995]`），步骤如下：
  1. 三个通道统一做线性归一化：$\mathbf{J} \leftarrow (\mathbf{J} - \min \mathbf{J}) / \max(\mathbf{J} - \min \mathbf{J})$，最小、最大值取自全部三个通道；
  2. 对每个通道 $c$，用 MATLAB `stretchlim` 求出累计 0.5% 和 99.5% 处的灰度值，记为 $\ell_c$（下限）和 $h_c$（上限）；
  3. 为避免白平衡被大幅改变，修正上下限（$\bar{h}$、$\bar{\ell}$ 为三个通道的平均值）：

     $$
     h_c \leftarrow \max(h_c,\ 0.2), \qquad
     h_c \leftarrow 0.2\,h_c + 0.8\,\max(h_c,\ \bar{h}), \qquad
     \ell_c \leftarrow 0.2\,\ell_c + 0.8\,\min(\ell_c,\ \bar{\ell})
     $$

  4. 用 MATLAB `imadjust` 逐通道线性映射并截断：$J_c \leftarrow \operatorname{clip}\!\big((J_c - \ell_c) / (h_c - \ell_c),\ 0,\ 1\big)$。

  `stretchlim` 和 `imadjust` 是 MATLAB 内置函数。Python 中需要按其文档行为复现，其中 `stretchlim` 基于 256 级直方图求百分位，转写时要对照 MATLAB 文档核对细节。

> **注**：这些处理来自作者代码 `non_local_dehazing.m`、`wls_optimization.m`、`adjust.m`，论文中没有写明（对比度拉伸除外）。本项目决定照搬，报告中需注明来源，并说明它们是工程处理而非论文算法本身。

### 4.9 步骤小结

| 步骤 | 输入 → 输出 | 依据 | 对应评分 |
|---|---|---|---|
| 1 平移、分离方向与长度 | $\mathbf{I}, \mathbf{A} \to r$, 方向 | 式 4：方向与 $t$ 无关，长度与 $t$ 成正比 | 透射率估计 |
| 2 分组 | 方向 → haze-line 编号 | 同一 $\mathbf{J}$ 的像素方向相同 | 透射率估计 |
| 3 初始估计 | $r$, 编号 $\to \tilde{t} = r / \hat{r}_{\max}$ | 每条线上离 $\mathbf{A}$ 最远的像素无雾 | 透射率估计 |
| 4 下界截断 | $\tilde{t} \to \tilde{t}_{LB}$ | $\mathbf{J} \ge 0$ | 透射率估计 / 正则化 |
| 5 正则化 | $\tilde{t}_{LB}$, 置信度, $\mathbf{I} \to \hat{t}$ | $t$ 分段平滑，不可信处由邻居补 | 正则化与去雾 |
| 6 去雾 | $\hat{t}, \mathbf{I}, \mathbf{A} \to \hat{\mathbf{J}}$ | 式 1 反解 | 正则化与去雾 |

---

## 5. 结果展示与参数调整

- 同时显示：输入图 $\mathbf{I}$、初始透射率 $\tilde{t}$、最终透射率 $\hat{t}$（灰度或伪彩色）、去雾结果 $\hat{\mathbf{J}}$。
- 大气光 $\mathbf{A}$ 用三个滑块（R、G、B）调整。$\mathbf{A}$ 决定 haze-line 的原点，影响最大：$\mathbf{A}$ 偏了，所有方向都偏，结果会偏色或去雾不足/过度。每次调整 $\mathbf{A}$ 都要重跑整个流程。
- 支持保存当前的透射率图和去雾结果。
- $\lambda$、球面采样点数等参数使用默认值，可放到实验部分做对比。

---

## 6. 额外部分：噪声鲁棒性实验（论文 5.1 节）

### 6.1 论文的做法

- 数据：Fattal 的合成数据集，由无雾图和合成深度图按式 1 生成，真实 $t$ 和 $\mathbf{J}$ 已知；
- 加噪：在 $[0, 1]$ 范围的有雾图上加独立同分布、零均值高斯噪声（每个像素、每个通道独立抽样），$\sigma_n = 0.01,\ 0.025,\ 0.05$；
- 评价：在非天空像素上计算透射率和去雾图相对真值的 L1 误差（平均绝对误差）；
- 结论：噪声越大误差越大，但相对其他方法的排名不变。

作业要求在**自选的有雾图像**上做。真实照片没有真值，不能直接照搬 L1 误差，因此设计如下方案。

### 6.2 实验步骤

1. **测试图像**（已选定，位于 `pictures/`）：

   | 文件 | 尺寸（宽×高） | 内容 |
   |---|---|---|
   | `city_hazed.png` | 682×1024 | 浓雾中的高楼，左侧大片天空，左下是被雾遮住的树林；颜色以灰色为主 |
   | `forest_hazed.png` | 682×1024 | 雾中的林间道路，中上部是一条天空，两侧是深色树木，远处逐渐被雾遮住 |

   两张图都是 RGBA 格式（多一个透明度通道），读入后只保留 RGB 三个通道。约 70 万像素，在建议范围内，不需要缩小。`city_hazed.png` 天空面积大、颜色单一，属于论文提到的容易失效的情况（大气光与场景颜色接近，haze-line 难以区分），可以作为分析的对象。
2. **固定参数**：所有噪声等级使用同一个 $\mathbf{A}$（由无噪声原图确定）、同样的 $\lambda$ 和采样点数，使差异只来自噪声。
3. **加噪**：
   - 等级：$\sigma_n = 0$（基准）、$0.01$、$0.025$、$0.05$，可再加一档更大的（如 $0.1$）以观察失效；
   - 加噪公式：

     $$
     \mathbf{I}_{\text{noisy}}(\mathbf{x}) = \mathbf{I}(\mathbf{x}) + \mathbf{n}(\mathbf{x}), \qquad n_c(\mathbf{x}) \sim \mathcal{N}(0,\ \sigma_n^2)\ \text{独立同分布}
     $$

   - 固定随机种子，保证可复现；
   - 加噪后截断到 $[0, 1]$（论文未说明，此处为本项目的选择，报告中注明）。
4. **运行完整流程**：每个等级都得到 $\tilde{t}$、$\hat{t}$、$\hat{\mathbf{J}}$ 并保存。
5. **重复**：每个等级用 3–5 个不同种子，报告平均值 ± 标准差。

### 6.3 评价方法

**本项目只采用方式 A：以无噪声结果为参考。**

以 $\sigma_n = 0$ 时的 $\hat{t}_0$、$\hat{\mathbf{J}}_0$ 为参考，计算

$$
\text{L1}_t = \frac{1}{|\Omega|} \sum_{\mathbf{x} \in \Omega} \big| \hat{t}_{\sigma}(\mathbf{x}) - \hat{t}_0(\mathbf{x}) \big|,
\qquad
\text{L1}_J = \frac{1}{3|\Omega|} \sum_{\mathbf{x} \in \Omega} \sum_{c} \big| \hat{J}_{\sigma,c}(\mathbf{x}) - \hat{J}_{0,c}(\mathbf{x}) \big|
$$

其中 $\Omega$ 为参与统计的像素集合（全图或非天空区域），可补充 PSNR / SSIM。衡量的是**稳定性**（因噪声偏离了多少），不是绝对准确度，因为无噪声结果本身也不是真值，报告中要说明这一点。

（方式 B，即合成带真值的有雾图，本项目不采用。）

**非天空区域：由计算得出，不手动绘制**

天空的特点是距离近乎无穷远，透射率接近 0。因此用无噪声运行得到的 $\hat{t}_0$ 设阈值：

$$
\Omega_{\text{sky}} = \{\, \mathbf{x} \mid \hat{t}_0(\mathbf{x}) < \tau \,\},
\qquad
\Omega_{\text{non-sky}} = \{\, \mathbf{x} \mid \hat{t}_0(\mathbf{x}) \ge \tau \,\}
$$

- 掩膜只由无噪声结果计算一次，所有噪声等级共用同一个 $\Omega$，保证比较的是同一批像素；
- 阈值取 $\tau = 0.2$：看过两张图的 $\hat{t}_0$ 直方图和掩膜叠加图后确定（作者代码中 $t$ 的下限是 0.1，天空像素集中在 0.1–0.15 附近）。$\tau = 0.2$ 时两张图的掩膜都不会盖到建筑或树木；`city_hazed.png` 的 $\hat{t}_0$ 在天空中自上而下逐渐变大，掩膜只覆盖天空上部，报告中需说明它代表"$\hat{t}_0$ 很小的区域"，不完全等于语义上的天空；
- 为检验结论是否依赖 $\tau$，报告 2–3 个不同 $\tau$ 下的结果；
- 可选：去掉面积很小的孤立区域，使掩膜更干净；
- 生成的掩膜要叠加在原图上保存出来，人工检查是否合理（只看，不手动修改）；
- 同时报告全图和非天空两组数值。

### 6.4 输出

- 对比大图：每行一个噪声等级，列依次为输入、$\tilde{t}$、$\hat{t}$、$\hat{\mathbf{J}}$；
- 误差表：行为噪声等级，列为 $\text{L1}_t$、$\text{L1}_J$（及 PSNR / SSIM），分全图和非天空两组；
- 折线图：横轴为噪声等级 $\sigma_n$，纵轴为误差。

### 6.5 预期现象与分析要点

以下是依据原理的预期，必须用实际结果验证，不能直接当作结论写入：

1. **浓雾区域最敏感**：浓雾处颜色接近 $\mathbf{A}$，$r$ 很小，同样的噪声让方向偏得更多，像素容易分错 haze-line。
2. **正则化的作用**：预期 $\tilde{t}$ 随噪声变化很大，$\hat{t}$ 稳定得多。
3. **去雾放大噪声**：由式 16，

   $$
   \hat{\mathbf{J}} = \frac{\mathbf{I} + \mathbf{n} - (1 - \hat{t})\,\mathbf{A}}{\hat{t}} = \frac{\mathbf{I} - (1 - \hat{t})\,\mathbf{A}}{\hat{t}} + \frac{\mathbf{n}}{\hat{t}}
   $$

   噪声被放大 $1/\hat{t}$ 倍，远处（$\hat{t}$ 小）更严重。可对比"用 $\hat{t}_0$ 还原加噪图"和"用加噪图自己估计的 $\hat{t}$ 还原"，区分噪声来自模型放大还是来自透射率估计。
4. **$\hat{r}_{\max}$ 被拉高**：取最大值对噪声敏感，$\hat{r}_{\max}$ 可能偏大，$\tilde{t}$ 整体偏小。
5. **置信度变化**：比较不同噪声下 `data_term_weight` 的分布。
6. **失效点**：观察从哪一档噪声开始结果明显变差，以及坏在哪里。

---

## 7. 方法的局限（论文第 5.2、6 节）

- 有的 haze-line 上没有无雾像素，最大半径假设不成立（如论文 Cityscape 中的红色建筑），只能靠正则化从其他区域传播信息来弥补；
- 大气光远比场景亮或雾极浓时，大多数像素指向相近的方向，haze-line 难以区分；
- 与 $\mathbf{A}$ 共线的颜色无法区分（式 7）：

  $$
  \mathbf{J}_1 - \mathbf{A} = \alpha\,(\mathbf{J}_2 - \mathbf{A}) \quad \Longrightarrow \quad \mathbf{J}_1 = (1 - \alpha)\,\mathbf{A} + \alpha\,\mathbf{J}_2
  \tag{7}
  $$

  此时 $\mathbf{J}_1$、$\mathbf{J}_2$ 落在同一条 haze-line 上，会被还原成同一种颜色。这是所有单幅图像去雾方法共有的问题。

---

## 8. 实施计划与待定事项

**编程语言**：Python（已决定）。计划使用的库：NumPy（数组运算）、SciPy（`scipy.spatial.KDTree` 做最近邻查询，`scipy.sparse` 与 `scipy.sparse.linalg.spsolve` 构造并求解稀疏方程）、图像读写库（如 imageio 或 Pillow）、Matplotlib（绘图）。界面框架待定。

**实施顺序**：

1. 自行生成 1000 个 Fibonacci 球面格点（4.4 节，注明来源），实现第 1–3 步，输出 $\tilde{t}$；
2. 实现第 4 步下界截断（含作者的 $\tilde{t}$ 先截断到 $[0.1, 1]$）；
3. 将作者的 `data_term_weight` 原封不动地转写为 Python（4.7.5 (4)），并用手算小例子验证；
4. 实现第 5 步（构造 $W$、$L$ 并求解，照搬作者的灰度差平滑权重、置信度归一化和顶行边界条件）和第 6 步（照搬 `leave_haze`、gamma、`adjust` 对比度拉伸），接入 `data_term_weight`；
5. 正确性检查：各中间结果（$r$、haze-line 编号、$\tilde{t}$、$w$、$\hat{t}$）的取值范围和图像是否合理；条件允许时，用 MATLAB 或 GNU Octave 在同一输入上运行作者代码，与我们的结果对比；
6. 实现展示界面（显示 $\mathbf{I}$、$\tilde{t}$、$\hat{t}$、$\hat{\mathbf{J}}$，调整 $\mathbf{A}$，保存结果）；
7. 编写噪声实验脚本（方式 A，计算得到的天空掩膜），产出图表并分析。

**已解决**：

- [x] 编程语言：Python
- [x] `data_term_weight` 的公式与常数（作者代码 `non_local_dehazing.m` 第 89–100 行，见 4.7.5）
- [x] $\lambda$ 的系数约定：沿用作者代码，方程为 $(W + \lambda L)\,\hat{\mathbf{t}} = W\,\tilde{\mathbf{t}}_{LB}$，$\lambda = 0.1$
- [x] 作者代码中 $\hat{t}$ 的最小值为 0.1
- [x] 作者代码中的工程处理**全部照搬**：灰度差平滑权重、置信度 min-max 归一化、顶行边界条件、$\tilde{t}$ 先截断到 $[0.1, 1]$、`leave_haze = 1.06`、gamma 校正、`adjust` 对比度拉伸
- [x] 球面采样点：自行生成（Fibonacci 格点），作者的 `TR1000.txt` 保存在 `reference/author_sphere/` 备用
- [x] 测试图像：`pictures/city_hazed.png`、`pictures/forest_hazed.png`
- [x] 噪声实验只采用方式 A（以无噪声结果为参考）
- [x] 天空掩膜由 $\hat{t}_0 < \tau$ 计算得出，不手动绘制
- [x] 天空掩膜阈值 $\tau = 0.2$

**待定**：

- [ ] 界面框架
- [ ] 两张测试图的大气光 $\mathbf{A}$ 初始值（作业要求 $\mathbf{A}$ 可调；初始值可以手动从天空区域取色，或另行估计）

### 8.1 代码框架

项目按四个步骤组织，框架已搭好，函数尚未实现。每个函数的输入输出、对应公式和 REPORT 章节写在各自的 docstring 中。

| 步骤 | 内容 | 模块与主要函数 |
|---|---|---|
| 1 | 输入预处理（可选加噪声）+ RGB 坐标平移 | `preprocess.py`：`load_image`（RGBA→RGB）、`add_gaussian_noise`、`gamma_correct`、`translate_to_airlight`（得到 $\mathbf{I}_A$、$r$、单位方向） |
| 2 | 生成 KD-Tree 并分类，计算初始透射率并截断 | `sphere.py`：`fibonacci_sphere`、`load_tr1000`；`haze_lines.py`：`assign_haze_lines`、`estimate_initial_transmission`（式 11–12）、`transmission_lower_bound`（式 13）、`clip_transmission`（$[0.1, 1]$ 截断 + 式 14） |
| 3 | 计算 $W$ 与 $L$ 并完成正则化 | `confidence.py`：`data_term_weight`；`regularization.py`：`rgb_to_gray`、`normalize_weight`、`apply_top_row_boundary`、`build_data_matrix`（$W$）、`build_laplacian`（$\lambda L$）、`regularize_transmission` |
| 4 | 去雾，输出去雾图和最终透射率，计算误差并评价 | `dehaze.py`：`recover_radiance`（式 16）、`inverse_gamma`、`adjust`；`metrics.py`：`sky_mask`、`l1_error`、`psnr` |

- `config.py` 的 `DehazeConfig` 集中保存所有参数，默认值来自论文和作者代码；
- `pipeline.py` 的 `run_dehazing` 串联步骤 1–4，返回 `DehazeResult`，其中保留了全部中间结果（$r$、haze-line 编号、$\tilde{t}$、$t_{LB}$、$\tilde{t}_{LB}$、置信度、$\hat{t}$、$\hat{\mathbf{J}}$），供展示和分析使用；
- `scripts/run_single.py`：单张图去雾并保存结果；`scripts/noise_experiment.py`：噪声实验（方式 A）；
- `tests/`：单元测试，用例取自本文中的手算例子（红砖下界、四像素 $\tilde{t}$、2×2 拉普拉斯矩阵等）；
- 数据约定：图像为 $(H, W, 3)$、$[0, 1]$ 的 float64；$\mathbf{A}$ 为 $(3,)$ 向量；需要展开成向量时按行展开，编号 $i = r \cdot W + c$；haze-line 编号从 0 开始；
- 展示界面（第 5 节）等界面框架确定后再加。

---

## 附录：给新会话 AI 助手的快速入门

> 这一节写给上下文被清空后接手的 AI 助手，不属于课程报告正文，**提交作业前删除**。

**项目**：媒体计算课程大作业，第 13 题"基于 Non-Local Image Dehazing 的单幅图像去雾"，单人完成。题目要求、评分和过程规范见 `pdf/` 目录：`大作业选题要求.pdf`（本题要求）、`大作业整体说明.pdf`、`大作业_AI使用说明.pdf`，论文原文是 `pdf/Berman_Non-Local_Image_Dehazing_CVPR_2016_paper.pdf`。算法理解和实验计划就是本文第 1–8 节，先读它们，不要重新推导。

**进度（截至 2026.12.07 03:07）**：
- 完成了论文理解和实验规划（本文档），并**搭好了 Python 项目框架**（见 8.1 节和 README.md）：`dehaze/` 包按四个步骤分模块，函数只有签名和 docstring，函数体都是 `raise NotImplementedError`，**还没有实现任何算法**。
- 已找到作者官方 MATLAB 实现：[danaberman/non-local-dehazing](https://github.com/danaberman/non-local-dehazing)（`non_local_dehazing.m`、`wls_optimization.m`、`adjust.m`）。用户决定：`data_term_weight` **原封不动地转写为 Python**（草稿见 4.7.5 (4)）；作者代码中的工程处理**全部照搬**（见 4.7.6、4.8）；球面采样点**自行生成**（Fibonacci 格点，见 4.4），作者的 `TR1000.txt` 保存在 `reference/author_sphere/` 备用（`reference/` 在 .gitignore 中，不纳入版本管理）。
- 测试图像在 `pictures/`（`city_hazed.png`、`forest_hazed.png`，682×1024，RGBA，读入时去掉透明度通道）。噪声实验**只用方式 A**，天空掩膜**用 $\hat{t}_0 < \tau$ 计算**（见 6.3）。
- 当前环境的 Python 是 3.15，**没有安装 numpy 等依赖**；依赖列在 `requirements.txt`。
- 下一步：按第 8 节的实施顺序逐个实现模块。仍待定：界面框架、两张图的 $\mathbf{A}$ 初始值。阈值 $\tau$ 已定为 0.2。
- Git：`main` 分支只有 `6beefb3 Initialized`；所有新增和修改都未提交。

**必须遵守的规则**：
1. **每一轮对话都要追加到 `AI_log.md`**，格式照抄该文件开头的示例和已有条目：
   - `### YYYY.MM.DD HH:MM`（用 `date` 命令取本地时间，不写时区）；
   - `- user:` 后面是用户原话；
   - `- Claude Opus 5.5:`（或当前模型名）后面是**你在对话框里给出的最终回答，一字不改**。不能另写一个总结版。做法是先定好最终回答，再把同样的文字写进日志；
   - 有文件改动时加 `- 修改内容：`，列出改动的文件，**不列 `AI_log.md` 本身**；
   - 有 Git 提交时加 `- Git提交：`，写短 commit ID 和 message；
   - 条目之间用 `=====` 分隔线隔开。
   - 用户明确决定**只用这个格式，不采用课程文档里的格式**（完整 commit ID、时区、"采用、修正与验证"栏等）。不要再建议改格式。
2. **只在用户要求时才提交 Git。** 提交要细粒度，每次围绕一个能说清目的的改动。
3. **核心算法要按本文的描述自己实现**，不能直接用作者的核心代码。作者代码只能用来对比结果；`data_term_weight` 是作业指定使用的，按 4.7.5 转写。允许调用 KD-Tree / 最近邻、稀疏线性求解器、数组运算、图像读写和绘图库；球面采样点要注明来源。

**用户情况**：使用中文交流。用户在逐步理解算法，常问"这个符号是什么意思""为什么要这样做"。解释时从直觉讲起，给出带具体数字的小例子，给出的说法要准确；不确定的内容（比如作者代码细节）要明说"待核实"。本文中的公式用 LaTeX 书写，以后新增公式也保持这个写法。
