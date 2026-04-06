# 1、微积分

在2500年前，古希腊人把一个多边形分成三角形，并把它们的面积相加，才找到计算多边形面积的方法。 为了求出曲线形状（比如圆）的面积，古希腊人在这样的形状上刻内接多边形。 如图所示，内接多边形的等长边越多，就越接近圆。 这个过程也被称为*逼近法*（method of exhaustion）。

![image-20260406163817859](./D2L学习笔记：微积分、自动微分和概率.assets/image-20260406163817859.png)

事实上，逼近法就是*积分*（integral calculus）的起源。 2000多年后，微积分的另一支，*微分*（differential calculus）被发明出来。 在微分学最重要的应用是优化问题，即考虑如何把事情做到最好。 正如先前讨论的那样， 这种问题在深度学习中是无处不在的。

在深度学习中，我们“训练”模型，不断更新它们，使它们在看到越来越多的数据时变得越来越好。 通常情况下，变得更好意味着最小化一个*损失函数*（loss function）， 即一个衡量“模型有多糟糕”这个问题的分数。 最终，我们真正关心的是生成一个模型，它能够在从未见过的数据上表现良好。 但“训练”模型只能将模型与我们实际能看到的数据相拟合。 因此，我们可以将拟合模型的任务分解为两个关键问题：

- *优化*（optimization）：用模型拟合观测数据的过程；
- *泛化*（generalization）：数学原理和实践者的智慧，能够指导我们生成出有效性超出用于训练的数据集本身的模型。

为了帮助读者在后面的章节中更好地理解优化问题和方法， 本节提供了一个非常简短的入门教程，帮助读者快速掌握深度学习中常用的微分知识。

## 1.1、导数和微分

我们首先讨论导数的计算，这是几乎所有深度学习优化算法的关键步骤。 在深度学习中，我们通常选择对于模型参数可微的损失函数。 简而言之，对于每个参数， 如果我们把这个参数*增加*或*减少*一个无穷小的量，可以知道损失会以多快的速度增加或减少，

假设我们有一个函数𝑓:ℝ→ℝ，其输入和输出都是标量。 (**如果𝑓的导数存在，这个极限被定义为**)
$$
f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$
如果𝑓′(𝑎)存在，则称𝑓在𝑎处是*可微*（differentiable）的。 如果𝑓在一个区间内的每个数上都是可微的，则此函数在此区间中是可微的。 我们可以将导数𝑓′(𝑥)解释为𝑓(𝑥)相对于𝑥的*瞬时*（instantaneous）变化率。 所谓的瞬时变化率是基于𝑥中的变化ℎ，且ℎ接近0。

为了更好地解释导数，让我们做一个实验。 (**定义$𝑢=𝑓(𝑥)=3𝑥^2−4𝑥$**)如下：

```python
%matplotlib inline
import numpy as np
from matplotlib_inline import backend_inline
from d2l import torch as d2l


def f(x):
    return 3 * x ** 2 - 4 * x
```

[**通过令𝑥=1并让ℎ接近0，**] 公式中(**$\frac{𝑓(𝑥+ℎ)−𝑓(𝑥)}{ℎ}$的数值结果接近2**)。 虽然这个实验不是一个数学证明，但稍后会看到，当𝑥=1时，导数𝑢′是2。

```python
def numerical_lim(f, x, h):
    return (f(x + h) - f(x)) / h

h = 0.1
for i in range(5):
    print(f'h={h:.5f}, numerical limit={numerical_lim(f, 1, h):.5f}')
    h *= 0.1
```

输出：

```
h=0.10000, numerical limit=2.30000
h=0.01000, numerical limit=2.03000
h=0.00100, numerical limit=2.00300
h=0.00010, numerical limit=2.00030
h=0.00001, numerical limit=2.00003
```

让我们熟悉一下导数的几个等价符号。 给定𝑦=𝑓(𝑥)，其中𝑥和𝑦分别是函数𝑓的自变量和因变量。以下表达式是等价的：
$$
𝑓'(𝑥)=𝑦'=\frac{𝑑𝑦}{𝑑𝑥}=\frac{𝑑f}{𝑑𝑥}=\frac{𝑑}{𝑑𝑥}𝑓(𝑥)=𝐷𝑓(𝑥)=𝐷_𝑥𝑓(𝑥),
$$
其中符号$\frac{𝑑}{𝑑𝑥}$和𝐷是*微分运算符*，表示*微分*操作。 我们可以使用以下规则来对常见函数求微分：

- 𝐷𝐶=0（𝐶是一个常数）
- $𝐷𝑥^𝑛$=$𝑛𝑥^{𝑛−1}$（*幂律*（power rule），𝑛是任意实数）
- $𝐷𝑒^𝑥=𝑒^𝑥$
- $𝐷 ln(𝑥)=\frac1x$

为了微分一个由一些常见函数组成的函数，下面的一些法则方便使用。 假设函数𝑓和𝑔都是可微的，𝐶是一个常数，则：

*常数相乘法则*
$$
\frac{d}{dx}[C f(x)] = C \frac{d}{dx} f(x)
$$
*加法法则*
$$
\frac{d}{dx}[f(x) + g(x)] = \frac{d}{dx} f(x) + \frac{d}{dx} g(x)
$$
*乘法法则*
$$
\frac{d}{dx}[f(x)g(x)] = f(x)\frac{d}{dx}[g(x)] + g(x)\frac{d}{dx}[f(x)]
$$
*除法法则*
$$
\frac{d}{dx}\left[\frac{f(x)}{g(x)}\right] =
\frac{g(x)\frac{d}{dx}[f(x)] - f(x)\frac{d}{dx}[g(x)]}{[g(x)]^2}
$$
现在我们可以应用上述几个法则来计算$𝑢'=𝑓'(𝑥)=3\frac{𝑑}{𝑑𝑥}𝑥^2−4\frac{𝑑}{𝑑𝑥}𝑥=6𝑥−4$。 令𝑥=1，我们有𝑢′=2：在这个实验中，数值结果接近2， 这一点得到了在本节前面的实验的支持。 当𝑥=1时，此导数也是曲线𝑢=𝑓(𝑥)切线的斜率。

[**为了对导数的这种解释进行可视化，我们将使用`matplotlib`**]， 这是一个Python中流行的绘图库。 要配置`matplotlib`生成图形的属性，我们需要(**定义几个函数**)。 在下面，`use_svg_display`函数指定`matplotlib`软件包输出svg图表以获得更清晰的图像。

注意，注释`#@save`是一个特殊的标记，会将对应的函数、类或语句保存在`d2l`包中。 因此，以后无须重新定义就可以直接调用它们（例如，`d2l.use_svg_display()`）。

```python
def use_svg_display():  #@save
    """使用svg格式在Jupyter中显示绘图"""
    backend_inline.set_matplotlib_formats('svg')
```

我们定义`set_figsize`函数来设置图表大小。 注意，这里可以直接使用`d2l.plt`，因为导入语句 `from matplotlib import pyplot as plt`已标记为保存到`d2l`包中。

```python
def set_figsize(figsize=(3.5, 2.5)):  #@save
    """设置matplotlib的图表大小"""
    use_svg_display()
    d2l.plt.rcParams['figure.figsize'] = figsize
```

下面的`set_axes`函数用于设置由`matplotlib`生成图表的轴的属性。

```python
#@save
def set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend):
    """设置matplotlib的轴"""
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.set_xscale(xscale)
    axes.set_yscale(yscale)
    axes.set_xlim(xlim)
    axes.set_ylim(ylim)
    if legend:
        axes.legend(legend)
    axes.grid()
```

通过这三个用于图形配置的函数，定义一个`plot`函数来简洁地绘制多条曲线， 因为我们需要在整个书中可视化许多曲线。

```python
#@save
def plot(X, Y=None, xlabel=None, ylabel=None, legend=None, xlim=None,
         ylim=None, xscale='linear', yscale='linear',
         fmts=('-', 'm--', 'g-.', 'r:'), figsize=(3.5, 2.5), axes=None):
    """绘制数据点"""
    if legend is None:
        legend = []

    set_figsize(figsize)
    axes = axes if axes else d2l.plt.gca()

    # 如果X有一个轴，输出True
    def has_one_axis(X):
        return (hasattr(X, "ndim") and X.ndim == 1 or isinstance(X, list)
                and not hasattr(X[0], "__len__"))

    if has_one_axis(X):
        X = [X]
    if Y is None:
        X, Y = [[]] * len(X), X
    elif has_one_axis(Y):
        Y = [Y]
    if len(X) != len(Y):
        X = X * len(Y)
    axes.cla()
    for x, y, fmt in zip(X, Y, fmts):
        if len(x):
            axes.plot(x, y, fmt)
        else:
            axes.plot(y, fmt)
    set_axes(axes, xlabel, ylabel, xlim, ylim, xscale, yscale, legend)
```

现在我们可以[**绘制函数𝑢=𝑓(𝑥)及其在𝑥=1处的切线𝑦=2𝑥−3**]， 其中系数2是切线的斜率。

```python
x = np.arange(0, 3, 0.1)
plot(x, [f(x), 2 * x - 3], 'x', 'f(x)', legend=['f(x)', 'Tangent line (x=1)'])
```

![image-20260406165108416](./D2L学习笔记：微积分、自动微分和概率.assets/image-20260406165108416.png)

## 1.2、偏导数

到目前为止，我们只讨论了仅含一个变量的函数的微分。 在深度学习中，函数通常依赖于许多变量。 因此，我们需要将微分的思想推广到*多元函数*（multivariate function）上。

设$𝑦=𝑓(𝑥_1,𝑥_2,…,𝑥_𝑛)$是一个具有𝑛个变量的函数。 𝑦关于第𝑖个参数$𝑥_𝑖$的*偏导数*（partial derivative）为：
$$
\frac{\partial{y}}{\partial{x_i}}=\lim_{h\to0}\frac{𝑓(𝑥_1,…,𝑥_{𝑖−1},𝑥_{𝑖}+ℎ,𝑥_{𝑖+1},…,𝑥_𝑛)-𝑓(𝑥_1,…,𝑥_{𝑖},…,𝑥_𝑛)}{h}
$$
为了计算$\frac{∂𝑦}{∂𝑥_𝑖}$， 我们可以简单地将$𝑥_1,…,𝑥_{𝑖−1},𝑥_{𝑖+1},…,𝑥_𝑛$看作常数， 并计算𝑦关于$𝑥_𝑖$的导数。 对于偏导数的表示，以下是等价的：
$$
\frac{\partial y}{\partial x_i} = \frac{\partial f}{\partial x_i} = f_{x_i} = f_i = D_i f = D_{x_i} f
$$

## 1.3、向量求导

以$\frac{\partial y}{\partial x}$为例：

情况一：

当$\mathbf{x}$为向量，$y$为标量时：
$$
\mathbf{x}=\begin{bmatrix}
{x_1} \\
{x_2} \\
\vdots \\
{x_n} \\
\end{bmatrix}
$$

$$
\frac{\partial y}{\partial \mathbf{x}}=\left[
\frac{\partial y}{\partial x_1},
\frac{\partial y}{\partial x_2},
\ldots,
\frac{\partial y}{\partial x_n}
\right]
$$

举例：当$y=x_1^2+2x_2^2$时，$\frac{\partial y}{\partial \mathbf{x}}=[2x_1,4x_2]$

这里的$\mathbf{x} \in \mathbb{R}^{n \times 1}$为列向量，求导结果$\frac{\partial y}{\partial \mathbf{x}} \in \mathbb{R}^{1 \times n}$为行向量，是因为：

设：
$$
y = f(x), \quad x \in \mathbb{R}^n,\ y \in \mathbb{R}
$$
导数本质是：
$$
dy = \frac{\partial y}{\partial x} dx
$$
这里：

- $dx$ 是 **列向量（n×1）**
- $dy$ 是 **标量（1×1）**

那中间这个导数必须是：
$$
(1 \times n)
$$
也就是：**行向量！**

情况二：

当$\mathbf{y}$为向量，$x$为标量时：
$$
\mathbf{y}=\begin{bmatrix}
{y_1} \\
{y_2} \\
\vdots \\
{y_m} \\
\end{bmatrix}
$$

$$
\frac{\partial\mathbf{y}}{\partial x}=\begin{bmatrix}
\frac{\partial y_1}{\partial x} \\
\frac{\partial y_2}{x} \\
\vdots \\
\frac{\partial y_m}{x} \\
\end{bmatrix}
$$

$\frac{\partial y}{\partial \mathbf{x}}$ 是行向量，$\frac{\partial\mathbf{y}}{\partial x}$是列向量

![image-20260406193615194](./D2L学习笔记：微积分、自动微分和概率.assets/image-20260406193615194.png)

这个被称之为分子布局符号，反过来的版本叫分母布局符号。

**不严谨**地说，从**直观**上看：

**分子布局**，就是分子是**列向量**形式，分母是**行向量**形式，如下式。如果这里的$\mathbf{f}$ 是实向量函数 $\mathbf{f}_{2 \times 1}$的话（实向量函数：函数$\mathbf{f}$输出是一个向量，用**粗体**小写字母 $\mathbf{f}$表示），结果就是$2\times 3$ 的矩阵了：
$$
\frac{\partial \mathbf{f}_{2\times 1}(\mathbf{x})}{\partial \mathbf{x}_{3\times 1}^{T}} =
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} & \frac{\partial f_1}{\partial x_3} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} & \frac{\partial f_2}{\partial x_3}
\end{bmatrix}_{2\times 3}
$$
**分母布局**，就是分子是**行向量**形式，分母是**列向量**形式，如下式。如果这里的$\mathbf{f}$ 是实向量函数 $\mathbf{f}_{2 \times 1}$的话，结果就是$3\times 2$ 的矩阵了：
$$
\frac{\partial \mathbf{f}_{2\times 1}^{T}(\mathbf{x})}{\partial \mathbf{x}_{3\times 1}} =
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_2}{\partial x_1} \\
\frac{\partial f_1}{\partial x_2} & \frac{\partial f_2}{\partial x_2} \\
\frac{\partial f_1}{\partial x_3} & \frac{\partial f_2}{\partial x_3}
\end{bmatrix}_{3\times 2}
$$
在深度学习中，更多选用**分子布局**。

## 1.4、梯度

我们可以连结一个多元函数对其所有变量的偏导数，以得到该函数的*梯度*（gradient）向量。 具体而言，设函数$𝑓:ℝ^𝑛→ℝ$的输入是 一个𝑛维向量$𝐱=[𝑥_1,𝑥_2,…,𝑥_𝑛]^⊤$，并且输出是一个标量。 函数𝑓(𝐱)相对于𝐱的梯度是一个包含𝑛个偏导数的向量:
$$
\nabla_x f(\mathbf{x}) =
\left[
\frac{\partial f(\mathbf{x})}{\partial x_1},
\frac{\partial f(\mathbf{x})}{\partial x_2},
\ldots,
\frac{\partial f(\mathbf{x})}{\partial x_n}
\right]^T
$$
其中$\nabla_x f(x)$通常在没有歧义时被$\nabla f(x)$取代。

假设𝐱为𝑛维向量，在微分多元函数时经常使用以下规则：

- 对于所有的$\mathbf{A} \in \mathbb{R}^{m \times n}$，都有$\nabla_\mathbf{x}\mathbf{Ax}=\mathbf{A}^T$
- 对于所有的$\mathbf{A} \in \mathbb{R}^{n \times m}$，都有$\nabla_\mathbf{x}\mathbf{x}^T\mathbf{A}=\mathbf{A}$
- 对于所有的$\mathbf{A} \in \mathbb{R}^{n \times n}$，都有$\nabla_{\mathbf{x}} \, \mathbf{x}^T \mathbf{A} \mathbf{x} = (\mathbf{A}  + \mathbf{A} ^T)\mathbf{x}$
- $\nabla_{\mathbf{x}} \|\mathbf{x}\|^2 = \nabla_{\mathbf{x}} \, \mathbf{x}^T \mathbf{x} = 2\mathbf{x}
  $

同样，对于任何矩阵𝐗，都有$\nabla_\mathbf{X}\|\mathbf{X}\|_F^2=2\mathbf{X}$。正如我们之后将看到的，梯度对于设计深度学习中的优化算法有很大用处。
