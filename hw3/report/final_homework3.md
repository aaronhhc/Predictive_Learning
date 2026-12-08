# Homework 3

Name: 黃竑喆  
Student ID: 61547048S  
Repository: [https://github.com/aaronhhc/Predictive_Learning/tree/main/hw3](https://github.com/aaronhhc/Predictive_Learning/tree/main/hw3)

Topics: Optimization + Neural Networks + SOM

## Problem 1 — SOM clustering of 17 European languages

### Data and procedure

The supplied file `euro_lang.csv` has 270 rows (features) and 17 columns (languages), so I transposed it to 17 samples with 270 binary features each. As in Section 6.7, each language is described by 10 words ('skin', 'head', 'ear', 'eye', 'nose', 'mouth', 'tooth', 'tongue', 'neck', 'heart'), and each word is a 27-dimensional 0/1 vector that marks the letters among its first three letters. I checked that every 27-dimensional block contains two or three ones (two when a letter repeats), and that no two languages have identical vectors. I used the features exactly as supplied.

I used the standard batch SOM with the parameters of Section 6.7: a $4\times4$ map, Euclidean distance in the 270-dimensional input space, neighborhood width decreasing from 1 to 0.15, and 70 iterations. Each unit $j$ has a prototype $\mathbf c_j\in\mathbb R^{270}$ and a fixed map position $\mathbf z_j$. One iteration $t$ has two steps:

$$
k(i)=\arg\min_j\lVert\mathbf x_i-\mathbf c_j\rVert,\qquad
\mathbf c_j\leftarrow\frac{\sum_{i=1}^{17}K_t(\mathbf z_j,\mathbf z_{k(i)})\,\mathbf x_i}{\sum_{i=1}^{17}K_t(\mathbf z_j,\mathbf z_{k(i)})},\qquad
K_t(\mathbf z,\mathbf z')=\exp\!\Bigl(-\frac{\lVert\mathbf z-\mathbf z'\rVert^2}{2s_t^2}\Bigr).
$$

The excerpt does not specify the following details, so I chose them as follows:

* **Map geometry.** Rectangular grid without wrap-around. Unit coordinates are scaled to the unit square, $\mathbf z_j\in\{0,\tfrac13,\tfrac23,1\}^2$, so the widths 1 and 0.15 are fractions of the map side. In units of the spacing between adjacent units, they correspond to 3 and 0.45 lattice spacings.
* **Width schedule.** Exponential decay $s_t=1\cdot(0.15/1)^{t/69}$ for $t=0,\dots,69$. The first update uses $s=1$ and the last uses $s=0.15$.
* **Initialization.** The 16 prototypes are 16 different training vectors drawn at random with seed 0. I fixed the seed before running the SOM. Ties in the best-matching unit (BMU) go to the lowest unit index.

### Result

<figure>
<img src="../results/problem1/som_map.png" style="width:56%">
<figcaption><b>Figure 1</b> Final 4 × 4 batch SOM (seed 0). Each cell lists the languages whose BMU is that unit; (row, col) is the unit index. The shading is a U-matrix (mean distance from a prototype to its map neighbors): darker cells lie between dissimilar regions of the map.</figcaption>
</figure>

<p class="keep">The table lists each language's BMU, its distance to that unit's prototype, and, for reference, its nearest other language in the original 270-dimensional space. Pairwise distances between languages range from 1.41 to 7.42 (median 6.56).</p>

| Unit (row, col) | Language | Distance to prototype | Nearest language in input space (distance) |
| :-- | :-- | --: | :-- |
| (0, 0) | Finnish | 1.75 | Estonian (3.46) |
| (0, 0) | Estonian | 1.75 | Finnish (3.46) |
| (0, 1) | Hungarian | 1.17 | Polish, Croatian, Finnish, Estonian (6.63) |
| (0, 2) | Polish | 0.93 | Croatian (4.00) |
| (0, 3) | Czech | 1.48 | Slovakian (1.41) |
| (0, 3) | Slovakian | 1.22 | Czech (1.41) |
| (0, 3) | Croatian | 2.24 | Slovakian (3.32) |
| (2, 0) | French | 0.82 | Italian (4.24) |
| (2, 3) | German | 1.16 | Swedish (4.69) |
| (3, 0) | Portuguese | 2.19 | Spanish (3.61) |
| (3, 0) | Spanish | 2.39 | Portuguese (3.61) |
| (3, 0) | Italian | 2.74 | French (4.24) |
| (3, 2) | English | 1.14 | Norwegian (4.69) |
| (3, 3) | Norwegian | 2.50 | Danish (3.16) |
| (3, 3) | Swedish | 2.86 | Danish (4.00) |
| (3, 3) | Danish | 2.39 | Norwegian (3.16) |
| (3, 3) | Dutch | 3.19 | Norwegian (4.58) |

The quantization error (the mean distance from each language to its BMU prototype) is 1.878. All 17 languages are mapped to 9 of the 16 units, and the BMU assignments stop changing after iteration 49 of 70.

### Discussion

With the supplied letter encoding, the map separates the languages into regions that agree with the known language groups. No group labels were used in training, and the observations below describe this encoding and this map:

* **Finno-Ugric corner (top left).** Finnish and Estonian share unit (0,0), and Hungarian is next to them at (0,1). Hungarian is the most isolated language in the data. It is 6.63 from its four nearest languages (Polish, Croatian, Finnish, and Estonian), close to the median pairwise distance. Its position next to Finnish and Estonian is therefore weakly supported by these words, and it also borders the Slavic units.
* **Slavic (top right).** Czech, Slovakian, and Croatian share unit (0,3), and Polish is next to them at (0,2). Czech and Slovakian are the closest pair in the whole data set (distance 1.41).
* **Romance (left).** Portuguese, Spanish, and Italian share unit (3,0), and French is directly above them at (2,0). French is nearest to Italian in the input space but has its own unit in this map.
* **Germanic (bottom right).** Norwegian, Swedish, and Danish share unit (3,3). German is above them at (2,3), and English is to their left at (3,2).

The main exceptions are within the Germanic group. Dutch shares a unit with the Scandinavian languages rather than with German, which is the grouping in textbook Fig. 6.23. In this word set, German is 5.57 from Dutch but 4.69 from Swedish. English has its own unit, (3,2), next to the Scandinavian–Dutch unit. Its nearest languages in the input space are Norwegian (4.69) and Danish (5.10). Pairwise distances do not determine BMU membership alone, because the assignments depend on the learned prototypes and on the competition across the whole map. Fig. 6.23 also places English alone next to the Scandinavian languages. These differences are reasonable because this homework uses body-part words instead of number words, and has 17 languages (no Flemish) instead of 18.

**Stability check.** To see whether these groups depend on the initialization, I reran the same SOM with seeds 1–50. These runs were only a check: I did not use them to choose the map above. Finnish–Estonian, Czech–Slovakian, and Portuguese–Spanish share a unit in all 50 runs. Italian joins Portuguese and Spanish in 96% of them, and Norwegian–Danish share a unit in 94%. The weaker pairs are Croatian with Czech/Slovakian (42%) and Dutch with the Scandinavian languages (56–70%). The quantization error ranges from 1.67 to 2.22 across the 50 runs.

With this encoding, the SOM therefore reproduces the main language groups from simple letter-based features. Two limitations apply. Spelling similarity is only a rough proxy for linguistic relatedness, and with 17 samples, 16 units, and 10 words, small spelling differences can move a language to a neighboring unit.

## Problem 2 — Backpropagation for MLP classification with the log-likelihood loss

### Network and loss

Consider a training set $\{(\mathbf x_i,y_i)\}_{i=1}^n$ with $\mathbf x_i\in\mathbb R^d$ and $y_i\in\{0,1\}$, and an MLP with one hidden layer of $m$ units and one sigmoid output. For one input $\mathbf x$, the forward pass is

$$
a_j=\sum_{k=1}^{d}w_{jk}x_k+b_j,\qquad h_j=g(a_j),\qquad z=\sum_{j=1}^{m}v_jh_j+v_0,\qquad \hat y=s(z)=\frac{1}{1+e^{-z}},
$$

where $g$ is the hidden activation (for example logistic or tanh), $W=[w_{jk}]\in\mathbb R^{m\times d}$, $\mathbf b\in\mathbb R^m$, $\mathbf v\in\mathbb R^m$ and $v_0\in\mathbb R$. The output $\hat y$ models $P(y=1\mid\mathbf x)$, so the likelihood of the training labels is $\prod_i\hat y_i^{\,y_i}(1-\hat y_i)^{1-y_i}$. The loss is the mean negative log-likelihood (binary cross-entropy):

$$
L=\frac1n\sum_{i=1}^{n}\ell_i,\qquad \ell=-\bigl[y\ln\hat y+(1-y)\ln(1-\hat y)\bigr].
$$

I use the mean over the samples. With the sum instead, every gradient below is multiplied by $n$, and the factor can be absorbed into the learning rate. The derivatives below are for one sample, and the gradient of $L$ is the average of the per-sample gradients.

### Output-layer error term

The sigmoid satisfies $s'(z)=e^{-z}/(1+e^{-z})^2=s(z)\bigl(1-s(z)\bigr)$, so $d\hat y/dz=\hat y(1-\hat y)$. By the chain rule,

$$
\delta^{o}\equiv\frac{\partial\ell}{\partial z}=\frac{\partial\ell}{\partial\hat y}\,\frac{d\hat y}{dz}
=\Bigl(-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}\Bigr)\hat y(1-\hat y)
=\frac{\hat y-y}{\hat y(1-\hat y)}\,\hat y(1-\hat y)=\hat y-y .
$$

The same result follows from writing the loss as $\ell=\ln(1+e^{z})-yz$, whose derivative is $s(z)-y$. In code, the softplus term $\ln(1+e^{z})$ must be evaluated in a stable way, for example as $\max(z,0)+\ln(1+e^{-\lvert z\rvert})$, because naive evaluation of $e^{z}$ overflows for large $z$.

### Hidden-layer error terms

The pre-activation $a_j$ affects $\ell$ only through $h_j$ and then $z$, so

$$
\delta^{h}_j\equiv\frac{\partial\ell}{\partial a_j}=\frac{\partial\ell}{\partial z}\,\frac{\partial z}{\partial h_j}\,\frac{dh_j}{da_j}=\delta^{o}\,v_j\,g'(a_j),
\qquad g'(a_j)=\begin{cases}h_j(1-h_j) & \text{logistic},\\ 1-h_j^2 & \tanh .\end{cases}
$$

This step propagates the output error backward through the output weights. With more hidden layers, the same rule repeats layer by layer: $\boldsymbol\delta^{(l)}=g'(\mathbf a^{(l)})\odot\bigl(W^{(l+1)}\bigr)^{\!\top}\boldsymbol\delta^{(l+1)}$.

### Weight and bias gradients

Since $\partial z/\partial v_j=h_j$, $\partial z/\partial v_0=1$, $\partial a_j/\partial w_{jk}=x_k$ and $\partial a_j/\partial b_j=1$,

$$
\frac{\partial\ell}{\partial v_j}=\delta^{o}h_j,\qquad \frac{\partial\ell}{\partial v_0}=\delta^{o},\qquad
\frac{\partial\ell}{\partial w_{jk}}=\delta^{h}_jx_k,\qquad \frac{\partial\ell}{\partial b_j}=\delta^{h}_j .
$$

<p class="keep">In matrix form for the whole training set, let $X\in\mathbb R^{n\times d}$ (one sample per row), $A=XW^{\top}+\mathbf 1\mathbf b^{\top}$ and $H=g(A)\in\mathbb R^{n\times m}$, $\hat{\mathbf y}=s(H\mathbf v+v_0\mathbf 1)\in\mathbb R^n$, $\boldsymbol\delta^{o}=\hat{\mathbf y}-\mathbf y\in\mathbb R^n$, and $\Delta=(\boldsymbol\delta^{o}\mathbf v^{\top})\odot g'(A)\in\mathbb R^{n\times m}$. Then</p>

$$
\nabla_{\mathbf v}L=\tfrac1n H^{\top}\boldsymbol\delta^{o}\ (m\times1),\quad
\frac{\partial L}{\partial v_0}=\tfrac1n\mathbf 1^{\top}\boldsymbol\delta^{o},\quad
\nabla_{W}L=\tfrac1n\Delta^{\top}X\ (m\times d),\quad
\nabla_{\mathbf b}L=\tfrac1n\Delta^{\top}\mathbf 1\ (m\times1).
$$

### Update rules

Gradient descent with learning rate $\eta>0$ moves every parameter against its gradient. All gradients are computed with the current weights before any weight is changed:

$$
\begin{aligned}
v_j&\leftarrow v_j-\frac{\eta}{n}\sum_{i=1}^{n}(\hat y_i-y_i)\,h_{ij}, &
v_0&\leftarrow v_0-\frac{\eta}{n}\sum_{i=1}^{n}(\hat y_i-y_i),\\
w_{jk}&\leftarrow w_{jk}-\frac{\eta}{n}\sum_{i=1}^{n}(\hat y_i-y_i)\,v_j\,g'(a_{ij})\,x_{ik}, &
b_j&\leftarrow b_j-\frac{\eta}{n}\sum_{i=1}^{n}(\hat y_i-y_i)\,v_j\,g'(a_{ij}).
\end{aligned}
$$

The online (per-sample) version drops $\frac1n\sum_i$ and updates after each sample, for example $v_j\leftarrow v_j+\eta\,(y-\hat y)\,h_j$. This has the same form as the delta rule.

**Comparison with the squared loss.** With $\ell_{\mathrm{SE}}=\tfrac12(\hat y-y)^2$ and the same sigmoid output, the output error term would be $\delta^{o}_{\mathrm{SE}}=(\hat y-y)\,\hat y(1-\hat y)$. It contains the extra factor $\hat y(1-\hat y)$, which is close to zero when the output saturates, even when the prediction is wrong (for example $\hat y\approx0$ while $y=1$). Under the log-likelihood loss, this factor cancels and the error term is simply $\hat y-y$. The backward pass through the hidden layer is unchanged, and only $\delta^{o}$ differs.

### Extension to $K$ classes (softmax and cross-entropy)

For $K$ classes, use $K$ outputs $z_c=\sum_j v_{cj}h_j+v_{c0}$ ($c=1,\dots,K$), the softmax $p_c=e^{z_c}/\sum_{l}e^{z_l}$, one-hot targets $t_c$, and the loss $\ell=-\sum_{c}t_c\ln p_c$. Since $\partial p_l/\partial z_c=p_l(\delta_{lc}-p_c)$, where $\delta_{lc}$ is the Kronecker delta,

$$
\delta^{o}_c=\frac{\partial\ell}{\partial z_c}=-\sum_{l}\frac{t_l}{p_l}\,p_l(\delta_{lc}-p_c)=-t_c+p_c\sum_l t_l=p_c-t_c,
\qquad
\delta^{h}_j=g'(a_j)\sum_{c=1}^{K}v_{cj}\,\delta^{o}_c .
$$

The updates have the same form as before: $v_{cj}\leftarrow v_{cj}-\frac{\eta}{n}\sum_i(p_{ic}-t_{ic})h_{ij}$, $v_{c0}\leftarrow v_{c0}-\frac{\eta}{n}\sum_i(p_{ic}-t_{ic})$, $w_{jk}\leftarrow w_{jk}-\frac{\eta}{n}\sum_i\delta^{h}_{ij}x_{ik}$ and $b_j\leftarrow b_j-\frac{\eta}{n}\sum_i\delta^{h}_{ij}$. For $K=2$, the softmax reduces to the sigmoid case with $z=z_1-z_2$.

### Numerical check

<p class="keep">I implemented these formulas in <code>backprop.py</code> and compared the analytic gradients with central finite differences (step $\varepsilon=10^{-6}$, double precision) on small random networks ($n=8$, $d=3$, $m=4$). The relative error is $\lvert g_{\text{analytic}}-g_{\text{numeric}}\rvert/\max(10^{-8},\,\lvert g_{\text{analytic}}\rvert+\lvert g_{\text{numeric}}\rvert)$, maximized over all parameters.</p>

| Output / loss | Hidden activation | Parameters | Max. relative error |
| :-- | :-- | --: | --: |
| sigmoid + binary NLL (K = 1) | logistic | 21 | $2.8\times10^{-8}$ |
| sigmoid + binary NLL (K = 1) | tanh | 21 | $1.0\times10^{-7}$ |
| softmax + multiclass NLL (K = 3) | logistic | 31 | $3.6\times10^{-8}$ |
| linear + squared error (K = 1) | tanh | 21 | $2.0\times10^{-8}$ |

The largest relative error is approximately $10^{-7}$, the level expected from finite-difference rounding, so the derived gradients agree with the numerical ones. The last row is the regression version (linear output, squared error), which I reuse to train the MLP in Problem 3.

## Problem 3 — RBF and MLP networks for univariate regression

### Data and evaluation

Following Example 6.1, I generated one training set with $n=30$, $x\sim U[0,1]$ and $y=\sin^2(2\pi x)+\varepsilon$, $\varepsilon\sim N(0,0.1^2)$. The textbook's realization was not supplied, so I drew this set once with seed 0, chosen before any model was fitted. All 12 models use these same 30 points. In this sample, the largest gaps between neighboring inputs are 0.423–0.541, 0.176–0.270, 0.300–0.384, and 0.730–0.813.

**Metrics.** I report the training MSE and, as a supplementary metric, the MSE against the noise-free target $\sin^2(2\pi x)$ on 1001 equally spaced points in $[0,1]$ ("grid MSE"). The grid MSE was not used to fit, tune, or select anything. For reference, the noise variance is $\sigma^2=0.01$.

### (a) RBF network

The model is $f(x)=w_0+\sum_{j=1}^{m}w_j\exp\bigl(-(x-c_j)^2/(2s^2)\bigr)$, with one common width $s$ for all units. Following Example 6.3, $m$ is the only user-selected complexity parameter. Fitting follows the textbook's two-stage procedure: the basis functions are set first (steps 1–2), and then the linear output weights are fitted (step 3).

1. **Centers** $c_j$: k-means clustering of the training inputs (10 k-means++ starts, fixed seed).
2. **Width** $s$: internal cross-validation over a fixed logarithmic grid of 26 values from $10^{-2.5}\approx0.003$ to 1. This grid runs from well below the typical spacing of the inputs ($\approx1/30$) to the length of the whole interval.
3. **Output weights** $w_0,\dots,w_m$: linear least squares by truncated SVD. Singular values below $10^{-10}$ times the largest are treated as zero, which gives the minimum-norm solution within the retained directions. The number of retained directions (the numerical rank) is recorded.

*Cross-validation scheme (implementation choice).* Example 6.3 asks for internal cross-validation but does not give the number of folds. The adjacent Example 6.4 uses 5-fold CV, but with $n=30$ each training fold would contain only 24 points, too few for 25 distinct k-means centers. I therefore used leave-one-out (LOO) CV, which leaves 29 training points per fold. In each fold, the held-out point is excluded from the k-means centers and from the least-squares fit of the other 29 points. Its prediction error then contributes to the LOO score that chooses $s$. After choosing $s$, I refit the centers and weights on all 30 points.

*Two width-selection conventions.* The primary procedure is ordinary LOO, which selects the width with the smallest LOO MSE. As a comparison, I also report a full-rank variant. There, a width is admissible only if the design matrix $[\mathbf 1,\boldsymbol\phi_1,\dots,\boldsymbol\phi_m]$ has full numerical rank $m+1$ in every fold. This gate is an additional implementation constraint, not part of the textbook procedure. I introduced it after my first run, in which ordinary LOO selected rank-deficient designs for $m\ge10$, and it is kept here only as a comparison. Both conventions use the same folds, centers, width grid, and LOO scores.

### (b) MLP network

The model is $f(x)=v_0+\sum_{j=1}^{m}v_j\tanh(a_jz+b_j)$ with $z=(x-\bar x)/\mathrm{sd}(x)$, where the mean and standard deviation come from the 30 training inputs. This is a single hidden layer of tanh units with a linear output, which is the regression version of the network in Problem 2. Following Example 6.1, the only objective is the training MSE, with no weight decay and no early stopping.

*Training.* The gradients are computed by backpropagation, which is the Problem 2 derivation with $\delta^o=2(\hat y-y)$. To minimize the training MSE as thoroughly as Example 6.1 describes, I updated the weights with SciPy's L-BFGS-B quasi-Newton method (without bounds) instead of fixed-step gradient descent. A run stops when the largest projected-gradient component falls below $10^{-8}$, when the relative decrease of the MSE between iterations falls below $10^{-12}$, or when it reaches 10,000 iterations or 50,000 function evaluations.

*Initialization and restarts.* I used the same policy for every $m$: 10 random initializations with fixed seeds, drawing $a_j,b_j\sim N(0,1)$, $v_j\sim N(0,1/m)$, and setting $v_0=\bar y$. For each $m$, I kept the restart with the lowest observed training MSE. This is the best solution found within the budget, not a certified optimum.

### Results

<p class="keep"><b>Table 1.</b> Training MSE and grid MSE for the primary RBF procedure (ordinary LOO) and for the MLP. The grid MSE is supplementary and was not used for any choice. The last column counts the MLP restarts that met an L-BFGS-B stopping test before the iteration limit.</p>

| $m$ | RBF train MSE | RBF grid MSE | MLP train MSE | MLP grid MSE | MLP restarts meeting a stop test |
| --: | --: | --: | --: | --: | --: |
| 2 | 0.0466 | 0.0516 | 0.0477 | 0.0915 | 10/10 |
| 5 | 0.0126 | 0.0257 | 0.00257 | 0.0183 | 8/10 |
| 10 | 0.00439 | 0.00621 | 0.000925 | 0.574 | 0/10 |
| 15 | 0.00439 | 0.00621 | 0.000551 | 0.712 | 0/10 |
| 20 | 0.00439 | 0.00621 | 0.000547 | 1.90 | 0/10 |
| 25 | 0.00439 | 0.00621 | 0.000534 | 1.57 | 0/10 |

<figure>
<img src="../results/problem3/rbf_fits.png" style="width:100%">
<figcaption><b>Figure 2</b> RBF networks with m = 2, 5, 10, 15, 20, 25 units. The panels show the 30 training points (circles), the true function (black), the ordinary-LOO fit (red dashed, primary), and the full-rank-LOO fit (orange, comparison). For m = 2 and 5 both conventions choose the same width, so the two curves coincide. All twelve panels in Figures 2–3 use the same axes, [0, 1] × [−0.5, 1.5]. Curve segments outside this window are clipped, and each affected panel prints the full range of the clipped curve.</figcaption>
</figure>

<figure>
<img src="../results/problem3/mlp_fits.png" style="width:100%">
<figcaption><b>Figure 3</b> MLP networks with m = 2, 5, 10, 15, 20, 25 tanh hidden units, with the same data and axes as Figure 2. For m ≥ 10, parts of the fitted curves lie outside the displayed axes and are clipped. Their full ranges are [0.03, 5.48], [0.04, 3.59], [−0.32, 5.76], and [−0.06, 5.48] for m = 10, 15, 20, and 25.</figcaption>
</figure>

<p class="keep"><b>Effect of the full-rank gate on the RBF network.</b> Table 2 compares the two width-selection conventions: the selected width, the numerical rank of the final design (out of $m+1$), the LOO MSE, and the grid MSE.</p>

| $m$ | Ordinary: $s$ | rank | LOO MSE | grid MSE | Full-rank: $s$ | rank | LOO MSE | grid MSE |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 2 | 0.200 | 3/3 | 0.0590 | 0.0516 | 0.200 | 3/3 | 0.0590 | 0.0516 |
| 5 | 0.251 | 6/6 | 0.0206 | 0.0257 | 0.251 | 6/6 | 0.0206 | 0.0257 |
| 10 | 0.631 | 9/11 | 0.00796 | 0.00621 | 0.0794 | 11/11 | 0.00812 | 0.00873 |
| 15 | 0.631 | 9/16 | 0.00796 | 0.00621 | 0.0794 | 16/16 | 0.0134 | 0.0240 |
| 20 | 0.631 | 9/21 | 0.00796 | 0.00621 | 0.0200 | 21/21 | 0.0197 | 0.0465 |
| 25 | 0.631 | 9/26 | 0.00796 | 0.00621 | 0.00794 | 26/26 | 0.921 | 0.638 |

For $m=2$ and $m=5$, the two conventions select the same width and model. For $m\ge10$, ordinary LOO selects $s=0.631$ for every $m$. At this width, the Gaussians overlap so strongly that the design matrix has numerical rank 9 under the $10^{-10}$ cut-off, both in every fold and in the final fit. Truncated SVD discards the directions with the smallest singular values. These directions are linear combinations of the columns, so the SVD does not remove individual Gaussian units: the nine retained directions still involve all $m$ units. As a result, the four models are nearly identical (grid MSE 0.0062), and the nominal number of hidden units does not by itself determine their effective complexity. These designs are also ill-conditioned. Even within the retained directions, the condition number is $1.73$–$2.76\times10^{9}$, and the output-weight norms are $1.45$–$3.02\times10^{7}$. The predictions are good on this sample, but that does not mean the individual coefficients are stable.

The full-rank gate forces $m+1$ retained directions. This pushes the search toward narrower widths as $m$ grows: the largest admissible width is 0.316, 0.158, 0.100, and 0.063 for $m=10$, 15, 20, and 25. Under this constraint, the LOO and grid MSEs increase with $m$, and $m=25$ overfits badly. This overfitting belongs to the restricted experiment and cannot be generalized to the ordinary procedure.

**MLP convergence.** All 40 restarts for $m\ge10$ reached the 10,000-iteration limit before any other stopping test. At that point, the largest gradient component was between $1.4\times10^{-5}$ and $2.4\times10^{-3}$, and the training MSE was still decreasing slowly. The selected MLPs for $m\ge10$ are therefore the best solutions observed within this budget, not certified optima. No fit produced non-finite values.

### Discussion

**Underfitting.** Both networks underfit at $m=2$. Their training MSE (about 0.047) is far above the noise variance 0.01, and their grid MSEs are large (0.052 for the RBF network and 0.091 for the MLP). The RBF model puts one wide Gaussian under each peak but cannot reproduce their height or the dip between them. The MLP fits a flat plateau joined by two very steep tanh units, with hidden weights up to about 260 in standardized input units.

**Overfitting.** A low training MSE alone does not prove overfitting, so I use the grid MSE and the shape of the fitted curves as evidence.

* **RBF.** With ordinary LOO, the fit improves from $m=2$ to $m=5$ (grid MSE 0.052 to 0.026) and reaches 0.0062 for $m\ge10$. For $m\ge10$, LOO picks the same wide width, and the models are nearly identical. On this sample, increasing $m$ therefore produces no overfitting, unlike Example 6.3, which reports significant overfitting with 20 units. In this procedure, the width and the SVD cut-off limit the effective complexity, not $m$ alone. Under the full-rank gate, the fits for $m=15$ and $m=20$ become wiggly, and the $m=25$ fit becomes a set of narrow bumps at the training inputs (LOO MSE 0.92, grid MSE 0.64). This resembles the overfitting described in Example 6.3, but it is produced by the additional constraint.
* **MLP.** The 5-unit MLP has the lowest grid MSE among the MLPs (0.018), although it contains two sharp jumps caused by very large hidden weights. For $m\ge10$, the training MSE is about $5\times10^{-4}$. The grid MSEs between 0.57 and 1.90 and the spikes up to 5.8 inside the larger gaps between training inputs (for example 0.42–0.54 and 0.73–0.81) show clear overfitting. This differs from Example 6.1, which reports almost no overfitting even with 20 hidden units. The textbook does not report its initialization or stopping behavior, so the reasons for the difference are unknown. Possible explanations include the initialization, the optimization trajectory and training budget, and the particular data sample. I did not test them.

**RBF versus MLP.** The two networks control complexity differently. In the RBF network, the centers come from the inputs alone, and only the linear output layer is fitted to $y$. For a given width, the fit is a least-squares problem, and its effective complexity depends on the width chosen by internal CV and on the numerical rank, not only on $m$. In the MLP, all $3m+1$ parameters are fitted to $y$ by nonlinear optimization without regularization. The result therefore depends on the optimizer, the initialization, and the training budget as well as on $m$. Here this produced step-like fits even at small $m$ and spiky fits at large $m$. The MLP restarts also ended at different training losses: for $m=5$, they ranged from 0.0026 to 0.0037. This shows sensitivity to the initialization, but it does not by itself establish distinct local minima.

**Limitations.** All conclusions come from one synthetic sample of 30 points. A different realization would change the locations of the gaps, and therefore where the spikes and wiggles appear, and could change which $m$ looks best. The grid MSE measures closeness to the true function, which is unknown in practice. Here it serves only as a supplementary check, and a fair model comparison would average over many training sets. The RBF conclusions depend on the width-selection convention and the SVD cut-off. The MLP results depend on my choice of optimizer, initialization, and training budget, which Example 6.1 does not specify.

## Reproducibility

The source code, tests, and generated results are in the HW3 folder of the repository linked above. The instructor handout, the textbook excerpts, and the Moodle data file are not redistributed there. To rerun Problem 1, place `euro_lang.csv` from Moodle at `data/euro_lang.csv`. The results were produced with Python 3.13.14 and the package versions pinned in `requirements-lock.txt`:

```text
python som_languages.py          # Problem 1  -> results/problem1/
python backprop.py               # Problem 2  -> results/problem2/gradient_check.json
python regression_networks.py    # Problem 3  -> results/problem3/
python -m pytest tests           # automated tests
```
