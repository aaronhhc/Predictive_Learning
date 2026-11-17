# Homework 2

Name: 黃竑喆  
Student ID: 61547048S

Topics: VC-theory and its applications

## Problem 1 — Model selection with trigonometric polynomials

### Setup

The models are trigonometric polynomials

$$
f_m(x)=b+\sum_{i=1}^{m}\bigl[w_i\sin(ix)+v_i\cos(ix)\bigr],\qquad \mathrm{DoF}=2m+1,
$$

with $m=0,1,2,\dots$ ($m=0$ is the constant model, DoF = 1). Both sine and cosine terms are kept, and the argument is $ix$ exactly as written in HW2. I followed the protocol of Section 4.4. For each of three data sets, I generated 300 independent training sets with $x\sim U[0,1]$:

* pure Gaussian noise, $y=\varepsilon$, $\sigma=1$, $n=30$ (Fig. 4.10);
* sine-squared, $y=\sin^2(2\pi x)+\varepsilon$, $\sigma=0.2$, $n=100$ (Fig. 4.11a);
* pure Gaussian noise, $\sigma=1$, $n=100$ (Fig. 4.11b).

On every training set, four criteria choose $m$ from the same data. The chosen model is then evaluated on an independent test set of 1000 uniform points. Seeds are fixed: the master seed is 20261117, and repetition *r* of scenario *s* draws its training and test data from two separate streams spawned from `SeedSequence([20261117, s, r])`.

**Risk.** The Risk plotted in the figures is the MSE of the selected model against the noise-free target $f(x)$ on the test points. The textbook boxplots are on this scale: in Fig. 4.11a the risk is about $10^{-2}$, below the noise variance $\sigma^2=0.04$, so it cannot include the noise. I also computed the MSE against noisy test targets $y=f(x)+\varepsilon$; it is larger by about $\sigma^2$ (see the "noisy test y" column below).

### Selection criteria

With $p=\mathrm{DoF}/n$ and $R_{\mathrm{emp}}=\frac1n\sum_i (y_i-\hat f_m(x_i))^2$, the estimated risk is $r(p,n)R_{\mathrm{emp}}$, where (Sections 2.4 and 4.4):

$$
r_{\mathrm{fpe}}=\frac{1+p}{1-p},\qquad
r_{\mathrm{gcv}}=\frac{1}{(1-p)^{2}},\qquad
r_{\mathrm{vc}}=\Bigl(1-\sqrt{p-p\ln p+\tfrac{\ln n}{2n}}\Bigr)_{+}^{-1}.
$$

For the VC method the VC dimension is $h=\mathrm{DoF}=2m+1$, because the model is linear in its parameters. The fourth method is leave-one-out cross-validation,

$$
R_{\mathrm{cv}}=\frac1n\sum_{i=1}^{n}\bigl(y_i-\hat f_m^{(-i)}(x_i)\bigr)^2 .
$$

I did not use AIC, a generic BIC, or the HW1 Schwartz criterion. For least squares, $y_i-\hat f_m^{(-i)}(x_i)=e_i/(1-h_{ii})$, where $h_{ii}$ is the hat-matrix diagonal; I use this identity and checked it against explicit refitting.

**Choosing $m$.** The candidate with the smallest finite estimated risk is selected, and exact ties go to the smaller $m$. Estimates that are undefined or infinite are never selected (see below); $m=0$ is always finite, so a choice always exists.

### Candidate range, numerical policy, and infinite VC bounds

**Candidate range.** The primary range is $\mathrm{DoF}\le n/2$, i.e. $m\le 7$ (DoF ≤ 15) for $n=30$ and $m\le 24$ (DoF ≤ 49) for $n=100$. Section 4.4 notes that the condition $h\le 0.5n$ should hold for any learning method. Beyond that, the FPE and GCV factors have a pole at $p=1$, and LOO must refit with $n-1$ points. As a sensitivity analysis I repeated the selection on the same realizations with DoF up to $n-2$ (27 and 97).

**Numerical rank and conditioning.** On $[0,1]$ the columns $\sin(ix),\cos(ix)$ are almost collinear: the frequencies are 1 rad apart, but orthogonality on an interval of length 1 would need $2\pi$. The raw design matrix is therefore numerically rank deficient in double precision at about DoF 15 (table below), and an ordinary `lstsq` on the raw columns would silently return a smaller model. I did not change the model. Instead I changed only the parameterization of the same function space $V_m=\mathrm{span}\{1,\sin ix,\cos ix: i\le m\}$:

1. I computed the Gram matrix $\int_0^1 b_jb_k\,dx$ of the raw basis in closed form with 150+ digit arithmetic (mpmath) and took its Cholesky factor.
2. This gives functions $\phi_0,\dots,\phi_{2m}$ that are orthonormal in $L_2[0,1]$ and span exactly $V_m$ for every $m$ (Gram–Schmidt in the order $1,\sin x,\cos x,\sin 2x,\dots$).
3. I tabulated each $\phi_j$ once at Chebyshev nodes and evaluate it as a Chebyshev series (accuracy about $10^{-12}$).

The least-squares fits, fitted values, hat matrices, and DoF are mathematically the same as for the raw basis. All fits use Householder QR in float64; the nested columns give the fits for every $m$ from one QR. A candidate would be dropped as numerically inadmissible if some $|R_{jj}|<10^{-10}|R_{00}|$, and a LOO value is called undefined when $1-h_{ii}<10^{-9}$ for some $i$ (the held-out point is then reproduced by its own basis function and its error cannot be determined numerically). The table checks the policy against an exact 80-digit solution of the raw-basis least-squares problem for one $n=30$ sample:

<!-- BEGIN:p1_cond -->
| DoF = 2m+1 | cond(raw), median | Min. numerical rank of raw matrix | Max fit error, raw float64 LS | cond(orthonormal), median | Max fit error, orthonormal float64 LS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 7 | 2.7e+05 | 7 | 7e-12 | 2.6 | 6.3e-14 |
| 13 | 1.4e+11 | 13 | 2.5e-05 | 27 | 4.4e-12 |
| 15 | 1.5e+13 | 14 | 0.00037 | 80 | 3.5e-11 |
| 17 | 1.6e+15 | 15 | 0.36 | 3.1e+02 | 2e-10 |
| 21 | 4.5e+16 | 16 | 1.6 | 1.6e+04 | 1.9e-09 |
<!-- END:p1_cond -->

At DoF 21 the plain float64 fit with the raw columns is wrong by 1.6 (the response has standard deviation 1), whereas the orthonormal parameterization is accurate to about $2\times10^{-9}$.

**Infinite VC bounds.** The VC bracket is not positive when $p-p\ln p+\ln n/(2n)\ge 1$; the bound is then infinite and the candidate is excluded. This happens for DoF ≥ 21 at $n=30$ and DoF ≥ 80 at $n=100$ (checked in `results/problem1/penalty_factors.csv`). It does not occur in the primary range but does in the sensitivity analysis. FPE and GCV are set to $\infty$ for $p\ge 1$.

How often these rules were triggered, counted over all fits of the 300 repetitions in each scenario:

<!-- BEGIN:p1_diag -->
| Scenario | Candidate range | Fits evaluated | VC bound infinite | LOO undefined | Rank-inadmissible |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Pure noise, n = 30, σ = 1 | DoF ≤ n/2 (primary), max DoF 15 | 2400 | 0 | 20 | 0 |
|  | DoF ≤ n − 2, max DoF 27 | 4200 | 1200 | 1160 | 0 |
| Sine-squared, n = 100, σ = 0.2 | DoF ≤ n/2 (primary), max DoF 49 | 7500 | 0 | 1451 | 0 |
|  | DoF ≤ n − 2, max DoF 97 | 14700 | 2700 | 8585 | 12 |
| Pure noise, n = 100, σ = 1 | DoF ≤ n/2 (primary), max DoF 49 | 7500 | 0 | 1415 | 0 |
|  | DoF ≤ n − 2, max DoF 97 | 14700 | 2700 | 8544 | 4 |
<!-- END:p1_diag -->

At $n=100$ about 19% of the fits in the primary range have an undefined LOO value. These are the highest-DoF models, in which some training point has leverage almost exactly 1. CV cannot select them.

**Validation of the formulas.** The VC factor reproduces all ten "penalization factor" values printed in Fig. 4.9 ($n=25$, $h=m+1$) to within $5\times10^{-5}$, which is the rounding of the printed values; FPE and GCV were checked by hand. The nested-QR fits agree with `numpy.linalg.lstsq` on every candidate, the LOO identity agrees with explicit refits ($n$ refits per model) and with a 100-digit exact computation, and the orthonormal fit agrees with the exact raw-basis fit (table above). The automated tests (44 in total) cover these checks, the seeds, and the selection rules.

### Results

<figure>
<img src="../results/problem1/fig_4_10_noise_n30.png" style="width:62%">
<figcaption><b>Figure 1</b> (analogue of Fig. 4.10). Pure Gaussian noise, $n=30$, $\sigma=1$, 300 realizations. Top: risk (log scale); bottom: selected DoF. Box = 25th–75th percentile, bar = median, whiskers = 5th and 95th percentiles.</figcaption>
</figure>

<figure>
<img src="../results/problem1/fig_4_11_n100.png" style="width:98%">
<figcaption><b>Figure 2</b> (analogue of Fig. 4.11). $n=100$, 300 realizations: (a) sine-squared, $\sigma=0.2$; (b) pure noise, $\sigma=1$.</figcaption>
</figure>

Numerical summary (primary range). "Risk worse / better than vc" is the percentage of realizations in which the method's chosen model has a strictly larger / smaller risk than the VC choice; the rest are ties, because the same $m$ was selected. The last row of each block is an oracle that picks the best candidate using the test set; it is a reference only.

<!-- BEGIN:p1_main -->
| Scenario | Selection | Risk 5% | Risk median | Risk 95% | Median MSE, noisy test y | DoF median | DoF 5–95% | Risk worse / better than vc (% of runs) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure noise, n = 30, σ = 1 | fpe | 0.000315 | 0.0411 | 107 | 1.05 | 1 | 1–15 | 30 / 0 |
|  | gcv | 0.000315 | 0.031 | 0.69 | 1.04 | 1 | 1–9 | 22 / 0 |
|  | vc | 0.00027 | 0.0161 | 0.15 | 1.02 | 1 | 1–1 | – |
|  | cv (LOO) | 0.000288 | 0.0315 | 0.463 | 1.05 | 1 | 1–5 | 22 / 0 |
|  | best candidate (oracle) | 0.00027 | 0.0158 | 0.142 | 1.02 | 1 | 1–1 | – |
| Sine-squared, n = 100, σ = 0.2 | fpe | 0.00185 | 0.00537 | 12.7 | 0.0458 | 9 | 7–27 | 29 / 29 |
|  | gcv | 0.00185 | 0.00485 | 0.0199 | 0.0454 | 9 | 7–13 | 21 / 32 |
|  | vc | 0.00312 | 0.00497 | 0.0122 | 0.0455 | 7 | 7–9 | – |
|  | cv (LOO) | 0.00185 | 0.00496 | 0.0219 | 0.0455 | 9 | 7–13 | 24 / 29 |
|  | best candidate (oracle) | 0.00148 | 0.0037 | 0.008 | 0.0438 | 9 | 7–11 | – |
| Pure noise, n = 100, σ = 1 | fpe | 0.000116 | 0.00958 | 0.34 | 1.03 | 1 | 1–11 | 26 / 0 |
|  | gcv | 0.000116 | 0.00886 | 0.161 | 1.02 | 1 | 1–5 | 23 / 0 |
|  | vc | 3.34e-05 | 0.00475 | 0.0399 | 1.01 | 1 | 1–1 | – |
|  | cv (LOO) | 8.1e-05 | 0.00897 | 0.172 | 1.02 | 1 | 1–7 | 23 / 0 |
|  | best candidate (oracle) | 3.34e-05 | 0.00475 | 0.0399 | 1.01 | 1 | 1–1 | – |
<!-- END:p1_main -->

### Discussion

*Pure noise.* The best model is the constant (DoF 1). VC selects DoF 1 in 99% of the realizations at $n=30$ and in all realizations at $n=100$, so its median risk (0.0161 and 0.00475) is essentially that of the oracle. The other methods fit some structure to the noise in about a quarter of the realizations (they pick DoF 1 in 69–78% of runs). Their median risk is about twice that of VC (0.031–0.041 against 0.016 at $n=30$, and 0.0089–0.0096 against 0.0048 at $n=100$), and their upper tail is much heavier: at $n=30$ the 95th percentile of the risk is 0.15 for VC against 0.69 (GCV), 0.46 (CV), and 107 (FPE). FPE does worst at small $n$ because its penalty is the mildest of the three.

*Sine-squared.* With 100 samples all four methods pick about 7–9 degrees of freedom, and the median risks are very close (0.0048–0.0054). Here VC does not have the lowest median: GCV does (0.00485), while VC (0.00497) and CV (0.00496) are practically the same. The VC method does have the smallest spread at the upper end (95th percentile 0.0122, against 0.0199, 0.0219, and 12.7), but its lower tail is worse (5th percentile 0.0031 against 0.0019), since it selects DoF 7 where the oracle's median is DoF 9. This is the textbook's observation that VC "still shows the lowest variability" at larger $n$, and it comes from being a little conservative, not from lower typical error.

*Sensitivity to the candidate range.* When the largest allowed DoF is raised to $n-2$, the VC results do not change at all, because its bound is infinite for the large models. FPE becomes unreliable: at $n=30$ its median selected DoF is 12 and the 95th percentile of its risk is $1.9\times10^{19}$; for sine-squared it chooses the largest model (DoF 97) in 27% of the runs. The likely reason is that a model with only $n-k$ residual degrees of freedom has a very noisy fitting error, so the minimum over many nearly-interpolating candidates is often a "lucky" one with enormous test risk (in one inspected realization the selected DoF-91 model had a training MSE of $1.3\times10^{-3}$ against $3.6\times10^{-3}$ expected). GCV is affected only in its upper tail (95th percentile of the risk $2.9\times10^{9}$ at $n=30$), and CV is unchanged because the large-DoF LOO values are huge or undefined:

<!-- BEGIN:p1_full -->
| Scenario | Selection | Risk median | Risk 95% | DoF median | DoF 95% | % runs at largest DoF |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Pure noise, n = 30, σ = 1 | fpe | 32.2 | 1.91e+19 | 12 | 27 | 26 |
|  | gcv | 0.0358 | 2.9e+09 | 1 | 25 | 4 |
|  | vc | 0.0161 | 0.15 | 1 | 1 | 0 |
|  | cv (LOO) | 0.0315 | 0.463 | 1 | 5 | 0 |
| Sine-squared, n = 100, σ = 0.2 | fpe | 5.55e+06 | 5.19e+29 | 34 | 97 | 27 |
|  | gcv | 0.0049 | 0.0249 | 9 | 15 | 1 |
|  | vc | 0.00497 | 0.0122 | 7 | 9 | 0 |
|  | cv (LOO) | 0.00496 | 0.0219 | 9 | 13 | 0 |
| Pure noise, n = 100, σ = 1 | fpe | 0.116 | 8.14e+30 | 3 | 97 | 21 |
|  | gcv | 0.00886 | 0.168 | 1 | 7 | 1 |
|  | vc | 0.00475 | 0.0399 | 1 | 1 | 0 |
|  | cv (LOO) | 0.00897 | 0.172 | 1 | 7 | 0 |
<!-- END:p1_full -->

(Figure S1 in `results/problem1/fig_S1_full_candidate_range.png` shows the corresponding boxplots.)

*Caveats.* These conclusions come from three simulation settings, one basis, and one candidate range; they do not show that VC selection is better in general. Part of VC's advantage here comes from its strong penalty at large $p$, which helps for pure noise and may hurt when the target really needs a large model. Two features differ from the textbook figures: the basis is trigonometric rather than algebraic, and the pure-noise risk at $n=100$ here is about $5\times10^{-3}$ (as expected, since a constant fit has risk about $\sigma^2/n=0.01$ for $\sigma=1$), while Fig. 4.11b shows values near $10^{-4}$, which is what $\sigma=0.1$ would give. I followed the stated $\sigma=1$.

## Problem 2 — Trading FIGRX

### Data and preprocessing

I used only the six supplied files. The formats differ: the GSPC and FIGRX files are Yahoo-style with a header (GSPC newest-first, FIGRX oldest-first, with both `Close` and `Adj Close`), and the EURUSD files have no header and the columns *day number, M/D/YYYY, weekday, rate*. All series are parsed by date, and the weekday field of the EURUSD files is cross-checked.

* **Prices.** Closing prices (the `Close` column) are used, as in the assignment. `Adj Close` is only used in a sensitivity analysis, because it differs from `Close` for FIGRX by distributions (see below).
* **Calendar policy.** Each year's three series are aligned by date and only dates present in all three are kept (the instructor's step 3). Daily changes are $100\,(P_t-P_{t-1})/P_{t-1}$, where $t-1$ is the previous *aligned* date. In 2004, EURUSD has no rows for 9 dates on which GSPC and FIGRX trade (including 2004-01-02 and 2004-01-05), and it has rows on 7 US market holidays that the other two series lack; these 16 dates are dropped (7 + 5 dates in 2005).
* **Lag.** The example at date $t$ has features (GSPC change at $t$, EURUSD change at $t$) and target (FIGRX change at the *next aligned date*). The first aligned date has no previous close and the last has no next day, so the number of examples is the number of common dates minus 2.
* **Year boundary.** Each year is built from its own files: the 2004 examples have all targets in 2004 (last target 2004-12-31), and the 2005 examples start on 2005-01-05. The 2004-12-31 close is not used in the primary analysis, and no 2005 value enters the training set. As a sensitivity analysis the first 2005 change is also computed against the 2004-12-31 close, which adds one test example.
* **Labels.** UP ($+1$) if the next-day change is positive, otherwise DOWN ($-1$). An unchanged price (7 days in 2004, 4 in 2005) is labelled DOWN; such a day has zero return either way.

<!-- BEGIN:p2_data -->
| Year | GSPC rows | EURUSD rows | FIGRX rows | Common dates | Daily changes | Lagged examples | First example (t → t+1) | Last example (t → t+1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 2004 | 252 | 250 | 252 | 243 | 242 | 241 | 2004-01-07 → 2004-01-08 | 2004-12-30 → 2004-12-31 |
| 2005 | 252 | 250 | 252 | 245 | 244 | 243 | 2005-01-05 → 2005-01-06 | 2005-12-29 → 2005-12-30 |
<!-- END:p2_data -->

The preprocessing note says `data2004.X` is 243 × 2. From the supplied files I get 243 common dates in 2004, but only 241 usable lagged examples. I could not reproduce 243 examples for 2004 (the 2005 files do give 243 examples from 245 common dates), so I report the counts obtained from the files. The raw common-date count is not the number of valid examples.

### Methods

**A. Linear classifier.** The model $t(\mathbf x)=w_1x_1+w_2x_2+w_0$ is fitted by ordinary least squares to the real-valued next-day change $y$,

$$
R(\mathbf w)=\frac1n\sum_{i=1}^{n}\bigl(\mathbf w\cdot\mathbf x_i+w_0-y_i\bigr)^2,
$$

using `numpy.linalg.lstsq`. The decision is UP if $\mathrm{sign}(w_0^*+w_1^*x_1+w_2^*x_2)>0$, DOWN otherwise.

**B. Quadratic classifier.** The decision function is $g(\mathbf x,\mathbf w)=w_1x_1+w_2x_2+w_3x_1^2+w_4x_2^2+w_5x_1x_2+w_0$. The assignment does not say how to fit it, so I chose an unregularized logistic regression: $P(\mathrm{UP}\mid\mathbf x)=1/(1+e^{-g})$ with the mean negative log-likelihood

$$
L(\mathbf w)=\frac1n\sum_{i=1}^{n}\Bigl[\ln\bigl(1+e^{g(\mathbf x_i,\mathbf w)}\bigr)-t_i\,g(\mathbf x_i,\mathbf w)\Bigr],\qquad t_i\in\{0,1\},
$$

minimized by Newton's method with backtracking, and the class is UP when $g>0$. This is a standard binary-classification fit with a convex objective and no hyperparameters, so no regularization strength or other model-selection choice is introduced. Least squares on $\pm1$ labels would not really be a classification fit, and a perceptron or a hard-margin SVM does not converge on non-separable data. The fit converged in 5 iterations (gradient norm $3\times10^{-17}$, Hessian condition number 7.2). The program stops with an error if the classes were separable by a quadratic curve, because then the maximum-likelihood estimate does not exist; this did not happen. Each model is fitted once on the 2004 data and the same fitted model is used for its training and test plots.

<!-- BEGIN:p2_coef -->
| Model | w0 (intercept) | w1 (x1) | w2 (x2) | w3 (x1²) | w4 (x2²) | w5 (x1x2) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear (OLS on % change) | 0.06002 | 0.08843 | -0.003328 | – | – | – |
| Quadratic (logistic MLE) | 0.2562 | 0.1457 | 0.182 | -0.1057 | -0.2941 | 0.2212 |
<!-- END:p2_coef -->

### Decision regions

Each plot shows the actual labels (blue circles = UP, orange triangles = DOWN), the predicted regions (light blue = UP, light orange = DOWN), and the decision boundary $g=0$. Both axes cover $[-2\%,+2\%]$; one 2004 point lies just outside this window (a EURUSD change of +2.05% on 2004-04-02, not drawn) and none of the 2005 points do.

<div class="grid2">
<figure><img src="../results/problem2/fig_linear_train_2004.png"><figcaption><b>Figure 3</b> Linear model, 2004 training data.</figcaption></figure>
<figure><img src="../results/problem2/fig_linear_test_2005.png"><figcaption><b>Figure 4</b> Linear model, 2005 test data.</figcaption></figure>
<figure><img src="../results/problem2/fig_quadratic_train_2004.png"><figcaption><b>Figure 5</b> Quadratic model, 2004 training data.</figcaption></figure>
<figure><img src="../results/problem2/fig_quadratic_test_2005.png"><figcaption><b>Figure 6</b> Quadratic model, 2005 test data.</figcaption></figure>
</div>

The linear boundary is almost vertical: it predicts DOWN only when the S&P 500 fell by more than about 0.68% (at EURUSD change 0); the EURUSD coefficient is tiny. The quadratic boundary is an ellipse-like curve around the middle of the data, and it predicts UP in a region that contains most points.

### Trading results on 2005

The account is either 100% in FIGRX or 100% in cash. Cash earns nothing, there are no transaction costs, and SELL means moving to cash (no shorting). The decision at the close of day $t$ gives the position held over the next aligned day, which earns the FIGRX change $r_{t+1}$. With signal $s_t\in\{0,1\}$,

$$
\mathrm{GAIN}=100\Bigl[\prod_{t}\bigl(1+s_t\,r_{t+1}/100\bigr)-1\Bigr],\qquad
\mathrm{EXPOSURE}=\frac1T\sum_t s_t .
$$

All three strategies use the same 243 evaluation days (decisions on 2005-01-05 to 2005-12-29, returns on 2005-01-06 to 2005-12-30). Buy-and-Hold has $s_t=1$ throughout; its gain equals the FIGRX close on 2005-12-30 over the close on 2005-01-05.

<!-- BEGIN:p2_perf -->
| Strategy | GAIN (%) | EXPOSURE (%) | Position switches | Days | Accuracy 2004 / 2005 (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Linear classifier | 21.10 | 82.7 | 68 | 243 | 52.3 / 56.0 |
| Quadratic classifier | 14.24 | 78.2 | 80 | 243 | 54.8 / 54.7 |
| Buy-and-Hold | 15.13 | 100.0 | 0 | 243 | – / 54.3 |
<!-- END:p2_perf -->

<figure>
<img src="../results/problem2/fig_supplementary_cumulative_gain_2005.png" style="width:78%">
<figcaption><b>Figure 7</b> (supplementary) Cumulative gain over the 2005 test days.</figcaption>
</figure>

On the closing prices the linear classifier has the highest gain (21.10% against 15.13% for Buy-and-Hold), with 82.7% exposure. The quadratic classifier is slightly below Buy-and-Hold (14.24%, exposure 78.2%).

**Sensitivity.** Each variant refits the models on its own 2004 training set; no 2005 target is used in any fit.

<!-- BEGIN:p2_sens -->
| Variant | Test days | GAIN Linear (%) | GAIN Quadratic (%) | GAIN Buy-and-Hold (%) |
| :--- | ---: | ---: | ---: | ---: |
| primary (Close, within-year) | 243 | 21.10 | 14.24 | 15.13 |
| year-boundary bridge (2005-01-04 change uses 2004-12-31 close) | 244 | 21.10 | 14.24 | 14.92 |
| Adj Close instead of Close | 243 | 28.46 | 23.15 | 21.77 |
<!-- END:p2_sens -->

The ranking depends on the price field. FIGRX paid a distribution in December 2005: on 2005-12-02 the `Close` falls by 4.72%, but the adjusted close rises by 0.64%. With `Close`, that drop is a loss in the simulation although an investor would have received the distribution; both classifiers were invested on that day, like Buy-and-Hold, so all three strategies absorb it. With `Adj Close` all gains are higher, Linear is still first (28.46%), and the quadratic classifier (23.15%) is now above Buy-and-Hold (21.77%), whereas it was below with `Close`. In the year-boundary variant both classifiers are in cash on the one extra day, so their gains are unchanged, while Buy-and-Hold takes that day's 0.18% loss (14.92%).

### Discussion

**(a) Can this strategy be used in practice?** I would not bet my own money on it.

* *The predictive signal is very weak.* The correlation between next-day FIGRX change and today's GSPC change is 0.07 in 2004 and 0.06 in 2005; for EURUSD it is −0.01 and −0.05. On the 2005 test days the linear classifier is right 136/243 times (56.0%) and the quadratic one 133/243 times (54.7%), whereas always predicting UP is right 54.3% of the time. The linear model predicts UP on 83% of the days, so it is close to Buy-and-Hold with a few exits after large S&P falls.
* *The gain difference could be luck.* The linear classifier's advantage comes from its 42 cash days, on which FIGRX changed by −0.118% on average the next day. The standard error of that mean is 0.112%, so it is about one standard error from zero. The quadratic classifier's 53 cash days average +0.017%. There is a single test year and a single path, and the rankings change with the price field, so I cannot conclude that either model has skill.
* *The simplified backtest cannot be executed as described.* A mutual-fund order has to be placed before the daily cutoff (stated as 3 pm in the assignment, i.e. before the market close) and is executed at that day's net asset value. The strategy needs the closing values of GSPC and EURUSD on day $t$ and then earns the change from the NAV of day $t$ to day $t+1$. That would require trading at today's close after seeing today's close, which an order placed before the cutoff cannot do. Using only information available before the cutoff would be a different model, which I did not test. An order placed after the cutoff gets the next NAV, i.e., the return one day later than assumed here.
* *Costs and restrictions are ignored.* The linear and quadratic strategies switch position 68 and 80 times in 243 days. The assignment assumes no transaction costs, no taxes, and 0% on cash; real funds restrict or penalize frequent trading, which is the practice behind the 2003 mutual-fund scandal mentioned in the assignment. Any fee per switch would reduce the gains of 21% and 14% considerably.
* *Market timing is hard.* If prices already reflect public information such as today's S&P move, a simple model on two daily changes should find little to exploit; the results are consistent with that.

**(b) VC-theoretical explanation: why no complexity control?** Both models are fixed and very simple. The linear classifier has VC dimension $h=3$ (three parameters) and the quadratic one $h=6$ (six parameters in the fixed basis $1,x_1,x_2,x_1^2,x_2^2,x_1x_2$). With $n=241$ training samples the ratio $n/h$ is 80 and 40, far above the range ($n/h<15$) where Section 4.4 says the confidence interval cannot be ignored and complexity must be matched to the data (SRM). The VC bound for classification (4.11) with $\eta=\min(4/\sqrt n,1)$ gives a confidence term $\Phi$ that bounds the gap between training and test error; for regression the penalization factor (4.15) is a multiplier on the training MSE:

<!-- BEGIN:p2_vc -->
| Model | n | n / h | η = min(4/√n, 1) | Φ (confidence interval, 4.11b) | Regression factor r(p, n), (4.15) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| linear (h = 3) | 241 | 80.3 | 0.258 | 0.295 | 1.39 |
| quadratic (h = 6) | 241 | 40.2 | 0.258 | 0.381 | – |
<!-- END:p2_vc -->

So with these $n/h$ values empirical risk minimization is expected to generalize, and there is no complexity parameter left to select: the structure is fixed by the assignment (two inputs, one linear and one quadratic model), not by a parameter that must be tuned. The observed accuracies agree with this: the training and test accuracies of each model are close (52.3% / 56.0% for linear and 54.8% / 54.7% for quadratic), so there is no visible overfitting gap. The bound is distribution-free and loose (about 0.3–0.4), so it only says that the gap cannot be large. It does not say that the error is small: the test accuracies are close to chance level and to the 54.3% of the trivial "always UP" rule. The difficulty is therefore not overfitting but that two daily changes carry very little information about tomorrow's FIGRX change, and a more complex model would not make up for that. It would increase $h$, the bound, and the variance with no reason to expect lower test error.

## Reproducibility and conventions

Commands, dependencies, seeds, and output files are listed in `hw2/README.md`. Convention choices that the assignment leaves open, all documented above: (i) the primary Problem 1 candidate range DoF ≤ n/2 and the orthonormal parameterization of the same trigonometric space; (ii) Risk measured against the noise-free target; (iii) price field `Close`, within-year construction, previous aligned date for changes, and zero-change days labelled DOWN; (iv) logistic maximum likelihood for the quadratic classifier; (v) cash earns 0 and the position decided at the close of day $t$ earns the return of the next aligned date.
