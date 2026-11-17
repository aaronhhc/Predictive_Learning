# Homework 2

Name: 黃竑喆  
Student ID: 61547048S  
Repository: [https://github.com/aaronhhc/Predictive_Learning/tree/main/hw2](https://github.com/aaronhhc/Predictive_Learning/tree/main/hw2)

Topics: VC-theory and its applications

## Problem 1 — Model selection with trigonometric polynomials

### Setup

The candidate models are trigonometric polynomials

$$
f_m(x)=b+\sum_{i=1}^{m}\bigl[w_i\sin(ix)+v_i\cos(ix)\bigr],\qquad \mathrm{DoF}=2m+1,
$$

where $m=0$ gives the constant model (DoF = 1). I kept both the sine and the cosine terms and used the argument $ix$ exactly as written in HW2. Following the protocol in Section 4.4, I generated 300 independent training sets with $x\sim U[0,1]$ for each of three settings:

* pure Gaussian noise, $y=\varepsilon$, $\sigma=1$, $n=30$ (Fig. 4.10);
* sine-squared, $y=\sin^2(2\pi x)+\varepsilon$, $\sigma=0.2$, $n=100$ (Fig. 4.11a);
* pure Gaussian noise, $\sigma=1$, $n=100$ (Fig. 4.11b).

For each training set, each of the four criteria below chooses $m$ from the same data, and the chosen model is then evaluated on an independent test set of 1000 uniform points. The master seed is 20261117; repetition *r* of scenario *s* takes its training and test data from two separate random streams spawned from `SeedSequence([20261117, s, r])`.

**Risk.** In the figures, the risk is the MSE of the selected model against the noise-free target $f(x)$ on the test points. The textbook excerpt does not say whether its test targets include noise, but in Fig. 4.11a the risks are around $10^{-2}$, below the noise variance $\sigma^2=0.04$, so I assume that the plotted risk excludes the noise. I also recorded the MSE against noisy test targets $y=f(x)+\varepsilon$, which is larger by about $\sigma^2$ (the "noisy test y" column below).

### Selection criteria

With $p=\mathrm{DoF}/n$ and $R_{\mathrm{emp}}=\frac1n\sum_i (y_i-\hat f_m(x_i))^2$, each analytic criterion estimates the prediction risk as $r(p,n)R_{\mathrm{emp}}$ (Sections 2.4 and 4.4):

$$
r_{\mathrm{fpe}}=\frac{1+p}{1-p},\qquad
r_{\mathrm{gcv}}=\frac{1}{(1-p)^{2}},\qquad
r_{\mathrm{vc}}=\Bigl(1-\sqrt{p-p\ln p+\tfrac{\ln n}{2n}}\Bigr)_{+}^{-1}.
$$

For the VC method I used $h=\mathrm{DoF}=2m+1$, since the model is linear in its parameters. The fourth method is leave-one-out cross-validation:

$$
R_{\mathrm{cv}}=\frac1n\sum_{i=1}^{n}\bigl(y_i-\hat f_m^{(-i)}(x_i)\bigr)^2 .
$$

I did not use AIC, a generic BIC, or the Schwartz criterion from HW1. To compute LOO efficiently I used the least-squares identity $y_i-\hat f_m^{(-i)}(x_i)=e_i/(1-h_{ii})$, where $h_{ii}$ is the hat-matrix diagonal, and I checked it against explicit refitting.

**Choosing $m$.** I select the candidate with the smallest finite estimated risk and break exact ties in favour of the smaller $m$. Infinite estimates, and LOO values excluded by the numerical tolerance described below, are never selected. Since $m=0$ always gives a finite value, a choice always exists.

### Candidate range and numerical details

**Candidate range.** I only considered $\mathrm{DoF}\le n/2$, i.e. $m\le 7$ (DoF ≤ 15) for $n=30$ and $m\le 24$ (DoF ≤ 49) for $n=100$. This is my own conservative choice, not a requirement of HW2. It follows the remark in Section 4.4 that $h\le 0.5n$ should hold, and it is the range in which I could verify the numerical fits. The textbook's Fig. 4.10 shows selected DoF above 15 at $n=30$, so the book probably searched a wider range. An earlier version of this report also included a wider range (DoF up to $n-2$), but its high-DoF fits turned out to be numerically wrong (for example, FPE selected DoF 97 in one sine-squared realization where exact arithmetic gives DoF 11), so I withdrew those results.

**Why I changed the parameterization.** On $[0,1]$ the columns $\sin(ix)$ and $\cos(ix)$ are nearly collinear: the frequencies are only 1 rad apart, while orthogonality on an interval of length 1 would need $2\pi$. In double precision the raw design matrix therefore becomes numerically rank deficient from about DoF 15–21 (see the table below and `results/problem1/raw_basis_conditioning.csv`), and an ordinary `lstsq` on the raw columns would silently fit a smaller model. I kept the model and only changed how the same function space $V_m=\mathrm{span}\{1,\sin ix,\cos ix: i\le m\}$ is parameterized:

1. I computed the Gram matrix $\int_0^1 b_jb_k\,dx$ of the raw basis in closed form with 150+ digit arithmetic (mpmath) and took its Cholesky factor.
2. This gives functions $\phi_0,\dots,\phi_{2m}$ that are orthonormal in $L_2[0,1]$ and span exactly $V_m$ for every $m$ (Gram–Schmidt in the order $1,\sin x,\cos x,\sin 2x,\dots$).
3. I tabulated each $\phi_j$ once at Chebyshev nodes and evaluate it as a Chebyshev series (accuracy about $10^{-12}$).

In exact arithmetic this gives the same least-squares fits, hat matrices, and DoF as the raw basis. The fits are computed in float64 with Householder QR (one QR gives every nested candidate), and the sampled design matrix still becomes ill-conditioned as DoF/$n$ grows, so I checked the accuracy instead of assuming it.

**Checking the fits.** I compared every candidate fit in all 900 realizations with an arbitrary-precision solution of the raw sin/cos least-squares problem (mpmath, 80 digits for $n=30$ and 160 for $n=100$; the results were unchanged at 120 more digits for the 24 hardest realizations). For one sample of each size, the table shows that float64 least squares on the raw columns is already 56% wrong at DoF 49, while the orthonormal parameterization has a relative error of about $10^{-10}$.

<!-- BEGIN:p1_cond -->
| n | DoF = 2m+1 | cond(raw columns) | Numerical rank of raw matrix (float64) | Training-MSE rel. error, raw float64 LS | Training-MSE rel. error, orthonormal float64 LS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 7 | 5.2e+05 | 7 | 3.2e-14 | 1.4e-15 |
| 30 | 13 | 5.8e+11 | 13 | 1.3e-06 | 9.7e-14 |
| 30 | 15 | 4.3e+13 | 15 | 2.2e-05 | 1.8e-12 |
| 100 | 21 | 2.9e+16 | 18 | 0.00091 | 4.4e-16 |
| 100 | 35 | 6.8e+16 | 22 | 0.23 | 3.2e-12 |
| 100 | 49 | 8.7e+16 | 26 | 0.56 | 1.2e-10 |
<!-- END:p1_cond -->

In all 900 realizations, every selection made by fpe, gcv, vc, and cv (and by the best-candidate reference) is the same as with exact arithmetic, and the risk of every selected model agrees within a relative error of $5.1\times10^{-4}$. The largest error is for a DoF-47 model with risk $4\times10^{18}$. Some unselected models near the top of the range (DoF 45–49) are less accurate: their float64 risk is off by up to 5.4% (training MSE by up to 0.1%). For this reason I only claim accuracy for what I actually checked, and this is also why I dropped the wider range.

**Excluded LOO values and infinite VC bounds.** I exclude a LOO value from CV when $1-h_{ii}<10^{-9}$ for some $i$. Such a value is not mathematically undefined (the exact $1-h_{ii}$ is positive and the exact LOO error is finite), but it cannot be computed reliably. A second safeguard, which would drop a candidate if some $|R_{jj}|<10^{-10}|R_{00}|$ in the QR factor, never triggered. The VC bound becomes infinite when $p-p\ln p+\ln n/(2n)\ge 1$, which happens for DoF ≥ 21 at $n=30$ and DoF ≥ 80 at $n=100$ (`results/problem1/penalty_factors.csv`). Both are outside the candidate range ($p\le 0.5$), so this rule never triggered; FPE and GCV would likewise be infinite for $p\ge 1$. The table counts how often each rule was triggered over all candidates of the 300 repetitions:

<!-- BEGIN:p1_diag -->
| Scenario | Max DoF | Candidate fits | LOO excluded by tolerance | CV selections changed without the tolerance (exact) | VC bound infinite | Rank safeguard triggered |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pure noise, n = 30, σ = 1 | 15 | 2400 | 20 | 0 | 0 | 0 |
| Sine-squared, n = 100, σ = 0.2 | 49 | 7500 | 1451 | 0 | 0 | 0 |
| Pure noise, n = 100, σ = 1 | 49 | 7500 | 1415 | 0 | 0 | 0 |
<!-- END:p1_diag -->

At $n=100$ about 19% of the candidate fits had their LOO value excluded. These are the highest-DoF models, where some training point has leverage within $10^{-9}$ of 1. In exact arithmetic their LOO values are finite and, in every one of the 900 realizations, larger than the LOO value of the model that CV selected. The tolerance therefore makes the CV candidate pool smaller but does not change any CV selection.

**Checks of the formulas.** The VC factor reproduces all ten "penalization factor" values printed in Fig. 4.9 (for $n=25$ and $h=m+1$) to within $5\times10^{-5}$, which is the rounding of the printed values, and I checked FPE and GCV by hand. The nested-QR fits agree with `numpy.linalg.lstsq`, and the LOO identity agrees with explicit refits and with a 100-digit exact computation. The 58 automated tests cover these checks, the seeds, the selection rules, and cases from the withdrawn range.

### Results

<figure>
<img src="../results/problem1/fig_4_10_noise_n30.png" style="width:50%">
<figcaption><b>Figure 1</b> (analogue of Fig. 4.10). Pure Gaussian noise, $n=30$, $\sigma=1$, 300 realizations. Top: risk (log scale); bottom: selected DoF. Box = 25th–75th percentile, bar = median, whiskers = 5th and 95th percentiles.</figcaption>
</figure>

<figure>
<img src="../results/problem1/fig_4_11_n100.png" style="width:98%">
<figcaption><b>Figure 2</b> (analogue of Fig. 4.11). $n=100$, 300 realizations: (a) sine-squared, $\sigma=0.2$; (b) pure noise, $\sigma=1$.</figcaption>
</figure>

The table summarizes the 300 realizations of each setting. "Risk worse / better than vc" is the percentage of realizations in which a method's chosen model has a strictly larger / smaller risk than the model chosen by VC; in the remaining realizations both chose the same $m$. The last row of each block is an oracle that picks the best candidate using the test set and is shown only for reference.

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

*Pure noise.* Here the best model is the constant (DoF 1). VC chose DoF 1 in 99% of the realizations at $n=30$ and in all of them at $n=100$, so its median risk (0.0161 and 0.00475) is essentially the oracle's. The other three methods fitted some structure to the noise in about a quarter of the realizations (they chose DoF 1 in 69–78% of runs). As a result, their median risk is about twice that of VC (0.031–0.041 against 0.016 at $n=30$, and 0.0089–0.0096 against 0.0048 at $n=100$), and their upper tails are much heavier: at $n=30$ the 95th percentile of the risk is 0.15 for VC, compared with 0.69 for GCV, 0.46 for CV, and 107 for FPE. FPE does worst at small $n$ because its penalty is the mildest of the three.

*Sine-squared.* With 100 samples all four methods chose about 7–9 degrees of freedom, and their median risks are very close (0.0048–0.0054). In this case VC does not have the lowest median: GCV does (0.00485), and VC (0.00497) and CV (0.00496) are practically tied. VC has the smallest upper tail (95th percentile 0.0122, against 0.0199 for GCV, 0.0219 for CV, and 12.7 for FPE), but a worse lower tail (5th percentile 0.0031 against 0.0019), because it usually chose DoF 7 while the oracle's median is DoF 9. This matches the textbook's remark that VC "still shows the lowest variability" for larger $n$. In my results, however, this comes from VC being slightly conservative, not from a lower typical error.

*Limitations.* These results come from three simulation settings, one basis, and one candidate range (DoF up to $n/2$), so they do not show that VC selection is better in general. A wider candidate range could change the comparison, especially for FPE, but I could not compute it reliably and do not report it. Part of VC's advantage comes from its strong penalty at large $p$, which helps when the target is pure noise but could hurt when the target really needs a large model. My setup also differs from the textbook figures in two ways. The basis is trigonometric rather than algebraic, and the pure-noise risk at $n=100$ is about $5\times10^{-3}$ here (as expected, since a constant fit has risk about $\sigma^2/n=0.01$ for $\sigma=1$), whereas Fig. 4.11b shows values near $10^{-4}$, which is what $\sigma=0.1$ would give. I used the stated $\sigma=1$.

## Problem 2 — Trading FIGRX

### Data and preprocessing

I used only the six supplied files, which come in two formats. The GSPC and FIGRX files are Yahoo-style CSV files with a header (GSPC newest-first, FIGRX oldest-first, both with `Close` and `Adj Close`), while the EURUSD files have no header and four columns: *day number, M/D/YYYY, weekday, rate*. I parsed all series by date and cross-checked the weekday field of the EURUSD files.

* **Prices.** I used closing prices (the `Close` column), as the assignment asks. `Adj Close` is used only in a sensitivity check, because for FIGRX it also reflects distributions (see below).
* **Calendar.** For each year I aligned the three series by date and kept only the dates present in all three (step 3 of the instructor's note). Daily changes are $100\,(P_t-P_{t-1})/P_{t-1}$, where $t-1$ is the previous *aligned* date. In 2004, EURUSD has no rows for 9 dates on which GSPC and FIGRX trade (including 2004-01-02 and 2004-01-05), and it has rows on 7 US market holidays that the other two series lack; these 16 dates are dropped (7 + 5 dates in 2005).
* **Lag.** The example for date $t$ uses the GSPC and EURUSD changes at $t$ as features and the FIGRX change at the *next aligned date* as the target. The first aligned date has no previous close and the last one has no next day, so each year gives two fewer examples than common dates.
* **Year boundary.** Each year is built from its own files. All 2004 targets are in 2004 (the last one is 2004-12-31), and the 2005 examples start on 2005-01-05. The 2004-12-31 close is used for the last training target (the change from 2004-12-30 to 2004-12-31) but not as the previous close for the first 2005 feature, and no 2005 value enters the training set. In a sensitivity check I also computed the first 2005 change against the 2004-12-31 close, which adds one test example.
* **Labels.** A day is UP ($+1$) if the next-day change is positive and DOWN ($-1$) otherwise, so an unchanged price (7 days in 2004, 4 in 2005) counts as DOWN. On a test day this has no direct effect on wealth, since the return is zero either way, but the 7 training labels do change the fitted quadratic classifier and therefore its positions on other days (see the sensitivity table). The linear model uses the real-valued change and is not affected.

<!-- BEGIN:p2_data -->
| Year | GSPC rows | EURUSD rows | FIGRX rows | Common dates | Daily changes | Lagged examples | First example (t → t+1) | Last example (t → t+1) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 2004 | 252 | 250 | 252 | 243 | 242 | 241 | 2004-01-07 → 2004-01-08 | 2004-12-30 → 2004-12-31 |
| 2005 | 252 | 250 | 252 | 245 | 244 | 243 | 2005-01-05 → 2005-01-06 | 2005-12-29 → 2005-12-30 |
<!-- END:p2_data -->

The preprocessing note says that `data2004.X` is 243 × 2. With the supplied files I get 243 common dates in 2004 but only 241 usable lagged examples. I could not reproduce 243 examples for 2004 (the 2005 files do give 243 examples from 245 common dates), so I use the counts obtained from the files and note the difference here. The number of common dates is not the same as the number of valid examples.

### Methods

**A. Linear classifier.** I fitted the model $t(\mathbf x)=w_1x_1+w_2x_2+w_0$ by ordinary least squares to the real-valued next-day change $y$,

$$
R(\mathbf w)=\frac1n\sum_{i=1}^{n}\bigl(\mathbf w\cdot\mathbf x_i+w_0-y_i\bigr)^2,
$$

using `numpy.linalg.lstsq`. The model predicts UP if $\mathrm{sign}(w_0^*+w_1^*x_1+w_2^*x_2)>0$ and DOWN otherwise.

**B. Quadratic classifier.** The decision function is $g(\mathbf x,\mathbf w)=w_1x_1+w_2x_2+w_3x_1^2+w_4x_2^2+w_5x_1x_2+w_0$. The assignment does not specify how to fit it, so I used unregularized logistic regression, $P(\mathrm{UP}\mid\mathbf x)=1/(1+e^{-g})$, and minimized the mean negative log-likelihood

$$
L(\mathbf w)=\frac1n\sum_{i=1}^{n}\Bigl[\ln\bigl(1+e^{g(\mathbf x_i,\mathbf w)}\bigr)-t_i\,g(\mathbf x_i,\mathbf w)\Bigr],\qquad t_i\in\{0,1\},
$$

with Newton's method and backtracking. A point is classified as UP when $g>0$. Logistic regression is a standard way to fit a binary classifier; its objective is convex and it has no hyperparameters, so no regularization strength or other tuning choice enters the model. Least squares on the $\pm1$ labels or a perceptron would also be reasonable choices, whereas a hard-margin SVM is infeasible because the classes overlap. I chose logistic regression because its unpenalized optimum is unique here and can be found reliably. The fit converged in 5 iterations (gradient norm $3\times10^{-17}$, Hessian condition number 7.2). My code stops with an error if the classes are separable by a quadratic curve, since the maximum-likelihood estimate would then not exist; this did not happen. Each model is fitted once on the 2004 data, and the same fitted model is used for its training and test plots.

<!-- BEGIN:p2_coef -->
| Model | w0 (intercept) | w1 (x1) | w2 (x2) | w3 (x1²) | w4 (x2²) | w5 (x1x2) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear (OLS on % change) | 0.06002 | 0.08843 | -0.003328 | – | – | – |
| Quadratic (logistic MLE) | 0.2562 | 0.1457 | 0.182 | -0.1057 | -0.2941 | 0.2212 |
<!-- END:p2_coef -->

### Decision regions

Each plot shows the actual labels (blue circles for UP, orange triangles for DOWN), the predicted regions (light blue for UP, light orange for DOWN), and the decision boundary $g=0$. Both axes cover $[-2\%,+2\%]$. One 2004 point lies just outside this window (a EURUSD change of +2.05% on 2004-04-02) and is not drawn; all 2005 points are inside it.

<div class="grid2">
<figure><img src="../results/problem2/fig_linear_train_2004.png"><figcaption><b>Figure 3</b> Linear model, 2004 training data.</figcaption></figure>
<figure><img src="../results/problem2/fig_linear_test_2005.png"><figcaption><b>Figure 4</b> Linear model, 2005 test data.</figcaption></figure>
<figure><img src="../results/problem2/fig_quadratic_train_2004.png"><figcaption><b>Figure 5</b> Quadratic model, 2004 training data.</figcaption></figure>
<figure><img src="../results/problem2/fig_quadratic_test_2005.png"><figcaption><b>Figure 6</b> Quadratic model, 2005 test data.</figcaption></figure>
</div>

The linear boundary is almost vertical: the model predicts DOWN only when the S&P 500 fell by more than about 0.68% (at a EURUSD change of 0), and the EURUSD coefficient is tiny. The quadratic boundary is an ellipse-like curve around the center of the data, and its UP region contains most of the points.

### Trading results for 2005

The account is always either 100% in FIGRX or 100% in cash. Cash earns nothing, there are no transaction costs, and SELL means moving to cash (no shorting). The decision made at the close of day $t$ sets the position for the next aligned day, which earns the FIGRX change $r_{t+1}$. With the signal $s_t\in\{0,1\}$,

$$
\mathrm{GAIN}=100\Bigl[\prod_{t}\bigl(1+s_t\,r_{t+1}/100\bigr)-1\Bigr],\qquad
\mathrm{EXPOSURE}=\frac1T\sum_t s_t .
$$

All three strategies are evaluated on the same 243 days (decisions from 2005-01-05 to 2005-12-29, returns from 2005-01-06 to 2005-12-30). Buy-and-Hold has $s_t=1$ throughout, so its gain is simply the FIGRX close on 2005-12-30 relative to the close on 2005-01-05.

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

With closing prices, the linear classifier has the highest gain (21.10%, against 15.13% for Buy-and-Hold) with 82.7% exposure, while the quadratic classifier ends slightly below Buy-and-Hold (14.24%, exposure 78.2%).

**Sensitivity checks.** Each variant refits the models on its own 2004 training set; no 2005 target is used in any fit.

<!-- BEGIN:p2_sens -->
| Variant | Test days | GAIN Linear (%) | GAIN Quadratic (%) | GAIN Buy-and-Hold (%) |
| :--- | ---: | ---: | ---: | ---: |
| primary (Close, within-year) | 243 | 21.10 | 14.24 | 15.13 |
| year-boundary bridge (2005-01-04 change uses 2004-12-31 close) | 244 | 21.10 | 14.24 | 14.92 |
| Adj Close instead of Close | 243 | 28.46 | 23.15 | 21.77 |
| zero-change training days labelled UP (quadratic only) | 243 | 21.10 | 15.51 | 15.13 |
| zero-change training days excluded (quadratic only) | 243 | 21.10 | 16.38 | 15.13 |
<!-- END:p2_sens -->

The comparison between the quadratic classifier and Buy-and-Hold is not robust. With `Adj Close` all gains are higher and the linear classifier is still first (28.46%), but the quadratic classifier (23.15%) is now above Buy-and-Hold (21.77%). On 2005-12-02 the `Close` falls by 4.72% while the adjusted close rises by 0.64%, so I infer that FIGRX paid a distribution on that date (I did not check the fund's records); with `Close` this drop is a loss for all three strategies, since both classifiers were invested that day. The zero-change labels also matter: labelling the 7 unchanged training days UP gives the quadratic classifier 15.51%, and leaving them out of its training set (234 examples) gives 16.38%, both above Buy-and-Hold's 15.13% (14.24% in the main run). In the year-boundary variant both classifiers are in cash on the extra day, so only Buy-and-Hold changes: it takes that day's 0.18% loss (14.92%). Only the linear classifier beats Buy-and-Hold in every variant.

### Discussion

**(a) Can this strategy be used in practice?** I would not bet my own money on it.

* *The signal is very weak.* The correlation between the next-day FIGRX change and today's GSPC change is 0.07 in 2004 and 0.06 in 2005; for EURUSD it is −0.01 and −0.05. On the 2005 test days the linear classifier is right 136/243 times (56.0%) and the quadratic one 133/243 times (54.7%), while always predicting UP is right 54.3% of the time. The linear model predicts UP on 83% of the days, so it behaves like Buy-and-Hold with a few exits after large S&P falls.
* *The extra gain could be luck.* The linear classifier's advantage comes from its 42 cash days, after which FIGRX changed by −0.118% on average. A naive standard error of this mean, treating the days as independent, is 0.112%, so the mean is only about one standard error from zero. This is a descriptive calculation, not a significance test, because returns are serially dependent and the cash days were chosen by the model. The quadratic classifier's 53 cash days average +0.017%. With a single test year, a single price path, and rankings that change with the price field and the zero-label convention, I cannot conclude that either model has real skill.
* *The backtest cannot be traded as described.* According to the assignment, orders must be placed before 3 pm, before the market close, and are executed at that day's net asset value (NAV). My strategy, however, needs the closing values of GSPC and EURUSD on day $t$ and then earns the change from the NAV of day $t$ to day $t+1$, i.e. it trades at today's close after already seeing today's close. An order placed before the cutoff cannot do this, and an order placed after it receives the next NAV, so it would earn the return one day later than assumed here. I did not test a model that uses only information available before the cutoff.
* *Costs and trading limits are ignored.* The linear and quadratic strategies switch position 68 and 80 times in 243 days. The assignment assumes no transaction costs, no taxes, and no interest on cash, but real funds restrict or penalize frequent trading, which is the practice behind the 2003 mutual-fund scandal mentioned in the assignment. Any fee per switch would noticeably reduce the gains of 21% and 14%.
* *Market timing is hard.* If prices already reflect public information such as today's S&P move, a simple model based on two daily changes should find little to exploit, and my results are consistent with that.

**(b) VC-theory explanation: why is there no complexity control?** Both models are fixed and very simple. The linear classifier has VC dimension $h=3$ (three parameters), and the quadratic one has $h=6$ (six parameters in the fixed basis $1,x_1,x_2,x_1^2,x_2^2,x_1x_2$). With $n=241$ training samples, the ratio $n/h$ is 80 and 40, far above the range ($n/h<15$) in which, according to Section 4.4, the confidence interval cannot be ignored and model complexity has to be matched to the data (SRM). The table gives the confidence term $\Phi$ from the classification bound (4.11) with $\eta=\min(4/\sqrt n,1)$, and the penalization factor (4.15) for the linear regression model:

<!-- BEGIN:p2_vc -->
| Model | n | n / h | η = min(4/√n, 1) | Φ (confidence interval, 4.11b) | Regression factor r(p, n), (4.15) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| linear (h = 3) | 241 | 80.3 | 0.258 | 0.295 | 1.39 |
| quadratic (h = 6) | 241 | 40.2 | 0.258 | 0.381 | – |
<!-- END:p2_vc -->

This bound needs to be read with care. It says that if the training days are an independent sample from a fixed distribution, then with probability at least $1-\eta\approx 74\%$ the *expected* (population) classification error of the fitted model is at most its training error plus $\Phi$. It does not directly describe the realized error on the 2005 days, and with $\Phi$ about 0.3–0.4 it is also very loose. Moreover, daily returns are not known to be independent, and nothing guarantees that 2005 follows the same distribution as 2004. I therefore use the bound only as a qualitative argument: with $n/h$ this large, empirical risk minimization over such small, fixed model families should not overfit badly. There is also no complexity parameter to select, because the structure (two inputs, one linear and one quadratic model) is fixed by the assignment rather than tuned.

The observed accuracies agree with this: the training and test accuracies of each model are close (52.3% / 56.0% for the linear model and 54.8% / 54.7% for the quadratic model), so there is no visible overfitting gap in this sample. They are also close to the 54.3% of the trivial "always UP" rule, which shows that the models have little predictive power. My interpretation is that the main difficulty is the weak relationship between today's two changes and tomorrow's FIGRX change, not overfitting. A more complex model would increase $h$ and the bound. I did not test one, and with so little apparent signal I would not expect it to help, but these data do not prove that.

## Reproducibility

Commands, pinned package versions, seeds, tolerances, and output files are listed in `hw2/README.md`. The withdrawn wider-range results are kept, marked as invalid, in `results/superseded/`.
