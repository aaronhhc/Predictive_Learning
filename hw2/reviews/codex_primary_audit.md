# Independent primary audit: NTNU Predictive Learning HW2

Date: 2026-11-17. Reviewer: Codex, independently reviewing the supplied implementation and artifacts.

## 1. Verdict

**BLOCKED. Do not advance this version to secondary sign-off.**

The main trading results are independently reproduced. The prescribed trigonometric basis, parameter count, selection formulas, experimental settings, primary-range summary statistics, and report layout largely pass. However, the extended-range experiment admits numerically rank-deficient designs and reports incorrect least-squares errors, predictions, and FPE selections. The report interprets these numerical artifacts as statistical behavior. This is an important correction, not a cosmetic issue; see **P1-1**.

No P0 defect was established in the required primary experiment or the primary trading calculation. The verdict does not mean that the entire submission must be redone. Correct or withdraw the unsupported extended-range results, qualify the associated numerical claims, and address the reporting points below before secondary sign-off. Historical preservation of the untracked instructor inputs also remains unverified; an authenticated earlier copy or hash manifest is needed for that claim.

Only this review was written inside the repository. No implementation, test, result, figure, instructor input, HW1 file, or submission PDF was edited. All diagnostic scripts, environments, rerun outputs, and page renders were placed under `/private/tmp/`.

## 2. Specification established from the original materials

I read all three HW2 pages, the preprocessing note, all six pages of Section 2.4, all eight pages of Section 4.4, and every row of all six financial CSVs. The textbook excerpts are scanned images; I rendered and read their pages rather than treating empty text extraction as their contents.

The governing distinctions are:

- **HW2 explicitly prescribes** `b + sum_i [w_i sin(ix) + v_i cos(ix)]`, the two regression data types, the Section 4.4 experimental procedure, and graphical comparisons analogous to Figures 4.10–4.11. The textbook's algebraic-polynomial basis is an example, not permission to substitute it for the assigned trigonometric basis.
- Section 4.4, printed pp. 142–144, specifies repeated independent training realizations, independent test evaluation, and percentile boxplots. It says “say, 300”; using 300 is fully appropriate. The referenced examples use noise `(n=30, sigma=1)`, sine-squared `(n=100, sigma=0.2)`, and noise `(n=100, sigma=1)`. Section 2.4 equation (2.15) supplies the sine-squared target and uniform input distribution. Its separate 25-sample example with noise variance 0.1 is not the Figure 4.11a experiment.
- Section 4.4 p. 140 motivates `h <= 0.5n` while discussing a usable regression bound. **Neither HW2 nor the experiment description formally mandates this as a universal search limit.** The primary limit is a defensible, disclosed implementation choice. The textbook Figure 4.10 even shows selected complexities above 15 for `n=30`, so that figure cannot establish a mandatory half-sample search limit.
- The textbook calls the plotted quantity prediction risk/MSE, but does not explicitly state in this excerpt whether synthetic test responses include fresh observation noise. Figure 4.11a's sub-0.04 risks strongly support the report's noise-free interpretation. That is an inference from the figure, not an explicit definition. Section 4.11b's plotted scale and its stated `sigma=1` are themselves difficult to reconcile. Following the stated sigma is reasonable.
- **Problem 2 explicitly requires** 2004 training, 2005 testing; continuous-target OLS followed by a sign decision; a binary classifier with exactly the six quadratic terms; four plots over `[-2%, +2%]`; GAIN and EXPOSURE against Buy-and-Hold; and discussion of practicality, personal willingness to trade, and VC theory/complexity control.
- Logistic maximum likelihood, numerical tolerances, seeds, test-set size, handling of exactly zero returns, within-year endpoints, and a supplementary cumulative-wealth plot are implementation choices. The assignment does not mandate logistic regression, a particular optimizer, reproducing its sample boundary, or reproducing its sample trading curve.
- The preprocessing note explicitly aligns dates **before** computing changes. It also explicitly claims a `243 x 2` 2004 matrix; that count conflicts with the supplied CSVs under a strictly within-year, properly lagged construction. This discrepancy must remain visible rather than being hidden by fabricated endpoint values.

## 3. Requirement-by-requirement compliance

“Pass” below concerns the supplied data and stated conventions, not unrestricted validity for arbitrary future datasets.

| Requirement | Status | Independent evidence / qualification |
| --- | --- | --- |
| Exact `sin(ix), cos(ix)` basis including intercept | Pass in definition; numerical qualification | `trig_basis.py:28`, `:83`; no `2*pi*i*x` substitution. Exact orthonormalization preserves the space; the approximate float64 evaluation does not preserve all high-DoF fits accurately. P1-1. |
| `DoF = 2m+1` | Pass | Both trigonometric coefficients per frequency plus one intercept; candidate dimensions and saved selected DoF agree. |
| FPE equation (2.11) | Pass | `(1+p)/(1-p)` times training MSE, with `p=(2m+1)/n`; `problem1_model_selection.py:72`. |
| GCV equation (2.13) | Pass | `(1-p)^(-2)` times training MSE; `problem1_model_selection.py:77`. |
| VC equation (4.15), not generic BIC/AIC | Pass | Reciprocal positive bracket with `p-p*ln(p)+ln(n)/(2n)`; `problem1_model_selection.py:82`. |
| LOOCV as average of n held-out squared errors | Pass formula; qualified numerical exclusions | Hat identity is correct for a full-rank fit. Numerically rejected values are not necessarily mathematically undefined. P2-1. |
| Targets, input distribution, noise, sample sizes | Pass | Uniform `[0,1]`, Gaussian noise, and the three settings above; independent stream reconstruction reproduced representative responses and risks. |
| 300 repetitions, independent test data | Pass | All 30 scenario/range/method groups contain reps 0–299 exactly once; 1,000 test points per realization; distinct spawned training/test streams. |
| Fair comparison of criteria | Pass with qualification | Same realizations, candidate definition, fitted models, and test samples; test data do not select the four actual methods. CV's numerical exclusions reduce its effective pool; extended-range numerical corruption compromises that comparison. |
| Primary `DoF <= n/2` restriction | Acceptable disclosed choice | Not formally imposed by HW2. Report should retain that distinction. Maximum odd DoF 15 and 49 are correct. |
| Infinite criteria, ties, and rank deficiency | Partial / fail at high DoF | Nonfinite values are excluded and ties prefer smaller m. VC first becomes infinite at odd DoF 21/81 for n=30/100. The QR-diagonal rank check misses admitted designs of numerical rank 89 with 95–97 columns. P1-1. |
| Preserve function space and predictions | Partial | Representative primary fits agree with raw-basis arbitrary precision, including large-risk examples. Extended-range predictions and selections fail. |
| Claimed sklearn discrepancy | Pass, version-dependent | Reproduced its numerical values and traced them to sklearn 1.9.1's default dense `tol=1e-6`; a smaller explicit tolerance restores agreement. P2-4. |
| Noise-free risk versus noisy-test MSE | Pass with attribution caveat | Both saved; typical noisy MSE has the expected noise floor. Clean risk is reasonable for the textbook plots, but should be called inferred. |
| Problem 1 numerical tables and graphs | Internally consistent, partly invalid numerically | Summary percentiles independently recomputed from all rows; full analysis rerun exactly reproduces CSVs. Main plotted statistics agree with rows. Extended-range numerical values cannot be certified. |
| Original CSV parsing, dates, close column | Pass | Independent parsers used header names, date sorting, and the fourth EURUSD field. GSPC is descending; FIGRX/EURUSD ascending. No duplicate dates; EURUSD weekday fields agree. |
| Percentage changes and alignment | Pass under preprocessing note | Align first, then `100*(P_current/P_previous-1)`; saved arrays agree within `1.12e-14`. Previous date is previous **aligned** date, sometimes spanning multiple US trading days. |
| Features at t, target at next aligned date | Pass | Independently rebuilt all feature/target pairs and dates; no same-day target substitution. |
| No target leakage / year boundaries | Pass | Every training target is in 2004. Fits use no 2005 data. Optional past-price bridge changes only the first 2005 feature calculation. |
| 241 training / 243 test examples | Pass for supplied files; source discrepancy unresolved | Common dates are 243/245; differencing and lagging leave 241/243. Instructor's preprocessed matrix is absent. See section 5. |
| Linear OLS on continuous y and sign rule | Pass | Independent LAPACK QR OLS coefficients and all 2005 signals reproduced. |
| Exactly six quadratic features and sign-derived labels | Pass with explicit zero convention | `[1,x1,x2,x1^2,x2^2,x1*x2]`; y>0 maps to UP and y<=0 to DOWN. Convention affects training and resulting trading performance. P2-2. |
| Unregularized logistic fitting | Pass | Objective has no penalty; Newton Hessian and gradient are correct; independent SciPy optimization reaches the same objective and signals. Logistic is explicitly identified as a choice. |
| Four required boundary plots | Pass | Both models on both years; both axes fixed to [-2,2] percentage points; actual labels and regions shown. One 2004 point outside the prescribed window is disclosed; no test point outside. |
| GAIN, EXPOSURE, timing, cash counts, compounding | Pass under assignment abstraction | Independently reproduced all primary gains/exposures and every saved cumulative-wealth row. Same return intervals for all strategies. |
| Close versus Adjusted Close | Pass calculations; qualify event attribution | Primary uses Close. Adjusted-price sensitivity independently reproduced. CSV price adjustments support, but do not themselves authenticate, the specific distribution-event claim. |
| Practical trading feasibility and own-money question | Pass | Explicitly declines own-money use and identifies unavailable closing information at the assumed execution price. Actual cutoff times should be sourced rather than treating 3 pm as a universal rule. |
| VC explanation and statistical/profitability claims | Partial | Dimensions and numerical terms are correct; low capacity/fixed families explain no tuned complexity parameter. Formal bound applicability and strength are overstated; P2-3. No significant trading skill is established. |
| Report answers explicit questions | Substantially yes | Both problems and both Problem 2 discussion questions are answered. Textbook protocol also mentions fitting-MSE boxplots; training MSE is saved but is not plotted. A small supplementary plot would follow that paragraph completely; the explicitly referenced figures themselves show risk and DoF. |
| Tests and reproducibility | Pass for rerun data; minor documentation issues | 44 tests passed; independent checks went beyond them. README provides inputs/dependencies/seeds, but optional shell syntax and version capture need improvement. PDF build itself was not rerun. |
| Ten-page PDF completeness/layout | Pass | All ten pages rendered and visually inspected; page-by-page observations in section 6. |
| Tables, JSON/CSV, PDF agreement | Pass internal consistency | Table regeneration in a temporary mirror produced identical Markdown; quoted-number checker passes; PDF tables visually agree. All seven PDF-embedded figures have decoded RGB pixels identical to their saved PNGs. |
| Preserve HW1 and original inputs | Pass during audit; partial historical proof | 58 tracked HW1 files match HEAD blob content cryptographically. All initial snapshot hashes remain unchanged. HW2 is untracked; no trusted pre-implementation original-input baseline exists here. |

## 4. Independently recomputed Problem 1 results

### Formulas and evaluation protocol

I verified the scanned textbook equations directly. For example, at p=0.4 FPE is `2.333333333333333`, GCV is `2.777777777777778`. Re-evaluating the VC expression reproduces Figure 4.9's ten rounded factors with maximum absolute difference `4.97552658e-5`.

For a fixed predictor, the population identity is

`E[(f_hat(X)-Y)^2] = E[(f_hat(X)-f(X))^2] + sigma^2`

when fresh test noise is independent and zero mean. It is not a pointwise finite-test identity, and the medians of two distributions do not have to differ by exactly sigma squared. The report's two saved measures correctly separate these quantities. The criteria estimate noisy response risk; subtracting an irreducible constant would not change their population risk ordering, but the clean-risk distributions emphasize estimation error.

The following medians were recomputed from all 300 saved realizations, independently of the project's summary function. A separate full rerun into `/private/tmp/` reproduced all four Problem 1 CSV files exactly, including every selected model and risk. This establishes reproducibility, not correctness of the solver at ill-conditioned candidates.

| Scenario | Method | Clean-risk median | Clean-risk 95th percentile | Noisy-test MSE median | DoF median |
| --- | --- | ---: | ---: | ---: | ---: |
| Noise n=30 | FPE | 0.0410548114 | 107.207135 | 1.05303112 | 1 |
| Noise n=30 | GCV | 0.0309785230 | 0.689769163 | 1.04373430 | 1 |
| Noise n=30 | VC | 0.0160784932 | 0.150397258 | 1.01852905 | 1 |
| Noise n=30 | LOO | 0.0315158899 | 0.463372189 | 1.04513829 | 1 |
| Sine-squared n=100 | FPE | 0.00537038757 | 12.7134171 | 0.0457999342 | 9 |
| Sine-squared n=100 | GCV | 0.00484572844 | 0.0198622598 | 0.0454341631 | 9 |
| Sine-squared n=100 | VC | 0.00497112050 | 0.0121581476 | 0.0454956802 | 7 |
| Sine-squared n=100 | LOO | 0.00495523585 | 0.0218655746 | 0.0454500296 | 9 |
| Noise n=100 | FPE | 0.00957804378 | 0.340424142 | 1.02889890 | 1 |
| Noise n=100 | GCV | 0.00885912183 | 0.160925084 | 1.02389194 | 1 |
| Noise n=100 | VC | 0.00474805212 | 0.0398654452 | 1.00777238 | 1 |
| Noise n=100 | LOO | 0.00897227233 | 0.171566158 | 1.02021482 | 1 |

VC's mean noisy-minus-clean risk is independently consistent with the noise variance: `0.9939105`, `0.0401324`, and `1.0010764` for the three scenarios. The report appropriately describes GCV as having the slightly lowest sine-squared median and VC as having a smaller upper tail, rather than claiming universal VC superiority or a statistically significant difference.

### Raw-basis arbitrary-precision oracle

The independent oracle did **not** import `problem1_model_selection`, its fitting functions, or its tests. It reconstructed the documented RNG streams, evaluated raw `[1,sin(x),cos(x),...,sin(mx),cos(mx)]` entries with mpmath at the exact float-valued input locations, solved least squares with arbitrary-precision QR, and evaluated predictions at all 1,000 reconstructed test points. For candidate selection it performed a separate raw-basis QR and evaluated each nested candidate, its residuals, leverage, and four criterion values in high precision. The two extreme cases were repeated at **230 and 330 digits**, producing the same displayed raw-model MSE and risks; selection calculations used 260 digits.

| Scenario, rep (zero-based), DoF | Saved clean risk | Independent raw-basis risk | Assessment |
| --- | ---: | ---: | --- |
| Noise n=30, rep 0, 1 | 0.00151016071244061 | 0.00151016071244064 | Agreement |
| Sine-squared n=100, rep 0, 7 | 0.0124771046233018 | 0.0124771046233018 | Agreement |
| Noise n=100, rep 0, 1 | 0.00158662087081663 | 0.00158662087081659 | Agreement |
| Noise n=30, rep 82, 15 | 106.449741858451 | 106.449741858466 | Agreement near primary 95th-percentile tail |
| Noise n=30, rep 145, 15 | 4,210,726.0211438 | 4,210,726.0210835 | Agreement even at extreme primary risk |
| Sine-squared n=100, rep 12, 43 | 12.6672769194823 | 12.6672769194653 | Agreement near primary 95th-percentile tail |
| Sine-squared n=100, rep 211, 47 | 4.0811183293e18 | 4.0823349144e18 | 0.0298% risk error; absolute precision claims must be qualified |
| Noise n=30, rep 183, 27 | 1.8025517297e19 | 1.8025992548e19 | Relative error about 0.00264% |
| Sine-squared n=100, rep 224, 97 | 5.1696652276e29 | 7.2489912104e61 | Failure: about 32 orders of magnitude |
| Noise n=100, rep 105, 95 | 8.1034376485e30 | 8.6852655712e57 | Failure: about 27 orders of magnitude |

The exact Cholesky construction is mathematically sound: its lower-triangular change-of-basis matrix has a nonzero diagonal, so every leading `2m+1` block spans the prescribed space. The problem is subsequent finite-precision interpolation and fitting on badly conditioned **sampled** designs. Population L2 orthonormality does not guarantee good conditioning on a particular finite sample.

Independent raw-QR selections for rep 0 in all three scenarios agree with all four saved primary choices. High-precision comparisons for reps 224 and 105 also preserve their primary choices, but contradict the extended FPE choices:

| Extended-range case | Saved FPE choice | Raw-basis FPE choice | Raw minimum FPE | Raw FPE at saved choice |
| --- | ---: | ---: | ---: | ---: |
| Sine-squared n=100, rep 224 | DoF 97 | **DoF 11** | 0.0396020219 | 0.0959029969 |
| Noise n=100, rep 105 | DoF 95 | **DoF 1** | 0.759743701 | 1.85954347 |

Thus these examples do not merely have different extrapolation risks: the reported selected models are wrong. I did not independently recompute all 900 realizations in arbitrary precision, and do not certify the remaining extended-range selections.

### sklearn disagreement and numerical LOO exclusions

The saved sklearn disagreement is real in the audited environment:

| n=30, rep 0 | Raw-basis exact LOO | sklearn default `tol=1e-6` | sklearn explicit `tol=1e-12` |
| --- | ---: | ---: | ---: |
| DoF 17 | 341.811882537 | 341.811882939 | 341.811882939 |
| DoF 19 | 14,470.5372867 | 220.606435897 | 14,470.5373887 |
| DoF 21 | 12,352.2028049 | 166.580535525 | 12,352.2018148 |

Local source inspection confirmed sklearn 1.9.1 passes `self.tol` as `cond` to dense SciPy least squares. At DoF 19 its leave-one-out fits have rank 18 or 19 under the default; at DoF 21 they have rank 20. With the smaller explicit tolerance all retain the intended rank. This supports the saved explanation, but it is a configurable, version-specific cutoff effect rather than an inherent disagreement with sklearn.

The implementation correctly reports how often its safeguards trigger. The word “undefined” must be read as a computational policy: for sine-squared rep 0 at DoF 49, exact `min(1-h_ii)=3.85578e-13` and LOO is finite, `83,990,526.0282`. At rep 211, DoF 47, exact `min(1-h_ii)=7.19655e-21` and LOO is finite, `2.23012e16`. Both are rejected by the numerical `1e-9` cutoff, but neither is mathematically undefined. They would not beat the low-DoF CV choices in these checks. No global claim that the cutoff never affects a selected model was established.

## 5. Independently rebuilt Problem 2

The independent pipeline used plain CSV/date parsing, inner date intersections, ratio-form changes, LAPACK QR OLS, and SciPy `trust-exact` optimization of the unpenalized logistic objective. It did not import the project's parsing, feature, fitting, trading, or test functions. Logistic coefficients agreed within approximately `4.3e-9`, mean NLL was `0.6832686165654`, and the Hessian's minimum eigenvalue was positive (`0.05627`), supporting a finite, locally unique optimum on these full-rank data. Every resulting 2005 signal and compounded wealth row agreed.

### Dates, counts, lag, and the 243-row discrepancy

| Quantity | 2004 | 2005 |
| --- | ---: | ---: |
| GSPC / EURUSD / FIGRX raw rows | 252 / 250 / 252 | 252 / 250 / 252 |
| Common dates | 243 | 245 |
| Within-year changes | 242 | 244 |
| Valid feature/next-return examples | **241** | **243** |
| Positive / zero / negative targets | 124 / 7 / 110 | 132 / 4 / 107 |
| First feature -> target | 2004-01-07 -> 2004-01-08 | 2005-01-05 -> 2005-01-06 |
| Last feature -> target | 2004-12-30 -> 2004-12-31 | 2005-12-29 -> 2005-12-30 |

The nine 2004 US trading dates absent from EURUSD are Jan 2, Jan 5, May 24, Jul 1, Aug 2, Oct 11, Nov 11, Dec 27, Dec 28. The seven EURUSD dates absent from the US series are Jan 19, Feb 16, May 31, Jun 11, Jul 5, Nov 25, Dec 24. In 2005 the corresponding counts are seven and five. Every saved feature/target date pair matched the independent rebuild; maximum numeric array discrepancy was `1.11023e-14` percentage points, attributable to equivalent arithmetic order.

The first training feature can be checked directly: GSPC `1123.67 -> 1126.33`, EURUSD `0.78284 -> 0.78948`, with the following FIGRX target `24.450001 -> 24.870001`. The test Buy-and-Hold endpoints are `27.50` on Jan 5 and `31.66` on Dec 30.

**241 is not an established coding error.** The supplied 2004 intersection contains 243 price dates, not 243 lagged examples. Two endpoints are unavailable under the disclosed within-year rule. Earlier data might supply the first feature; using a 2005 target for the last training feature would violate the stated training-year separation. The supplied files do not establish how the instructor produced its 243-row structure. It could involve different historical inputs or endpoint conventions; it is not possible to identify its exact cause from the note alone. Obtain the actual instructor `data2004`/`data2005` structures, their dates, and endpoint policy before claiming the discrepancy is definitively an instructor error. The report appropriately discloses it.

The sentence at `report/final_homework2.md:163` that the Dec 31, 2004 close “is not used in the primary analysis” is too broad: it is used for the **last training target**. It is not used as the prior close for the first 2005 feature. The implementation itself handles this correctly.

### Models and primary trading results

Independent OLS `[intercept, GSPC, EURUSD]`:

`[0.0600232153422278, 0.0884341283076314, -0.00332768996133776]`.

Independent quadratic logistic coefficients, in the prescribed order:

`[0.2561597663, 0.1457004285, 0.1820391078, -0.1056794068, -0.2940735538, 0.2211824807]`.

| Strategy | Independently computed GAIN | EXPOSURE | Invested / cash intervals | Position switches | Correct test signs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | **21.0981422995%** | **82.7160493827%** | 201 / 42 | 68 | 136 / 243 |
| Quadratic | **14.2434977574%** | **78.1893004115%** | 190 / 53 | 80 | 133 / 243 |
| Buy-and-Hold | **15.1272727273%** | **100%** | 243 / 0 | 0 | 132 / 243 |

For each signal at t I multiplied wealth by `1 + return(t+1)/100` if invested, otherwise by one. There is no shorting, arithmetic summation of gains, or same-day target leakage. Buy-and-Hold uses exactly the same intervals and also equals `100*(31.66/27.50-1)`. “Days” here means aligned evaluation intervals; some span removed business dates. These are not all 252 US trading sessions of a complete calendar-year backtest. The report correctly gives the actual endpoints. The switch count excludes initial entry and final liquidation; it measures changes between adjacent saved positions.

Independent sensitivity calculations:

| Convention | Linear GAIN | Quadratic GAIN | Buy-and-Hold GAIN |
| --- | ---: | ---: | ---: |
| Close, primary within-year | 21.0981423% | 14.2434978% | 15.1272727% |
| First 2005 change bridged from 2004; 244 intervals | 21.0981423% | 14.2434978% | 14.9183345% |
| Adjusted Close, refit on adjusted 2004 targets | 28.4599365% | 23.1506155% | 21.7736056% |
| Train quadratic with zero targets labelled UP | unchanged | **15.5133007%** | unchanged |
| Exclude seven zero targets from quadratic training only | unchanged | **16.3837771%** | unchanged |

The last two are audit diagnostics, not mandated replacements. They show why the zero-return policy is consequential: zero-return **test** intervals do not affect wealth directly, but training labels alter coefficients and positions on nonzero-return intervals. UP labelling gives 207 invested test intervals; excluding zeros gives 201, versus 190 in the primary quadratic fit. The quadratic versus Buy-and-Hold ranking is therefore sensitive to this legitimate convention as well as to the price field.

Close and Adjusted Close are not interchangeable. The supplied Dec 2, 2005 observations give `-4.7231781%` Close return and `+0.6443062%` adjusted return, and both classifiers are invested. The numerical statement is verified. A distribution is a plausible interpretation of the adjustment; the actual event needs a fund distribution record if stated as authenticated history. The report does not mistake the primary Close backtest for a complete total-return strategy.

### Practical timing and statistical interpretation

The implementation has no hidden train/test leakage, but the assignment's trading abstraction gives the signal access to the closing indicators at the execution price for that same close. That access is not achievable by an ordinary order submitted before the relevant cutoff. An after-cutoff order normally receives the next applicable NAV, so its position would start earning a later interval's return. The report identifies this distinction accurately; a delayed-execution strategy would require a separately specified and tested experiment.

The SEC's [prospectus guidance](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/how-read-1) confirms next-calculated-NAV pricing and describes many funds' 4 pm Eastern valuation time. Thus the assignment's “3 pm” should be attributed to the assignment and not elevated to a universal current cutoff. The SEC also distinguishes abusive arrangements and late trading in its [2003 action summary](https://www.sec.gov/newsroom/press-releases/2003-168-sec-takes-steps-address-late-trading-market-timing-related-abuses). The report's reluctance to trade, transaction-cost concerns, and lack-of-skill conclusion are appropriate; no claim of dependable profitability or statistical significance is supported by a single test year.

The linear cash-day mean and naive standard error independently reproduce `-0.1177543%` and `0.1118389%`; the quadratic cash-day mean is `+0.0166327%`. Those are descriptive calculations, not a time-series-robust significance test. Serial dependence and selection of cash intervals must be considered before interpreting an inferential standard error.

## 6. Reporting, PDF, and reproducibility audit

### Numerical agreement

- Existing suite: **44 passed in 18.50 seconds**. Command used `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`, and a `/private/tmp/` pytest base directory to avoid repository writes.
- Full Problem 1 rerun: all **9,000** replication rows, all 30 summary rows, penalty factors, and conditioning-table values matched the saved CSV values exactly in this environment. This does not resolve P1-1.
- Full Problem 2 rerun into a temporary directory: all five CSV files were byte-identical to the saved versions. Independent rebuilding and fitting separately reproduced the financial values above.
- Independent percentile aggregation: maximum difference from saved summary percentiles was **zero**.
- `report/check_numbers.py` passed. This is a string-presence check and was not treated as a full numerical or semantic oracle.
- `fill_tables.py` ran only in an isolated mirror; the refreshed report Markdown was byte-identical. The report tables, JSON/CSV values, and displayed PDF numbers agree at their stated rounding.
- All seven embedded PDF images were extracted and compared as decoded RGB pixels against saved PNGs: **exact equality**. Direct views of the saved plots agree with the plotted medians/whiskers. No stale-figure defect was established.
- Saved extended-range figures do represent the saved experiment, but the experiment itself contains incorrect fits. Internal artifact agreement is not evidence against that finding.

### All ten PDF pages inspected

| Page | Contents / visual result |
| --- | --- |
| 1 | Identity, setup, basis, criteria and LOO equations: present, readable, no clipping. |
| 2 | Candidate/numerical policies and conditioning table: intact; equations and table stay within margins. |
| 3 | Diagnostic table and Figure 1: intact; figure labels readable and caption present. |
| 4 | Figure 2 and main numerical table: intact; dense but readable at normal zoom/enlargement; no split rows. |
| 5 | Discussion and extended-range table: intact; the issue is numerical validity, not layout. |
| 6 | Problem 2 preprocessing table and linear equation: complete and readable. |
| 7 | Logistic objective, coefficient table, two linear plots: complete; legends/axes readable. |
| 8 | Two quadratic plots, compounding equation, performance table: complete and within margins. |
| 9 | Cumulative-gain plot, sensitivity table, discussion: complete. Timing discussion continues onto page 10 without losing text. |
| 10 | Rest of discussion, VC table and reproducibility: complete; no clipped bottom content. |

No missing page, missing figure, clipped equation, split table, or unreadable required plot was found. The continuation of a paragraph between pages 9 and 10 is ordinary pagination, not missing content.

### README and environment

The README identifies supplied inputs, seeds, output paths, assumptions, and the extra dependencies for cross-checks and PDF generation. The computations reproduced using an isolated environment: Python 3.13.14, NumPy 2.5.5, SciPy 1.18.1, mpmath 1.4.1, scikit-learn 1.9.1, Matplotlib 3.11.2, pytest 9.2.0. Plot raster dimensions/styles vary slightly with library versions; the underlying numerical reruns agree.

I did not rebuild the PDF: the current build invokes a hard-coded macOS Chrome installation, uses network KaTeX, and writes the submission PDF. Those dependencies are disclosed. Its current output was instead rendered and inspected in full. A future clean build is not cryptographically or operationally established by this audit.

`README.md:25` includes literal `[--reps 300]` in a purported shell command. Those brackets express optional syntax to a reader, but are not directly executable argparse syntax. Use a directly runnable command, and record versions or a lockfile for the cutoff-sensitive checks.

## 7. Findings and actionable references

### P0

None established for the required primary experiment or the primary financial backtest.

### P1-1 — Extended-range fits and FPE selections are numerically incorrect

**Location:** `hw2/trig_basis.py:93`–`:111`; `hw2/problem1_model_selection.py:121`–`:137`; `hw2/report/final_homework2.md:58`, `:89`, `:131`–`:147`. Concrete saved counterexamples: `hw2/results/problem1/problem1_replications.csv:5247` and `:7057`.

**Evidence:** For sine-squared rep 224, the admitted DoF-97 evaluated design has condition number approximately `4.07e16` and SVD numerical rank **89**, while its smallest relative unpivoted QR diagonal is `9.74e-9`, passing the `1e-10` check. The saved training MSE is `0.0001681071375`; the raw-basis 230/330-digit value is **0.001460441578**. Raw risk is **7.2489912104e61**, not `5.1696652276e29`. Independent FPE selects DoF **11**, not 97. For noise n=100 rep 105, DoF 95 has numerical rank **89**, raw training MSE **0.04768060167**, not `0.01642001489`; the independent FPE choice is DoF **1**, not 95.

**Why it matters:** The solver treats roundoff/interpolation perturbations as additional fitting directions, underestimates residual error, and changes which model minimizes FPE. The report's explanation in terms of unusually lucky residual degrees of freedom does not account for these demonstrated cases. The extended-range percentiles, boundary-selection rates, and Figure S1 cannot be trusted without recomputation. The primary spot checks are much better behaved, but do not justify a blanket “same predictions/every candidate” claim.

**Required correction:** Use an accuracy-controlled calculation for unstable candidates, or withdraw unsupported extended-range numerical conclusions and explicitly delimit the validated range. If recomputed, regenerate affected rows, summaries, figures, and report together. Add adversarial raw-basis high-precision validation that includes these counterexamples and selection changes. A QR-diagonal threshold alone is insufficient.

**Why the 44 tests missed it:** `tests/test_problem1.py:96` checks a raw-basis exact fit at m=6; `:125` checks nested fits only through m=7. Its basis fixture has maximum m=13, while the production n=100 extended range reaches m=48. `check_references.py:107` likewise stops at m=10 for its raw-fit comparison. These do not validate the failing DoF 95–97 computations.

### P2-1 — Numerical rejection is described as mathematical undefinedness

**Location:** `hw2/problem1_model_selection.py:33`, `:134`; `hw2/report/final_homework2.md:58`, `:87`.

The exact positive leverage denominators and finite LOO values above refute literal mathematical undefinedness. Rename/describe these as numerically unresolved or excluded by tolerance. Explain the resulting effective CV pool and, if retaining a claim of unchanged selections, provide evidence across the actual realizations. This safeguard is sensible; its interpretation is the issue.

### P2-2 — Zero-return convention affects the trained classifier and strategy ranking

**Location:** `hw2/problem2_trading.py:103`–`:106`; `hw2/report/final_homework2.md:164`, `:237`.

DOWN-at-zero is explicitly documented and acceptable in an otherwise underspecified binary convention. However, “such a day has zero return either way” only explains its direct test-wealth effect. Independently changing the seven training zero labels to UP changes quadratic gain from **14.24% to 15.51%**, and excluding those training observations gives **16.38%**. Both exceed primary Buy-and-Hold's 15.13%. Mention this sensitivity or qualify the ranking as conditional on zero encoding. Do not change the primary policy silently.

### P2-3 — VC-bound interpretation overstates what these data establish

**Location:** `hw2/report/final_homework2.md:261`–`:270`; descriptive standard error at `:256`.

The dimensions h=3/6, n/h=80.3/40.2, eta=0.25766, and Phi=0.29505/0.38141 are numerically correct. Equation (4.11) is an upper bound on **population classification risk**, with probability at least `1-eta` under its sampling assumptions. It is not a deterministic two-sided bound on the realized 2005 test error. Here confidence is only about **74.2%**, and 30–38 percentage points is a loose allowance. The financial sequence has not been established to satisfy independent, identically distributed sampling from a common training/test distribution. “Distribution-free” does not remove those sampling requirements.

Use the capacity calculation as a conditional/qualitative explanation for keeping two fixed simple families, not as a validated guarantee about this time series. Similar observed train/test accuracies do support “no visible gap in this sample,” but do not prove that weak signal is the only difficulty or that a richer model could not help. Label the cash-day standard error as the naive independent-observation calculation rather than a robust significance test.

### P2-4 — Version-sensitive reference check and runnable README syntax

**Location:** `hw2/check_references.py:85`, `:101`; `hw2/requirements.txt:1`; `hw2/README.md:25`, `:34`.

The sklearn discrepancy is correctly diagnosed for the observed default but depends on its version and tolerance. Record those settings and include an explicit smaller-tolerance comparison so readers do not infer that sklearn intrinsically fails at these DoF values. Remove literal optional brackets from the executable README command. Dependencies are currently unpinned.

### P2-5 — A few reporting statements need narrower wording

**Location:** `hw2/report/final_homework2.md:163`, `:191`, `:249`, `:257`.

- Dec 31, 2004 Close **is** used by the last primary training target; only its use as the first 2005 prior close is omitted.
- Least squares on binary labels is a valid way to construct a classifier, so the dismissal at line 191 is incorrect. Logistic regression needs no such dismissal to justify it. A hard-margin SVM is infeasible on nonseparable data; that is different from a generic statement that it “does not converge.”
- Attribute the December distribution inference to the observed adjustment or supply a fund record. Attribute 3 pm to the assignment; avoid presenting it as a universal actual cutoff.

## 8. Preservation and exact evidence still needed

At audit start I computed SHA-256 hashes of all existing files under HW1 and HW2. At the end, all those original paths retained the same hashes. Separately, all **58 tracked HW1 files** were compared by SHA-256 against bytes obtained from `git show HEAD:<path>` and matched. This is content evidence, not file-size or timestamp evidence.

`git status` initially showed the entire `hw2/` directory as untracked, and no HW2 commit history was available. Consequently there is **no authenticated pre-Claude baseline** here for the four instructor PDFs or six CSVs. The following identifies the audited versions and can detect subsequent changes; it cannot by itself prove they were never altered before this review.

| Instructor input | SHA-256 |
| --- | --- |
| `HW2.pdf` | `623ccbf635e2d4ad8483c89866c6f4cff70e7896c67ac0fc5da57ad00d4eb32b` |
| `section2_4.pdf` | `eb3963731b7be797511dc3710d87926999fbae22ee2e8f67456c9983504f9864` |
| `section4_4.pdf` | `93803f92ef2c18f1d414132f9912130c0404bfca0baa11a5e26eff08aa43bd2e` |
| `Data Preprocessing for Homework 2.pdf` | `fce38b4d4cb41ffe871a36ef331724d6343cc47c7e7d771408309308a354853c` |
| `data/EURUSD_2004.csv` | `d054b0cfcee1cb38fbc5d9b7a8ffb2f3f27aec6ab8f2a92db1d8e830cab3ddfb` |
| `data/EURUSD_2005.csv` | `9f573af8ecdc774509eaea336d0e51c319cc4387a027b2232c71f71ebb13a9b5` |
| `data/FIGRX_2004.csv` | `e4668f3527e76a826753af73f5a5092a399a1dab4dba932b1989b8790ad6f292` |
| `data/FIGRX_2005.csv` | `e007604d1b92aa1eb08c954050479cd1dbadd5287ef3fa1cfdba2f2f75d0f1ef` |
| `data/GSPC_2004.csv` | `962ae979e1a19747146a7fe696dbd09c88afdb8d79d18d9053de9a32b251ad76` |
| `data/GSPC_2005.csv` | `292cbe352a472b7f0ac2d4a50cad4fba81c6dd875b88dceb81dcbfd8f45faae0` |

Exact additional evidence for unresolved points:

1. **Extended experiment:** corrected candidate-level residuals/criteria and selected-model predictions for the counterexamples, checked against raw-basis arbitrary precision; then a regenerated full set of affected 300-repetition summaries, or an explicit withdrawal of unsupported sensitivity claims. Repeating the existing float64 run or its tests is insufficient.
2. **Instructor preprocessing:** actual `data2004` and `data2005` matrices with their associated date vectors, and the instructor's handling of the first change, last target, missing dates, and zero returns. This would determine the origin of the claimed 243 training rows. It is not necessary to fabricate two rows pending that evidence.
3. **Historical integrity:** pre-implementation trusted copies/download archive or an instructor-authenticated SHA-256 manifest for these ten inputs. The current local manifest only establishes what was reviewed and that this audit preserved it.
4. **Textbook risk definition, if exact author replication is claimed:** original simulation code or a precise author/instructor definition of test risk and the Figure 4.11b noise setting. The present report can instead clearly label its reasonable interpretation and retain both risk measures.
5. **Specific distribution history, if retained as an authenticated event:** Fidelity's distribution history/annual report identifying the FIGRX event around Dec 2, 2005. The Close/Adjusted Close arithmetic itself is already verified.
6. **Clean PDF rebuild claim:** a documented run in a copied workspace with resolved Chrome/KaTeX dependencies, followed by the same ten-page visual check. No PDF-generation failure was observed here; it was not rerun.

Diagnostic evidence currently lives at `/private/tmp/hw2_primary_audit/`: `independent_p1.py`, `independent_p1.json`, `more_p1.py`, `more_p1_output.txt`, `basis_diagnostics.txt`, `loo_threshold_output.txt`, `independent_p2.py`, `independent_p2.json`, `artifact_validation.txt`, the two rerun directories, and ten report-page PNGs. These are temporary audit artifacts, not submission files. The RNG rule, numerical counterexamples, and raw-basis method are recorded above so their conclusions do not depend on those temporary files remaining available.

## 9. Prioritized correction list for Claude Code

1. **Resolve P1-1 first:** reproduce reps 224 and 105 with raw-basis high precision; fix the numerical admissibility/fitting policy or remove unsupported extended-range claims. Regenerate all dependent artifacts if results change. Do not explain the present failure solely as statistical overfitting.
2. Narrow numerical-validation and LOO wording to what was actually established; include high-DoF counterexamples in meaningful independent validation.
3. Qualify VC theory for sampling assumptions, population risk, probability, and loose bounds; keep trading-performance claims descriptive.
4. Explain the zero-label training sensitivity and correct the Dec 31 sentence and classifier-method wording.
5. Make README commands directly runnable; record cutoff-sensitive dependency versions/settings. Preserve the documented 241/243 construction pending actual instructor matrices.
6. Obtain trusted original-input provenance if historical preservation must be certified; rebuild and visually recheck the final PDF after authorized corrections.

**Secondary review readiness: not yet.** The independently reproduced trading backtest and the primary-range typical results provide a solid base, but the submitted sensitivity results require correction or explicit withdrawal before this version can receive secondary sign-off.
