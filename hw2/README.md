# Homework 2 — VC Theory and Its Applications

- **Student:** 黃竑喆 (61547048S)
- **Course:** Predictive Learning, NTNU
- **Report:** [`Homework2_61547048S_黃竑喆.pdf`](Homework2_61547048S_黃竑喆.pdf)

This homework has two parts. Problem 1 compares four model-selection criteria for trigonometric regression on
simulated data. Problem 2 builds two classifiers that try to time an international mutual fund and backtests them.

| Problem | Topic | Code | Outputs |
| --- | --- | --- | --- |
| 1 (4 pts) | Model selection with FPE, GCV, VC, and leave-one-out CV for trigonometric polynomials (Sec. 4.4 protocol) | `problem1_model_selection.py`, `trig_basis.py` | `results/problem1/` |
| 2 (6 pts) | Trading FIGRX with a linear and a quadratic classifier (train 2004, test 2005) | `problem2_trading.py` | `results/problem2/` |

## Key Results

### Problem 1 — median risk over 300 realizations

| Setting | FPE | GCV | VC | LOO CV |
| --- | ---: | ---: | ---: | ---: |
| Pure noise, n = 30, σ = 1 | 0.0411 | 0.0310 | **0.0161** | 0.0315 |
| Sine-squared, n = 100, σ = 0.2 | 0.00537 | **0.00485** | 0.00497 | 0.00496 |
| Pure noise, n = 100, σ = 1 | 0.00958 | 0.00886 | **0.00475** | 0.00897 |

VC selection is clearly better on pure noise and has the smallest upper tail in all three settings. On the
sine-squared target the four methods are practically tied.

### Problem 2 — 2005 out-of-sample backtest

| Strategy | GAIN | EXPOSURE |
| --- | ---: | ---: |
| Linear classifier | 21.10% | 82.7% |
| Quadratic classifier | 14.24% | 78.2% |
| Buy-and-Hold | 15.13% | 100.0% |

The predictive signal is weak: test accuracy is 56.0% for the linear model and 54.7% for the quadratic model,
against 54.3% for always predicting UP. The ranking of the quadratic classifier against Buy-and-Hold also changes
under reasonable data conventions. The report discusses why this simplified backtest could not be traded in practice.

## Repository Layout

```text
hw2/
├── problem1_model_selection.py         Problem 1 experiment (300 realizations × 3 settings)
├── trig_basis.py                       Orthonormal parameterization of the trigonometric model space
├── validate_problem1_highprecision.py  Arbitrary-precision check of every Problem 1 fit
├── problem2_trading.py                 Problem 2 data pipeline, classifiers, and backtest
├── check_references.py                 Cross-checks against scikit-learn, SciPy, and mpmath
├── tests/                              Automated test suite (58 tests)
├── report/                             Report source, table generator, number checker, PDF builder
├── results/                            Generated figures, CSV, and JSON outputs
├── reviews/                            Independent review notes and responses
├── data/                               Supplied GSPC, EURUSD, and FIGRX price files (2004, 2005)
└── HW2.pdf, section*.pdf, ...          Assignment and supplied course materials
```

## Setup

The results were produced with Python 3.13.14 on macOS (arm64). Exact package versions are pinned in
`requirements-lock.txt`; `requirements.txt` lists the core packages without versions.

The commands use [uv](https://docs.astral.sh/uv/), which creates a temporary environment automatically.
The `--isolated` flag keeps uv from also picking up packages from another active virtual environment.

Building the PDF additionally requires Google Chrome (the macOS path is set in `report/build_pdf.py`)
and network access to load KaTeX.

## Reproducing the Results

Run all commands from the `hw2/` directory.

```bash
# Problem 1 (a few seconds)
uv run --no-project --isolated --with-requirements requirements-lock.txt python problem1_model_selection.py

# Problem 1: arbitrary-precision validation of all 900 realizations (about 1–2 minutes)
uv run --no-project --isolated --with-requirements requirements-lock.txt python validate_problem1_highprecision.py

# Problem 2
uv run --no-project --isolated --with-requirements requirements-lock.txt python problem2_trading.py
```

To regenerate the report:

```bash
uv run --no-project --isolated --with-requirements requirements-lock.txt python report/fill_tables.py
uv run --no-project --isolated --with-requirements requirements-lock.txt python report/check_numbers.py
uv run --no-project --isolated --with-requirements requirements-lock.txt python report/build_pdf.py
```

`fill_tables.py` writes every numeric table in the report from `results/`. `check_numbers.py` verifies that the
numbers quoted in the text match the saved results.

## Testing and Validation

```bash
# Test suite (58 tests, about 20 s)
uv run --no-project --isolated --with-requirements requirements-lock.txt python -m pytest tests

# Independent cross-checks -> results/reference_checks.json
uv run --no-project --isolated --with-requirements requirements-lock.txt python check_references.py
```

- **Problem 1:** the tests cover the selection formulas, the least-squares and leave-one-out computations, the seeds,
  and known failure cases at high model complexity. The validation script compares every candidate fit with an
  arbitrary-precision solution. It exits with a nonzero status if any selection or invariant disagrees.
- **Problem 2:** the tests cover parsing, date alignment, the one-day lag, train/test separation, and the GAIN and
  EXPOSURE calculations.

## Methodology Notes

### Problem 1

- **Model:** $f_m(x) = b + \sum_{i=1}^{m} [w_i \sin(ix) + v_i \cos(ix)]$ with DoF $= 2m + 1$.
- **Candidates:** DoF ≤ n/2. This is a conservative implementation choice, not an assignment requirement.
- **Parameterization:** the raw sin/cos columns become numerically rank-deficient in double precision from about
  DoF 15–21. The code fits the same function space with an orthonormal basis built in extended precision.
- **Risk:** the MSE against the noise-free target on 1,000 independent test points. The MSE against noisy targets is
  also saved.
- **Seeds:** master seed `20261117`. Repetition `r` of setting `s` uses `SeedSequence([20261117, s, r]).spawn(2)`
  for independent training and test streams. Setting index: 0 = pure noise n = 30, 1 = sine-squared n = 100,
  2 = pure noise n = 100.
- **Tolerances:** a leave-one-out value is excluded if $\min_i(1 - h_{ii}) < 10^{-9}$. The validation oracle uses
  80 digits (n = 30) and 160 digits (n = 100).

### Problem 2

- **Prices and alignment:** `Close` prices. The three series are aligned by date within each year.
- **Examples:** the features are the GSPC and EURUSD daily % changes at day t. The target is the FIGRX change at the
  next aligned day. This gives 241 training examples (2004) and 243 test examples (2005).
- **Linear classifier:** ordinary least squares on the real-valued change, classified by sign.
- **Quadratic classifier:** six-term quadratic decision function fitted by unregularized logistic regression
  (Newton's method).
- **Zero-change days:** days with an exactly zero next-day change are labelled DOWN.
- **Sensitivity checks:** `Adj Close` prices, a year-boundary bridge, and two alternative zero-change label policies.

## Outputs

| Path | Contents |
| --- | --- |
| `results/problem1/fig_4_10_noise_n30.*`, `fig_4_11_n100.*` | Boxplots of risk and selected DoF (analogues of Figs. 4.10–4.11) |
| `results/problem1/problem1_replications.csv`, `problem1_summary.csv` | Per-realization selections and summary statistics |
| `results/problem1/highprecision_validation*` | Double-precision vs. arbitrary-precision comparison |
| `results/problem2/fig_{linear,quadratic}_{train_2004,test_2005}.png` | The four required decision-boundary plots |
| `results/problem2/fig_supplementary_cumulative_gain_2005.png` | Cumulative gain of the three strategies |
| `results/problem2/performance_2005.csv`, `sensitivity.csv` | GAIN / EXPOSURE results and sensitivity checks |
| `results/problem2/problem2_summary.json` | Sample counts, coefficients, accuracies, and VC quantities |
| `results/reference_checks.json` | Output of the independent cross-checks |

`results/superseded/problem1_extended_range_INVALID/` keeps an earlier wider-range Problem 1 experiment for
traceability. Its high-DoF results are numerically invalid and are not part of the submission.
