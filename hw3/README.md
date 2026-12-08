# Homework 3 — Optimization + Neural Networks + SOM

- **Student:** 黃竑喆 (61547048S)
- **Course:** Predictive Learning, NTNU
- **Report:** [`Homework3_61547048S_黃竑喆.pdf`](Homework3_61547048S_黃竑喆.pdf) (source: `report/final_homework3.md`)

| Problem | Topic | Code | Outputs |
| --- | --- | --- | --- |
| 1 (3 pts) | Batch SOM (4 × 4) of 17 European languages, Section 6.7 procedure | `som_languages.py` | `results/problem1/` |
| 2 (3 pts) | Backpropagation for MLP classification with the log-likelihood loss (derivation in the report) | `backprop.py` | `results/problem2/` |
| 3 (4 pts) | RBF (Example 6.3) and MLP (Example 6.1) regression with m = 2, 5, 10, 15, 20, 25 | `regression_networks.py` | `results/problem3/` |

## Key results

**Problem 1.** The SOM map puts Finnish and Estonian in one unit, with Hungarian next to them. Czech, Slovakian, and Croatian share a unit next to Polish. Portuguese, Spanish, and Italian share a unit, with French next to them. Norwegian, Swedish, Danish, and Dutch share a unit, with German and English on neighboring units. The quantization error is 1.878.

**Problem 2.** The backpropagation gradients match central finite differences to a relative error of approximately 1e-7 or less for the binary, softmax, and squared-error losses.

**Problem 3.** The table reports the training MSE and the MSE against the noise-free target on a 1001-point grid. The grid MSE is supplementary only and is never used for selection. The RBF columns use the primary procedure, ordinary leave-one-out width selection.

| m | RBF train | RBF grid | MLP train | MLP grid |
| --: | --: | --: | --: | --: |
| 2 | 0.0466 | 0.0516 | 0.0477 | 0.0915 |
| 5 | 0.0126 | 0.0257 | 0.00257 | 0.0183 |
| 10 | 0.00439 | 0.00621 | 0.000925 | 0.574 |
| 15 | 0.00439 | 0.00621 | 0.000551 | 0.712 |
| 20 | 0.00439 | 0.00621 | 0.000547 | 1.90 |
| 25 | 0.00439 | 0.00621 | 0.000534 | 1.57 |

- **RBF, ordinary LOO.** For m ≥ 10, the same wide width (s = 0.631) wins, and its design has numerical rank 9 under the 1e-10 SVD cut-off. The four models are therefore nearly identical, with no overfitting as m grows. The designs are ill-conditioned (output-weight norms about 1e7).
- **RBF, full-rank comparison.** This variant requires rank m + 1 in every fold. It forces narrower widths, and the grid MSE grows to 0.638 at m = 25. That overfitting belongs to this extra constraint only.
- **MLP.** The network minimizes the training MSE with no regularization. It shows clear overfitting for m ≥ 10: grid MSE of 0.57–1.90 and spikes up to 5.8 in gaps between the training inputs. All 40 restarts for m ≥ 10 stopped at the 10,000-iteration limit. The selected fits are the best observed training-loss solutions, not certified optima.

## Implementation choices (summary)

- **SOM.** The map coordinates are scaled to [0, 1]², so the widths 1 → 0.15 equal 3 → 0.45 lattice spacings. The neighborhood is Gaussian, the width decays exponentially over 70 iterations, and the map has no wrap-around. The initial prototypes are 16 random training vectors, with seed 0. Seeds 1–50 are used only for a stability check.
- **RBF.** The k-means centers and the truncated-SVD least-squares weights (cut-off 1e-10) are fitted inside each fold. The held-out point is excluded from its fold's fit, and its prediction error enters the width score. The common Gaussian width comes from 26 log-spaced widths between 0.003 and 1, using **leave-one-out** CV. LOO is used because 5-fold CV leaves only 24 points, too few for 25 centers.
  - Primary selection is ordinary LOO.
  - The full-rank gate is an extra, non-textbook constraint. It was introduced after the first run and is now reported only as a comparison.
- **MLP.** The network has tanh hidden units and a linear output, with standardized input. It uses backprop gradients with SciPy L-BFGS-B, stopping at maxiter 10000, maxfun 50000, gtol 1e-8, or ftol 1e-12. Each m gets 10 seeded restarts, and the restart with the lowest observed training MSE is kept.
- **Data.** One training set (n = 30, σ = 0.1) is drawn with seed 0 and shared by all 12 models.

## Course materials

The course handouts (`HW3.pdf`, `Section_6_7.pdf`, `Example_6_1.pdf`, `Example_6_3.pdf`) and the Moodle data file are excluded from version control by `.gitignore`, because they are distributed through Moodle and not licensed for public redistribution. To rerun Problem 1, download `euro_lang.csv` from Moodle and place it at `hw3/data/euro_lang.csv`. The Problem 1 tests are skipped when the file is missing. Problems 2 and 3 do not need it.

`results/problem1/prototypes.csv` is derived from the Moodle features and is also excluded from version control. Authorized users must restore `data/euro_lang.csv` from Moodle and run `som_languages.py` to regenerate the local prototypes before running the full test suite (one Problem 1 test reads that file).

## Setup and reproduction

The results were produced with Python 3.13.14 on macOS (arm64), using the versions pinned in `requirements-lock.txt`. `requirements.txt` lists the packages without versions. The commands below work as written in both Bash and zsh:

```bash
cd hw3
run() { uv run --no-project --isolated --python 3.13 --with-requirements requirements-lock.txt python "$@"; }
run som_languages.py              # Problem 1 -> results/problem1/  (needs data/euro_lang.csv)
run backprop.py                   # Problem 2 -> results/problem2/gradient_check.json
run regression_networks.py        # Problem 3 -> results/problem3/  (about 15 seconds)
run -m pytest tests               # automated tests
run report/check_numbers.py       # report tables/numbers vs results/
run report/build_pdf.py           # rebuild the PDF (needs Google Chrome and internet for KaTeX)
```

`report/tables.py` prints the report tables from `results/`.

## Layout

```text
hw3/
├── som_languages.py          Problem 1: batch SOM, assignment table, map figure, stability check
├── backprop.py               Problem 2: forward/backward pass (BCE, softmax CE, MSE) + finite-difference check
├── regression_networks.py    Problem 3: data, RBF (k-means + LOO width + LS), MLP (backprop + L-BFGS), figures
├── tests/                    pytest suite
├── report/                   final_homework3.md, build_pdf.py, tables.py, check_numbers.py
├── results/                  problem1/, problem2/, problem3/ (CSV, JSON, PNG)
├── reviews/                  independent audit and remediation summary
├── data/euro_lang.csv        Moodle data file, not tracked (270 features × 17 languages)
└── HW3.pdf, Section_6_7.pdf, Example_6_1.pdf, Example_6_3.pdf   course materials, not tracked
```
