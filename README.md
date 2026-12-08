# Predictive Learning

Coursework for Predictive Learning at NTNU.

## Structure

```text
Predictive_Learning/
├── hw1/      Homework 1: Risk Minimization + Model Selection
├── hw2/      Homework 2: VC Theory and Its Applications
├── hw3/      Homework 3: Optimization + Neural Networks + SOM
└── project/  Course project: midterm research proposal (slides + speaker script)
```

Lecture materials (`Materials/`) are kept local and not tracked.

## Homework 1

| Problems | Topic | Script | Report |
| --- | --- | --- | --- |
| 2.7, 2.8 | kNN classification of US election outcomes from obesity %, k chosen by leave-one-out CV | `solve_classification.py` | `classification_report.md` |
| 2.11, 2.12 | Polynomial regression (trigonometric and algebraic families) with Schwartz-criterion and cross-validated model selection on simulated data | `solve_regression.py` | `regression_report.md` |

- Submission PDF: `hw1/Homework1_61547048S_黃竑喆.pdf`
- Report source: `hw1/report/final_homework1.md` (rebuild the PDF with `uv run --no-project --with markdown python report/build_pdf.py`; requires Google Chrome)
- Diagnostic sklearn reference checks: `sklearn_reference_check.py`, `sklearn_reference_problem_2_8_check.py`

### Setup

```bash
cd hw1
uv venv
uv pip install -r requirements.txt   # or requirements-lock.txt for exact versions
```

### Run

```bash
uv run solve_classification.py   # Problems 2.7 and 2.8
uv run solve_regression.py       # Problems 2.11 and 2.12
```

Outputs (CSV, JSON, and figures) are written to `hw1/results/`.

### Tests and checks

```bash
uv run --with pytest pytest test_classification.py test_regression.py
uv run sklearn_reference_check.py
uv run sklearn_reference_problem_2_8_check.py
```

## Homework 2

| Problem | Topic | Script |
| --- | --- | --- |
| 1 | Model selection (FPE, GCV, VC, leave-one-out CV) for trigonometric polynomial regression, following Sec. 4.4 | `problem1_model_selection.py` |
| 2 | Trading FIGRX with a linear and a quadratic classifier trained on 2004 and tested on 2005 | `problem2_trading.py` |

- Submission PDF: `hw2/Homework2_61547048S_黃竑喆.pdf`
- Report source: `hw2/report/final_homework2.md`
- Setup, reproduction commands, results, and methodology notes: [`hw2/README.md`](hw2/README.md)

### Run

```bash
cd hw2
uv run --no-project --isolated --with-requirements requirements-lock.txt python problem1_model_selection.py
uv run --no-project --isolated --with-requirements requirements-lock.txt python problem2_trading.py
uv run --no-project --isolated --with-requirements requirements-lock.txt python -m pytest tests
```

Outputs (CSV, JSON, and figures) are written to `hw2/results/`.

## Homework 3

| Problem | Topic | Script |
| --- | --- | --- |
| 1 | Batch SOM (4 × 4) clustering of 17 European languages from encoded body-part words, following Sec. 6.7 | `som_languages.py` |
| 2 | Backpropagation update rules for MLP classification with the log-likelihood loss (derivation + gradient check) | `backprop.py` |
| 3 | RBF (Example 6.3) and MLP (Example 6.1) regression of a noisy sine-squared target with 2–25 hidden units | `regression_networks.py` |

- Submission PDF: `hw3/Homework3_61547048S_黃竑喆.pdf`
- Report source: `hw3/report/final_homework3.md`
- Setup, reproduction commands, results, and methodology notes: [`hw3/README.md`](hw3/README.md)
- The Moodle data file `euro_lang.csv` and the course handouts are not tracked; place `euro_lang.csv` at `hw3/data/euro_lang.csv` to rerun Problem 1.

### Run

```bash
cd hw3
run() { uv run --no-project --isolated --python 3.13 --with-requirements requirements-lock.txt python "$@"; }
run som_languages.py
run backprop.py
run regression_networks.py
run -m pytest tests
```

Outputs (CSV, JSON, and figures) are written to `hw3/results/`.

## Course Project

Midterm research proposal: *Impact of Weather Information Availability on One-Hour-Ahead Bike-Sharing Demand Forecasting: A Cross-Model Study*, using the Seoul Bike Sharing Demand dataset (`project/data/SeoulBikeData.csv`).

| File | Description |
| --- | --- |
| `project/presentation.qmd` | Slide source (Quarto reveal.js; styled by `theme.scss`, `cover.css`) |
| `project/presentation.pptx` | PowerPoint deck, generated from `project/pptx/` |
| `project/presentation.pdf` | PDF export of the deck |
| `project/presentation.html` | Rendered reveal.js version (assets in `presentation_files/`) |
| `project/presentation_script.pdf` | Speaker script |
| `project/eq/` | Equation SVGs used in the slides |

### Rebuild the PowerPoint deck

```bash
cd project/pptx
npm install
node make_pptx.mjs      # writes ../presentation.pptx
./export_check.sh       # optional: export PDF via PowerPoint (macOS) and rasterise pages
```

See `project/pptx/REVISION_NOTES.md` for layout and equation-rendering notes. The reveal.js version is rebuilt with `quarto render project/presentation.qmd`.
