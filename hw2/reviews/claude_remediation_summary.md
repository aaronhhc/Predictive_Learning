# Remediation of the Codex primary audit (HW2)

Date: 2026-11-17. Responds to `reviews/codex_primary_audit.md` (verdict BLOCKED).
Scope: smallest defensible changes. Problem 2 preprocessing, trading definitions, classifier coefficients, and the primary
GAIN/EXPOSURE values are unchanged. This document is ready for **Codex re-review**; it is not a self-approval.

## 1. Finding-by-finding resolution

| Finding | Resolution | Evidence |
| --- | --- | --- |
| **P1-1** Extended-range (DoF up to n−2) fits, risks and FPE selections numerically wrong | **Withdrawn.** The code now evaluates only DoF ≤ n/2 (`Scenario.m_max`); the `range` concept, the full-range rows, summaries, `fig_S1`, the extended-range table and its discussion are removed from the default workflow and the report. The old outputs, report source and PDF are kept unchanged in `results/superseded/problem1_extended_range_INVALID/`, with a `README.md` marking them INVALID. The report says that DoF ≤ n/2 is a conservative implementation choice, not a homework requirement, and that the book's Fig. 4.10 suggests a wider search. | `problem1_model_selection.py` (Scenario.m_max docstring); report §"Candidate range"; superseded README. |
| P1-1: verify primary range in arbitrary precision, including tails | New independent oracle `validate_problem1_highprecision.py` (raw sin/cos columns at the exact float inputs, mpmath with 80 digits for n=30 and 160 for n=100, nested Cholesky, exact LOO with leverages, risk on all 1000 test points). It does not use the project's basis or fitting code. It was run on **every candidate of all 900 realizations**; the 24 realizations with the largest exact risks were re-run with 120 extra digits (no change). | `results/problem1/highprecision_validation.csv`, `highprecision_validation_summary.json`. |
| — result of that check | **No material error affects the primary results.** All 4,500 selections (fpe, gcv, vc, cv, and the oracle reference) equal the exact ones. Selected-model risk relative error ≤ 5.03e-4 (largest: sine-squared rep 211, FPE, DoF 47, risk ≈ 4.08e18). Selected training-MSE relative error ≤ 6.1e-6. Unselected candidates at DoF 45–49 have risk errors up to 5.3% and training-MSE errors up to 9.9e-4; the report states this instead of claiming uniform accuracy. | same JSON; report §"Numerical verification". |
| P1-1: audit counterexamples | Reproduced exactly by the new oracle (300 digits). Sine-squared rep 224: float64 FPE DoF 97, exact DoF 11; DoF-97 training MSE 1.68e-4 vs exact 1.4604e-3; risk 5.17e29 vs exact 7.249e61. Noise n=100 rep 105: float64 DoF 95, exact DoF 1; training MSE 0.01642 vs exact 0.04768; risk 8.10e30 vs exact 8.685e57. The current pipeline selects DoF 1 for rep 105 (the full-range FPE choice no longer exists). | `highprecision_validation_summary.json` → `withdrawn_extended_range_counterexamples`. |
| P1-1: adversarial tests | New `tests/test_problem1_adversarial.py` (10 tests): (i) for reps 224 and 105 the float64 full-range FPE choice is 97/95 while exact is 11/1, training MSE is underestimated by more than 2.5×, risk is wrong by more than 25 orders of magnitude, and the unpivoted QR-diagonal safeguard *accepts* the rank-deficient design (SVD rank < columns); (ii) production evaluates only DoF ≤ n/2; (iii) six tail realizations inside the retained range agree with exact selections, risks and training MSE; (iv) a loose singular-value cutoff (as in sklearn's default) changes LOO at DoF 19, while a full-rank solve reproduces the exact value. | `pytest`: 55 passed. |
| P1-1: remove blanket accuracy claims | `trig_basis.py` docstring no longer says "well-conditioned"; it says that the conditioning of the sampled matrix grows with DoF/n and that validation covers only DoF ≤ n/2. Report: "In exact arithmetic … same fits; … accuracy has to be checked rather than assumed", followed by the measured, non-uniform errors. The README states the validated range. | `trig_basis.py`; report §"Candidate range, numerical policy". |
| **P2-1** Numerical LOO rejection described as "undefined" | Renamed throughout: `n_loo_excluded_by_tolerance` (code, meta JSON, report table). The report states that the exact 1−h_ii is positive and the exact LOO finite, i.e. excluded by tolerance and not undefined, and describes the smaller effective CV pool. Evidence over all 900 realizations: the production exclusions match the exact rule, and **removing the tolerance changes no CV selection** (0/300 in each scenario). The adversarial test also asserts finite exact LOO for excluded candidates. | `highprecision_validation_summary.json` (`cv_selection_changes_if_tolerance_removed`); report diagnostics table. |
| **P2-2** Zero-return label convention affects training and ranking | Added reproducible option `run_experiment(zero_label=...)` (`down` = primary, `up`, `exclude`), affecting only the quadratic classifier's training labels. New sensitivity rows: quadratic GAIN 15.5133007% (UP) and 16.3837771% (excluded, 234 training examples), identical to the audit's values, both above Buy-and-Hold's 15.13%. The report explains that the convention acts through training, not only through the zero-return test day, and qualifies the quadratic-vs-B&H ranking ("not robust"; only Linear beats B&H in every variant). Primary policy unchanged. | `results/problem2/sensitivity.csv`; `test_zero_change_label_policy_only_changes_quadratic_training`. |
| **P2-3** VC-bound interpretation overstated | Rewritten: (4.11) bounds the *expected/population* classification error under independent sampling from a fixed distribution, with probability at least 1−η ≈ 74%. It is not a statement about realized 2005 error, it is loose (Φ ≈ 0.3–0.4), and IID/stationarity of daily returns is not established. It is used only as a qualitative argument. Similar train/test accuracies are "no visible gap in this sample"; the claim that weak signal is the only difficulty and that richer models cannot help is softened to an untested expectation. | report §(b). |
| P2-3 / cash-day SE | Labelled as a naive standard error that treats days as independent: a descriptive calculation, not a significance test (serial dependence, model-selected days). | report §(a). |
| **P2-4** Version-sensitive sklearn check; README not runnable; unpinned deps | `check_references.py` records library versions and sklearn's default `tol` (1e-6), and adds an explicit `tol=1e-12` LeaveOneOut comparison. It agrees with the closed form at every DoF (max rel. diff 4.8e-10) and with the 100-digit exact value at DoF 17–21. Its note marks DoF 17–21 at n=30 as outside the candidate range. README: the optional `[--reps 300]` bracket is removed; every command is written out in full (zsh does not word-split variables); `--isolated` is used because without it uv also exposed the HW1 virtual environment's site-packages; new `requirements-lock.txt` pins all versions; solver tolerances and precision settings are documented. All README commands were executed verbatim. | `README.md`, `requirements-lock.txt`, `results/reference_checks.json`. |
| **P2-5** Narrow wording | (a) Dec 31, 2004 close is now described as used for the last training target and not as the prior close of the first 2005 feature. (b) Least squares on ±1 labels and a perceptron are called valid alternatives; a hard-margin SVM is described as *infeasible* on overlapping classes; logistic regression is justified on its own merits. (c) The 3 pm cutoff is attributed to the assignment. (d) The December 2005 distribution is stated as an inference from the price adjustment, not verified against fund records. (e) Noise-free risk is stated as inferred from the textbook figures. | report §Data, §Methods, §Sensitivity, §(a), §Risk. |
| Optional: fitting-MSE boxplots (audit §3, not a P-finding) | Not added (training MSE is saved in `problem1_replications.csv`); the referenced Figs. 4.10–4.11 show risk and DoF only. | — |

## 2. What was intentionally withdrawn

From the active results and report: the DoF ≤ n−2 candidate range (all `range=full` rows and summaries,
`fig_S1_full_candidate_range.png|pdf`, the "Sensitivity to the candidate range" discussion and table, and the explanation of
FPE behaviour through "lucky" residual degrees of freedom). The n=30 DoF 17/21 raw-versus-orthonormal fit table was replaced
by an in-range table (n=30 DoF 7–15, n=100 DoF 21–49) checked against the exact oracle. The old files are preserved unchanged
(same timestamps, copied with `cp -p`) in `results/superseded/problem1_extended_range_INVALID/`.

## 3. Numerical changes

* **Problem 1, primary range (current vs audited `range=half` rows):** 0 of 4,500 selections changed. Summary percentiles and
  fractions agree to ≤ 1.85e-12 relative. The largest change of any per-row risk is 0.08% (rep 211, sine-squared, FPE, DoF 47:
  4.0811e18 → 4.0844e18; exact 4.0823e18). This comes from computing the QR and the basis only up to the primary range;
  both values are within 5.1e-4 of the exact value. No reported table value changed at its displayed precision.
* `raw_basis_conditioning.csv` now covers only the candidate range; `penalty_factors.csv` is unchanged (formula-only, listed to n−2).
* **Problem 2:** primary GAIN/EXPOSURE unchanged (Linear 21.0981423% / 82.7160494%; Quadratic 14.2434978% / 78.1893004%;
  Buy-and-Hold 15.1272727% / 100%); coefficients unchanged. `sensitivity.csv` gained the two zero-label rows.
* All artifacts were regenerated in the pinned, isolated environment (numpy 2.5.5, matplotlib 3.11.2, mpmath 1.4.1, gmpy2 2.3.2).
  The CSV/JSON results were byte-identical to the run made just before pinning; figure PNGs were re-rendered by matplotlib 3.11.2.

## 4. Verification performed

* `pytest tests`: **55 passed** (44 original, of which 4 were adapted to the single range; 10 adversarial; 1 zero-label).
* `validate_problem1_highprecision.py`: 900/900 realizations, 0 selection mismatches, precision re-checks unchanged.
* `check_references.py`: Problem 2 rebuild max diff 1.1e-14; OLS vs sklearn 1.1e-16; logistic vs sklearn 1.8e-9, vs SciPy BFGS 1.5e-8.
* `report/fill_tables.py` regenerated every table from the results; `report/check_numbers.py` checks every number quoted in the
  prose (and asserts the validation invariants): pass.
* PDF rebuilt (10 pages); every page rendered and inspected; all 7 embedded figures are pixel-identical to the saved PNGs
  (Problem 1: Figs. 1–2; Problem 2: the four decision-boundary plots and the supplementary cumulative-gain plot).
* Instructor inputs: SHA-256 of all 10 files equal the audit's manifest. HW1: no tracked file changed (`git status` shows only `?? hw2/`).

## 5. Changed files

Modified: `problem1_model_selection.py`, `trig_basis.py` (docstring), `problem2_trading.py`, `check_references.py`,
`README.md`, `requirements.txt`, `report/final_homework2.md`, `report/fill_tables.py`, `report/check_numbers.py`,
`report/build_pdf.py` (docstring command only), `tests/test_problem1.py`, `tests/test_problem2.py`,
`Homework2_61547048S_黃竑喆.pdf`, and regenerated outputs in `results/problem1/` (replications, summary, meta, both figures
`.png/.pdf`, `raw_basis_conditioning.csv`, `penalty_factors.csv` with identical content), `results/problem2/` (all outputs
re-written; content changed only in `sensitivity.csv`), `results/reference_checks.json`.

Added: `validate_problem1_highprecision.py`, `tests/test_problem1_adversarial.py`, `requirements-lock.txt`,
`results/problem1/highprecision_validation.csv`, `results/problem1/highprecision_validation_summary.json`,
`results/superseded/problem1_extended_range_INVALID/` (old outputs, old report source, old PDF, `README.md`),
`reviews/claude_remediation_summary.md`.

Removed from the active results folder (copies preserved in `results/superseded/…`): `results/problem1/fig_S1_full_candidate_range.png`, `.pdf`.

## 6. Remaining limitations / open items for re-review

1. The instructor's "243 × 2" 2004 matrix is still unexplained; the 241/243 convention is kept and disclosed.
2. Historical provenance of the instructor inputs cannot be proven; current hashes match the audit manifest only.
3. The noise-free risk definition and the December 2005 distribution are inferences, labelled as such.
4. Candidate-level float64 accuracy degrades at the top of the retained range (≤ 5.3% risk error at DoF 45–49, never on a
   selected model in these 900 realizations). The guarantee is empirical for these seeds, not a general bound.
5. The PDF build depends on a local Chrome installation and network KaTeX.
6. No wider-range comparison is reported. Textbook-style results above DoF n/2 would need an accuracy-controlled
   (arbitrary-precision) solver for every candidate, which is outside this remediation.
