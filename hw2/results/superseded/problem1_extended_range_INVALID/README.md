# SUPERSEDED — contains numerically INVALID results. Do not use.

These files are the Problem 1 outputs, report source, and PDF of the version reviewed in `reviews/codex_primary_audit.md`,
kept unchanged for traceability.

* Rows with `range = full` in `problem1_replications.csv` / `problem1_summary.csv`, the `full` entries of
  `problem1_meta.json`, `fig_S1_full_candidate_range.*`, and the "Sensitivity to the candidate range" part of
  `final_homework2_previous_version.md` / `Homework2_previous_version_with_invalid_extended_range.pdf` are **invalid**.
  At DoF close to n the double-precision fits are wrong. For example:
  * sine-squared n=100, rep 224: FPE selected DoF 97 (exact arithmetic: DoF 11);
  * noise n=100, rep 105: FPE selected DoF 95 (exact arithmetic: DoF 1).
  See `results/problem1/highprecision_validation_summary.json` and `tests/test_problem1_adversarial.py`.
* Rows with `range = half` correspond to the current results. The current code reproduces them with identical selections.
  Risks agree to within 0.08% relative (summary statistics agree to 2e-12), and every selection was confirmed with
  arbitrary-precision arithmetic.
* `raw_basis_conditioning.csv` and `penalty_factors.csv` here were computed up to DoF n-2. Penalty factors are pure
  formulas; the conditioning table only concerns the raw columns.

The current, supported results are in `results/problem1/`.
