# HW3 — Remediation of the independent primary audit

Source: `reviews/codex_primary_audit.md` (verdict: BLOCKED, no P0 findings). This note maps every audit finding and remark to its resolution. The submission still awaits an independent re-review.

## Preserved without change

These outputs are byte-identical to the audited versions: the SOM outputs (`results/problem1/*`), `results/problem2/gradient_check.json`, the training data, the LOO width curves, `mlp_restarts.csv`, and every MLP column of `summary.csv` and `fitted_curves.csv`.

The following settings are also unchanged:
- seeds and the 30 observations
- the six values of m
- k-means centers, the 26-value width grid, the SVD cut-off of 1e-10, and LOO fold isolation
- the evaluation grid
- the MLP optimizer, restart policy, and training budget

The previous RBF results now appear unchanged as the `rbf_fr_*` comparison columns.

## Findings

| Severity | Audit finding | Resolution |
| --- | --- | --- |
| P1 | The RBF conclusion depends on the post-run full-rank gate. | **Primary procedure changed to ordinary LOO** with the existing truncated-SVD solver (`regression_networks.py`: `fit_rbf` now returns `ordinary` and `full_rank` fits from the same LOO curve). The full-rank gate is kept as a labelled comparison experiment (`rbf_fr_*` columns, `rbf_fr_m*` curves). The report has a new Table 2 (width, rank, LOO MSE, and grid MSE under both conventions for all six m). Figure 2 overlays both fits with a legend. The text now states that the SVD truncates singular directions, not Gaussian units. It also notes that the unrestricted m ≥ 10 designs have rank 9 at s = 0.631, that nominal m alone does not set the effective complexity, that the gate is a non-textbook constraint, that high-m overfitting under the gate cannot be generalized, and that the unrestricted designs are ill-conditioned (retained-direction κ 1.73–2.76e9, weight norms 1.45–3.02e7). The disclosure that the gate was introduced after the first run is kept, without any claim that the chronology is verified. The README is updated to match. |
| P1 | The repository link returns 404. | The link is kept unchanged, as instructed: HW3 is not yet published, and the link resolves once it is pushed after review. To avoid unauthorized redistribution, `hw3/.gitignore` excludes `HW3.pdf`, the three textbook scans, and `data/euro_lang.csv`. The README and report explain how to obtain the CSV from Moodle and where to place it. The Problem 1 tests skip with a clear message when the CSV is absent (checked in a copy without the CSV: 22 passed, 5 skipped). |
| P2 | LOO wording said held-out points do not influence the width choice. | The text now says the held-out point is excluded from its fold's centers and weights, and that its prediction error contributes to the LOO score that selects s. |
| P2 | MLP wording claimed different local minima and proposed an unverified textbook explanation; the function-evaluation cap was not documented. | The new text says that all 40 m ≥ 10 restarts reached the iteration limit, and that the selected fits are the best observed training-loss solutions, not certified optima. Different final losses are no longer described as distinct minima. The textbook's initialization and stopping behavior are stated to be unknown, and initialization, trajectory, budget, and sample are listed as untested possible explanations. Overfitting evidence now rests on grid MSE and spikes, not on low training MSE alone. The optimizer is documented as SciPy L-BFGS-B without bounds, with maxiter 10000, maxfun 50000, gtol 1e-8, and ftol 1e-12. |
| P2 (optional) | SOM lattice units and the pairwise explanation of BMUs. | The report and code docstring now state that 1 → 0.15 map-side widths equal 3 → 0.45 lattice spacings. The sentences that explained BMU membership by pairwise distance (French, English) are replaced, and the text notes that BMUs depend on the learned prototypes and the competition across the map. Family observations are framed as based on the supplied encoding. |
| P2 (optional) | Numerical wording: gradient error, relative-error floor, softplus stability, and small range labels. | The relative error is now written with its actual denominator, max(1e-8, \|g_a\| + \|g_n\|). The largest error is described as approximately 1e-7. The text notes that ln(1+e^z) must be evaluated stably (max(z,0) + ln(1+e^{−\|z\|})), not naively. Range labels are enlarged (9.5 pt, bold, boxed) and say "clipped". The Figure 3 caption lists the four clipped ranges, and the Figure 2 caption discloses clipping. |

## Other audit remarks

| Remark | Resolution |
| --- | --- |
| Figure 3 title should say that the selected restart had the lowest observed training loss. | Retitled: "lowest observed training MSE of 10 restarts". |
| The README `$RUN` command fails in default zsh. | Replaced with a shell function, `run() { uv run … python "$@"; }`. Tested in both Bash and zsh (27 passed in each). |
| Course handouts, textbook scans, and the CSV should not be posted publicly. | Handled by `hw3/.gitignore` (verified with `git check-ignore` and `git add --dry-run hw3`). The two untracked HW2 scans (`hw2/section2_4.pdf`, `hw2/section4_4.pdf`) are outside HW3 and were left untouched. Do not stage them; stage with `git add hw3 README.md`, not `git add -A`. |
| Seed-0 chronology for the SOM is the author's account. | No claim of verified chronology is made. |
| Root README. | An HW3 entry was added: one line in the structure tree and an `## Homework 3` section before `## Course Project`. No other content changed. |

## Verification after remediation

- Ordinary-LOO and full-rank results match the audited reference values for m = 10, 15, 20, 25 to within 1e-5 relative. This is enforced by `tests/test_problem3.py::test_rbf_results_match_audited_reference`.
- 27 tests pass. New tests cover both selection conventions, the design diagnostics, and the audited references. `report/check_numbers.py` checks the report tables and every quoted number against `results/`.
- Rerunning `regression_networks.py` gives byte-identical CSV and JSON outputs.
- The PDF has 8 pages. Every page was inspected visually: no clipped equations, split tables, unreadable figures, or orphaned headings. The only hyperlink is `https://github.com/aaronhhc/Predictive_Learning/tree/main/hw3`.
- HW1, HW2, and the HW3 instructor files match their SHA-256 baseline.

## Remaining limitations

- The repository link returns 404 until HW3 is published.
- `results/problem1/prototypes.csv` contains derived averages of the encoded features. It is not the raw Moodle CSV, but whether to publish it is a judgment call.
- The PDF build needs macOS Google Chrome and the KaTeX CDN.
- The results come from one synthetic sample. The RBF conclusions depend on the selection convention and the SVD cut-off, and the MLP results depend on the optimizer, initialization, and training budget.
