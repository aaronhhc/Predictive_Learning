# Independent re-review of Homework 2

Date: 2026-11-17. Reviewer: Codex. Scope: independent verification of Claude Code's remediation of the primary audit.

## 1. Verdict and secondary-review readiness

**PASS WITH MINOR ISSUES. Ready for ChatGPT's final secondary review.**

**P1-1 is resolved by withdrawal of the unsupported extended-range experiment, restriction of the active experiment to the documented primary range, and substantially stronger numerical validation.** No material incorrect primary-model selection was found. The previously verified trading results remain unchanged and independently reproducible.

The original P2 findings have been substantively addressed. Remaining issues are minor: numerical upper bounds rounded downward in the prose, an incorrect training-count field in one sensitivity CSV row, a nearly empty final PDF page, and a validator command that reports mismatches without returning failure. These do not invalidate the submitted primary comparisons or the financial calculations. They are listed with actionable references in section 7.

This verdict applies to the fixed seeds, supplied inputs, candidate range, and disclosed conventions. It is not a general accuracy guarantee for the float64 solver or evidence of a practicable, profitable trading strategy.

Only `hw2/reviews/codex_rereview.md` was written inside the repository. The original audit, remediation summary, implementation, tests, results, figures, PDFs, instructor inputs, HW1, and unrelated files were preserved.

## 2. Status of the original findings

| Original finding | Re-review status | Substantive verification |
| --- | --- | --- |
| **P1-1: incorrect extended-range fits and selections** | **Resolved** | Active `Scenario.m_max` permits only DoF 15/49; the range is expressly a choice, not a homework mandate. Unsupported full-range rows, tables, Figure S1, and statistical explanations are withdrawn. The invalid archive is labelled and separated. Full validation rerun and independent raw-QR checks support the retained selections. |
| **P2-1: numerically excluded LOO described as mathematically undefined** | **Resolved** | Code, metadata, and report now distinguish the numerical tolerance from mathematical undefinedness. Exact positive denominators and finite LOO values are retained in validation. Across all 900 realizations, removing the tolerance changes no CV selection. Independent direct held-out refits also agree with the leverage formula in representative cases. |
| **P2-2: zero-return encoding changes training and ranking** | **Resolved scientifically; minor CSV metadata follow-up** | UP-at-zero and excluding-zero quadratic fits reproduce 15.5133007% and 16.3837771% gains. The report correctly explains the training effect and calls the quadratic/B&H ranking non-robust. The exclusion variant really uses 234 quadratic training rows, although its CSV `n_train` still says 241; see R2. |
| **P2-3: VC-bound interpretation** | **Resolved** | The report gives population-risk meaning, probability approximately 74%, independent sampling from a fixed distribution, loose confidence terms, and the lack of established IID/stationarity. It explicitly does not apply the bound to the realized 2005 error. The resulting use is qualitative, not a claimed guarantee about financial time series. |
| **P2-3: cash-day standard error** | **Resolved** | Explicitly labelled a naive independent-day calculation, descriptive rather than a significance test. Weak observed prediction and similar train/test accuracies are interpreted cautiously; no statistically established skill is claimed. |
| **P2-4: dependency/cutoff documentation and executable commands** | **Resolved** | Versions and sklearn's `tol=1e-6` versus `1e-12` are recorded. All eight README commands ran verbatim in a temporary copy with the pinned dependencies. The optional-bracket syntax is gone. |
| **P2-5: Dec 31, classifier alternatives, cutoff attribution, distribution wording** | **Resolved** | Dec 31 is correctly used for the final training target but omitted as the first test-feature prior close. Least squares on labels is accepted as an alternative; the hard-margin SVM statement uses infeasibility. The 3 pm cutoff is attributed to the assignment. The distribution explanation and noise-free textbook risk definition are explicitly inferences. |

The original audit remains a historical record of the earlier version, including its BLOCKED verdict. This re-review supersedes that verdict for the remediated active artifacts; it does not rewrite the original record.

## 3. P1-1: scope, withdrawal, and validator audit

### Active experiment and invalid archive

`problem1_model_selection.py:49`–`:56` evaluates `m=0..7` at n=30 and `m=0..24` at n=100, exactly DoF `2m+1 <= n/2`. Its command-line interface has no option that silently restores the old extended experiment. A complete default run produced only 4,500 primary rows and the two required Problem 1 figures. The metadata lists only those two figures and calls the range a conservative implementation choice.

The same distinction appears at `report/final_homework2.md:50` and in the README. The report acknowledges the textbook's wider Figure 4.10 search and the withdrawal of the inaccurate experiment. It no longer presents extended-range percentiles, selection rates, Figure S1, or the explanation that the demonstrated failures are simply lucky residual errors. Mentioning the former counterexample as a reason for withdrawal is appropriate historical disclosure, not reuse of its conclusion.

`results/superseded/problem1_extended_range_INVALID/README.md` starts with an explicit INVALID warning. The directory name, main README, and renamed old report/PDF separate the archive from supported deliverables. I compared all **13 archived historical artifacts** against the SHA-256 hashes recorded before the first audit: all matched. This is stronger evidence than the remediation summary's timestamp/copy statement. The default report builder refers to the current Markdown and explicitly named current figures, not a recursive collection of archived results. No claim about a future GitHub presentation can be guaranteed, but the current repository organization clearly identifies these files as invalid historical material.

The formula-only penalty table still lists values beyond the retained range. That is not an extended numerical experiment or a stale model-selection result. It is used to explain where the analytic penalty becomes infinite and is clearly outside the active search.

### Does the validator independently fit the prescribed space?

**Yes, with appropriate qualifications about finite precision and shared definitions.** I inspected `validate_problem1_highprecision.py` rather than treating its output as an oracle merely because it is called independent.

| Component | Validator behavior | Assessment |
| --- | --- | --- |
| Raw basis | `raw_rows`, lines 53–66, evaluates sin/cos at exact float-valued input locations using a multiprecision angle-addition recurrence | Correct prescribed `sin(i*x), cos(i*x)` space, with no frequency rescaling or rank truncation. The simultaneous recurrence uses the previous sine and cosine correctly. |
| Fitting | `oracle`, lines 81–128, forms the **sample** Gram matrix, independently Cholesky-factorizes it, and solves triangular systems in mpmath | Does not use the production population-orthonormal basis, Chebyshev interpolation, or float64 QR fit. The leading-block construction is mathematically valid. Normal equations require sufficient precision, which was checked against a separate QR calculation. |
| Training loss and leverage | Residual MSE and `h_ii` from the multiprecision sampled design | Correct for full-column-rank least squares. The LOO identity is shared mathematical theory, not independent evidence by itself; I additionally tested actual held-out refits. |
| Selection | `selections`, lines 131–140, independently encodes FPE/GCV/VC and LOO minima | It shares the intended formulas, candidate definition, tie ordering, and tolerance constant with production, but does not import the production selector. Those definitions were independently compared with the original specification in the first audit. |
| Production imports | `production_fits` and `counterexample` import production code | These are the **object under comparison**, not the source of the raw-basis oracle's predictions. Their use does not make the oracle circular. |
| Data | Reconstructs the documented seed streams and float64 data | Appropriate for comparing the same experiment. Sharing the defined samples is necessary; it is not fitting independence. |
| Precision | 80/160 decimal digits, with 120 additional digits for 24 tail realizations | Adequate for the measured validation, supported by direct 200/330-digit QR checks. This is empirical numerical evidence, not symbolic exact arithmetic. |
| Test information | Only the separately named `oracle` minimizes test risk | FPE/GCV/VC use training loss; CV uses training leave-one-out errors. Test risk is computed for evaluation and the isolated oracle reference. It does not enter the four evaluated methods' criteria or selections. |

The Cholesky/normal-equation approach could itself fail at insufficient precision. Increasing its precision alone would not exclude a shared formula error. The separate QR calculations below, direct trigonometric evaluation, and explicit leave-one-out refits address those risks. Conversely, the source does not import production fitting or selection routines into the mathematical oracle.

Two small validator limitations should be understood:

- The precision-check helper `rel` converts quantities to float64 before comparing them (`:154`–`:156`, `:192`). A recorded zero means unchanged at the reported float64 precision, not equality of all 80–280 decimal digits. That is sufficient for the present float64 comparison, but should not be described as a formal exactness certificate.
- The standalone validator writes/prints mismatch counts but does not fail its process when a count is nonzero. I confirmed this with a deliberately corrupted **temporary copy** of one saved selection; see R4. The report checker separately asserts zero mismatches, and all actual validation counts here were zero.

### Full rerun and the 4,500-selection claim

I reran the complete validator with all 900 realizations and its precision checks into `/private/tmp/`, then ran the README version in a copied workspace. All saved validation fields reproduced exactly except elapsed-time fields. Specifically:

| Scenario | Realizations | Candidate fits | Selection mismatches, each of FPE/GCV/VC/CV/oracle | LOO exclusions | CV changes without tolerance |
| --- | ---: | ---: | --- | ---: | ---: |
| Noise n=30 | 300 | 2,400 | 0 / 0 / 0 / 0 / 0 | 20 | 0 |
| Sine-squared n=100 | 300 | 7,500 | 0 / 0 / 0 / 0 / 0 | 1,451 | 0 |
| Noise n=100 | 300 | 7,500 | 0 / 0 / 0 / 0 / 0 | 1,415 | 0 |

Thus “4,500 matching selections” means **3,600 selections by the four actual methods plus 900 diagnostic oracle choices**. It is not 4,500 independent realizations or 4,500 actual-method choices. There are 17,400 retained candidate fits. The distinction is correctly recoverable from the artifacts and is made explicit here.

The reported maxima also reproduced:

| Scenario | Maximum actual-method selected-risk relative error | Maximum candidate-risk relative error | Maximum selected training-MSE relative error |
| --- | ---: | ---: | ---: |
| Noise n=30 | 7.8244131e-11 | 2.9402538e-8 | 8.9380898e-12 |
| Sine-squared n=100 | **5.026105869e-4** | **0.05342767388** | 6.0555791e-6 |
| Noise n=100 | 4.2925525e-9 | 0.01255801470 | 8.2043939e-10 |

The selected maximum is approximately **0.05026%**, not a uniform bound on all predictions. The largest candidate training-MSE error is `0.0009870101791`, approximately 0.0987%. The report now clearly denies uniform candidate accuracy and limits its numerical conclusions to the checked seeds and range. R1 concerns the small downward rounding of two stated upper bounds, not a return of the original uniform-accuracy claim.

## 4. Independent computations beyond the supplied validator/tests

### Raw-basis QR, selected tails, and unselected difficult candidates

I wrote a separate diagnostic outside the repository. It imports **no project modules**, evaluates `mp.sin(i*x)` and `mp.cos(i*x)` directly rather than using the validator's recurrence, fits by multiprecision Householder QR rather than normal equations/Cholesky, and independently reconstructs every candidate's training MSE, leverage, test risk, and selection criteria.

It checks 17 realizations: reps 42, 137, and 299 in each scenario; the six named primary adversarial cases; and the two original extended-range counterexamples. This independently checks **85 primary choices**, including oracle references, against both saved production selections and validator evidence. All agree. It does not independently QR-fit all 900 realizations; the global claim additionally relies on the inspected and fully rerun validator.

| Case | Independent result | Saved result / implication |
| --- | --- | --- |
| Sine-squared rep 211, FPE DoF 47 | Clean risk **4.082334914366619e18** | Saved **4.084386739113953e18**; relative error **0.000502610586925**, confirming the claimed maximum selected error. Selection remains correct. |
| Sine-squared rep 12, FPE DoF 43 | Clean risk **12.6672769194653** | Agrees near the primary upper percentile; the large tail is not solely a numerical artifact. |
| Noise n=30 rep 145, FPE DoF 15 | Clean risk **4,210,726.0210835** | Saved **4,210,726.0210299**; relative discrepancy approximately 1.27e-11. |
| Noise n=100 rep 225, FPE DoF 21 | Clean risk **64,169.4143378972** | Saved **64,169.4143365219**; relative discrepancy approximately 2.14e-11. |

For the worst unselected-candidate realization, sine-squared rep 178, I independently compared raw QR predictions with a float64 basis/QR calculation that did not call the production fitting routine:

| DoF | Raw-basis QR risk | Float64 risk | Relative discrepancy |
| --- | ---: | ---: | ---: |
| 45 | 2.440976570510e19 | 2.454135044628e19 | 0.53907% |
| 47 | 9.312994028099e19 | 8.815422420305e19 | **5.34277%** |
| 49 | 2.605724929727e22 | 2.486480853156e22 | 4.57623% |

All four actual methods select **DoF 7** in that realization. These errors therefore do not alter its selected model. They do demonstrate why population orthonormality is not a uniform finite-sample conditioning guarantee. The mathematical model space is correct; the numerical approximation has a measurable, nonuniform error.

### LOO independently refitted

To avoid relying entirely on the shared hat-matrix identity, I explicitly removed each training observation and refitted raw trigonometric columns with 150-digit QR:

| Case | Direct leave-one-out MSE | Independent QR hat-identity MSE |
| --- | ---: | ---: |
| Noise n=30 rep 82, DoF 15 | 533.8790803300772 | 533.8790803300772 |
| Sine-squared n=100 rep 12, DoF 7 | 0.043258984986126195 | 0.043258984986126195 |

The full validation's unchanged no-tolerance selections, positive exact denominators, and matched exclusion counts support the revised scientific statement: the tolerance shrinks the computational CV pool but does not change any CV choice **in these 900 realizations**.

### Original extended-range counterexamples reconfirmed

I repeated both raw-basis calculations at **330 digits**, with all candidates through DoF 97 and separately computed criterion minima:

| Case | Withdrawn float64 FPE DoF | Independent exact-space FPE DoF | Raw training MSE at withdrawn choice | Raw risk at withdrawn choice |
| --- | ---: | ---: | ---: | ---: |
| Sine-squared n=100, rep 224 | 97 | **11** | **0.001460441577592** | **7.248991210389406e61** |
| Noise n=100, rep 105 | 95 | **1** | **0.04768060167046** | **8.685265571231450e57** |

These reconfirm the original findings and the new adversarial tests. The float64 counterexamples are preserved as evidence of failure, not presented as valid supported results. In the retained range the same two realizations select the correct FPE DoF 11 and 1. All ten adversarial tests passed in the full suite.

## 5. Regression checks on results and original materials

### Problem 1

- All **4,500** current selected DoF values match the prior audited `range=half` rows, including the diagnostic oracle.
- Primary summary percentiles/fractions changed by at most **1.8538448e-12 relative**. Fresh independent percentile reconstruction from all current rows gives **zero difference** from the saved percentiles.
- The largest per-row risk change from the older float64 run is **0.0800861%**, in sine-squared rep 211. It results from the shorter basis/QR computation; the new and old approximations straddle the independent raw risk. This is compatible with the measured selected-risk discrepancy and does not change the displayed summaries or selections.
- A complete current production rerun reproduces every active Problem 1 production CSV byte-for-byte. The validation files separately reproduce all nontiming fields.
- Default execution generates only the two current Problem 1 figures. No active `range=full` rows or Figure S1 are restored.

Representative current median clean risks, independently reconstructed:

| Scenario | FPE | GCV | VC | LOO |
| --- | ---: | ---: | ---: | ---: |
| Noise n=30 | 0.04105481135 | 0.03097852301 | 0.01607849324 | 0.03151588994 |
| Sine-squared n=100 | 0.005370387570 | 0.004845728443 | 0.004971120496 | 0.004955235845 |
| Noise n=100 | 0.009578043777 | 0.008859121833 | 0.004748052121 | 0.008972272326 |

The claimed qualitative primary conclusions continue to follow: conservative VC selection is effective on noise, GCV has the slightly lowest sine-squared median, and VC has a smaller upper tail. This is an empirical comparison, not a claim of universal superiority or statistical significance.

### Problem 2

I reran the prior audit's independent CSV/date parsing, ratio-change construction, LAPACK QR OLS, and SciPy optimization of the unpenalized logistic likelihood. It does not import the project's preprocessing, fitting, or simulation routines.

| Strategy / convention | Independently confirmed gain | Exposure | Invested / cash intervals |
| --- | ---: | ---: | ---: |
| Linear, primary | **21.0981422995%** | **82.7160493827%** | 201 / 42 |
| Quadratic, primary | **14.2434977574%** | **78.1893004115%** | 190 / 53 |
| Buy-and-Hold, primary | **15.1272727273%** | **100%** | 243 / 0 |
| Quadratic, training zero returns labelled UP | **15.5133006872%** | **85.1851851852%** | 207 / 36 |
| Quadratic, training zero returns excluded | **16.3837770671%** | **82.7160493827%** | 201 / 42 |

The primary datasets, labels, coefficients, positions, cumulative wealth, performance CSV, and summary JSON are **byte-identical to their first-audit versions**. Independent arrays agree within `1.12e-14` percentage points. OLS coefficients remain approximately `[0.06002321534, 0.08843412831, -0.003327689961]`; independently optimized logistic coefficients agree within approximately `4.3e-9`, with mean NLL `0.6832686165654`. All saved cumulative-wealth rows and primary positions match the independent calculation.

The sensitivity ranking qualification is scientifically appropriate. Adjusted Close and zero-label variants are refitted on their respective 2004 training responses, never on 2005 outcomes. All primary models use the same 243 return intervals for fair comparison with Buy-and-Hold. The report does not interpret these gains as executable after-close trading profits or as evidence of established forecasting skill.

The sample convention is unchanged and accurately disclosed: 243/245 common price dates yield **241 training / 243 testing examples** after within-year differencing and lagging. There are seven zero training targets and four zero test targets. The instructor's stated 243-row 2004 preprocessing matrix remains unavailable and unexplained; the report does not pretend this has been resolved. No 2005 target enters training.

### Preservation

- All **ten instructor inputs**—four PDFs and six original CSVs—match the SHA-256 manifest from the first audit.
- All **2,650 existing HW1 files** in the first audit's snapshot retain their hashes, including ignored environment/support files.
- All **160 tracked repository files**, including the 58 tracked HW1 files and unrelated project files, match the bytes of their HEAD Git blobs by SHA-256.
- A fresh beginning-of-re-review snapshot covers all non-Git repository files. No existing file changed during this re-review. The original audit and remediation summary were preserved.

This proves preservation relative to the available audit/Git baselines. It still does not authenticate the instructor inputs' history before the first audit, because HW2 remains untracked and no earlier trusted original-input manifest was supplied. That limitation is disclosed and is not evidence of an alteration.

## 6. Tests, README, report, and PDF

### Reproducibility

The complete suite passed: **55 tests**, including all ten adversarial tests and the zero-label test. It passed both in the temporary audit environment and via the exact README command in a copied workspace (15.48 seconds in that isolated run). The full high-precision validator also completed successfully; its saved nontiming evidence reproduced exactly.

I copied HW2 to `/private/tmp/hw2_rereview/readme_mirror/` and ran **all eight command lines in the README verbatim**, using the pinned requirements. `UV_OFFLINE=true` selected cached packages; bytecode and Matplotlib caches were redirected outside the repository. Every command exited zero:

1. Problem 1 generation.
2. Complete high-precision validation, including extra-precision checks and withdrawn counterexamples.
3. Problem 2 generation and sensitivities.
4. Full pytest suite.
5. Reference checks, including sklearn default and tighter tolerances.
6. Table generation.
7. Quoted-number/invariant checking.
8. Chrome/KaTeX PDF generation.

The temporary regenerated Markdown is byte-identical to the current source. The rebuilt PDF has ten pages, and **every page's rendered pixels and extracted text match the current submission PDF** at the inspected resolution. Thus the previously unexecuted clean-build limitation was tested successfully in the present macOS environment. It still requires local Chrome and accessible/cached KaTeX resources on another machine.

Package versions are documented and match the lock file: Python 3.13.14, NumPy 2.5.5, mpmath 1.4.1, gmpy2 2.3.2, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, pytest 9.2.0, Markdown 3.11.3. The sklearn comparison is now correctly identified as a configurable singular-value cutoff effect, and includes `tol=1e-12`; it is not presented as an inherent library disagreement.

### Report and ten-page visual audit

All ten submitted pages were rendered and visually inspected. All seven embedded figures have decoded RGB pixels identical to the corresponding current PNGs. All four required decision-boundary plots remain present on page 7, with the same fitted boundaries, labels, training/test data, and axes `[-2,+2]` percentage points. The one excluded out-of-window training point remains disclosed.

| Pages | Inspection result |
| --- | --- |
| 1–2 | Basis, criteria, inferred clean-risk definition, own-choice candidate range, numerical caveats, and revised conditioning table are present. No clipped equation or table. |
| 3–4 | Revised LOO diagnostics, Figures 1–2, and primary numerical table are complete and readable. No split table or stale Figure S1. |
| 5–6 | Primary discussion, data conventions, 241/243 discrepancy, and both model methods are complete. The December boundary statement and treatment of zero labels are corrected. |
| 7 | All four required decision-boundary plots and trading formula/endpoints are present and readable. |
| 8 | Primary performance, cumulative gain, and extended **Problem 2 convention** sensitivities agree with current results. Distribution wording is explicitly inferential. This is not the withdrawn Problem 1 sensitivity analysis. |
| 9–10 | Trading/VC discussion has the corrected scientific qualifications. No content is missing, but the last paragraph spills a few lines onto an almost empty page 10; R3. |

The active Markdown/PDF contain no supported extended-range Problem 1 conclusions or tables. The old counterexample appears only as an explicit withdrawal explanation. No clipped content, missing figure, broken equation, or split table was found. The trailing tenth page is a layout defect of low severity, not lost content.

## 7. Remaining minor findings

No new P0 or P1 finding was established. The following are **P2** issues and do not block final secondary review.

### R1 — Upper bounds should not round below their measured maxima

**References:** `hw2/report/final_homework2.md:73`; `hw2/report/check_numbers.py:51`–`:55`; PDF pages 2–3; `hw2/results/problem1/highprecision_validation_summary.json`.

The report says every selected risk is “within” `5e-4` and unselected risks are off “by up to 5%.” Actual maxima are **5.026105869e-4** and **5.342767388%**, independently confirmed. These are small rounding discrepancies, not incorrect model choices. Write “approximately” or use conservative upper bounds such as **5.1e-4** and **5.4%**. Update the quoted-number checker, which currently accepts a larger measured value while requiring the smaller prose bound.

### R2 — Zero-exclusion sensitivity CSV reports the base rather than fitted training count

**References:** `hw2/problem2_trading.py:407`–`:410`; `hw2/results/problem2/sensitivity.csv:15`.

For the quadratic excluded-zero variant, `n_train` is **241**, obtained from `len(r['train'].Y)`, although only **234** rows are supplied to the quadratic fit. The report's prose and gain are correct. Record the strategy-specific fitted sample count, or explicitly rename the existing field as the base dataset count and add a quadratic-fit count. This would make the machine-readable sensitivity evidence agree with the actual fitting convention.

### R3 — Nearly empty final PDF page

**References:** `hw2/report/final_homework2.md:255`–`:257`; `hw2/report/build_pdf.py:24`–`:38`; submission PDF page 10.

Only the end of the reproducibility paragraph occupies page 10. Keep that paragraph together or rebalance the last two pages. No content is clipped or absent, and no instructor page-count requirement was established; this is presentation polish.

### R4 — Validator exit status is not a validation gate

**References:** `hw2/validate_problem1_highprecision.py:254`–`:275`.

The CLI records mismatches but returns success regardless. In an isolated copied-input probe, I changed one saved FPE selection to an incorrect m; the validator reported `fpe: 1` mismatch and still exited **0**. This does not affect the zero-mismatch actual results, and the report checker separately asserts invariants. For future reproducibility, either return nonzero when required invariants fail or clearly label this CLI as a diagnostic generator whose JSON must be checked. Preserve diagnostic output on failure.

## 8. Acceptable limitations and final handoff

The following limitations are acceptable for this submission because they are explicitly disclosed and do not invalidate its stated results:

- The conservative range is an implementation choice; no reliable broader-range comparison is claimed.
- Numerical accuracy is nonuniform. Selected primary risks have measured error at most approximately 0.0503% for these seeds; some unselected candidates have approximately 5.34% error. All checked primary selections remain unchanged, and no accuracy claim is extended to arbitrary future samples.
- The high-precision validation is finite-precision computation with independent corroboration, not symbolic proof. The reviewer independently QR-checked 17 realizations, not all 900.
- The instructor's preprocessed 243-row 2004 matrix and pre-first-audit source provenance remain unavailable. Current supplied-data behavior and preservation are verified.
- The textbook's noise-free risk interpretation and the December distribution explanation remain explicitly labelled inferences.
- VC theory is used conditionally/qualitatively; IID and stationarity are not established for these daily financial observations. The naive standard error is not robust significance evidence.
- The assignment's same-close trading abstraction is not a real executable after-close strategy. No dependable profitability, causal effect, or statistically established forecasting skill is claimed.
- PDF generation remains platform/resource-dependent, although the documented build succeeded and reproduced the current PDF in this re-review.

**Submission-blocking limitations: none found in the remediated primary analysis.** Secondary review should use the active report and results, read the original audit as history, and consider R1–R4 as small follow-ups rather than reopening the withdrawn experiment as a valid result.

Temporary supporting evidence is under `/private/tmp/hw2_rereview/`: `qr_independent.py`/`.json`, `explicit_loo.py`/`.txt`, `candidate_errors.txt`, `aggregate_checks.txt`, `validator/`, the production rerun directories, `readme_results.json`, per-command logs, ten page renders, and the isolated README mirror/mismatch probe. These files were deliberately not added to the repository. The key seeds, cases, algorithms, outcomes, and limitations are recorded in this report so its conclusions do not depend on retaining temporary files.

**Final handoff: PASS WITH MINOR ISSUES; ready for ChatGPT's final secondary review.**
