# NTNU Predictive Learning Homework 3 — Independent primary audit

**Verdict — BLOCKED for final submission readiness.** The assignment's core methods and numerical results reproduce. Two issues remain before final secondary sign-off. The RBF discussion needs to show that its main overfitting result depends on the post-run rank restriction. The sole repository link in the PDF points to an unpublished directory. The instructor handout does not require GitHub, so the delivery issue can also be resolved through the authorized course submission channel.

**Scope.** I visually inspected the one-page handout, all ten scanned textbook pages, and all eight submission pages. I reconstructed the SOM, classification gradients, RBF width search, and MLP training in scratch scripts outside the repository. I also replayed the submitted programs in a separate scratch copy. I made no implementation fixes.

## Requirement-by-requirement compliance

| Source | Requirement or procedure | Audit result |
| --- | --- | --- |
| HW3 p. 1, Problem 1 | Cluster the 17 languages using the supplied encoding of ten body-part words. Show and discuss a 4×4 map. | **Met.** The 270×17 feature table is correctly transposed and every label is accounted for. The map, table, and discussion reproduce. |
| Section 6.7, pp. 257–260 | Standard batch SOM with Euclidean feature distance, neighborhood sizes 1 to 0.15, and 70 iterations. | **Met under the stated map-side convention.** The excerpt leaves neighborhood units open. The two plausible distance units produce materially different maps. |
| HW3 p. 1, Problem 2 | Derive classification MLP weight updates with the log-likelihood loss. | **Met.** The PDF derives the signs and all weight and bias terms by the chain rule. The binary and optional softmax results pass independent finite differences. |
| HW3 p. 1, Problem 3(a) and 3(b) | Fit RBF and MLP regressors, each with 2, 5, 10, 15, 20, and 25 hidden units, in the Example 6.3 setup. | **Met.** The handout cites Example 6.3 for both parts and explicitly requests an MLP in (b). Example 6.3 refers to Example 6.1 for the synthetic data and training size. Example 6.1 supplies the MLP procedure. |
| Example 6.1, pp. 228–229 | Use 30 inputs drawn uniformly from [0,1], with targets sin²(2πx) plus Gaussian noise of SD 0.1. Compare MLP fits trained to minimize training MSE using backpropagation. | **Met with documented optimizer choice.** Both families use the same reproducible sample. The MLP uses backpropagation gradients and L-BFGS-B. All 40 larger-model runs hit the iteration cap. Their status is disclosed in the results. |
| Example 6.3, pp. 237–238 | RBF centers from inputs, width chosen by internal CV, linear output fitted by least squares. Use the number of units as the user-defined complexity parameter. | **Procedure met, interpretation needs correction.** The center/weight separation and fold isolation hold. The full-rank gate is a consequential additional constraint on effective complexity. |
| Submission and runnable evidence | Verify all figures, tables, name, ID, and repository destination. | **Local evidence verified.** All plots and reported headline numbers reproduce. The PDF contains the correct name and ID and a clickable link. The linked GitHub directory returned 404. |

The scans show a different textbook SOM data set with 18 languages, including Flemish, and number words. Figure 6.23 is a qualitative reference for this homework. Example 6.3 calls for internal cross-validation. The five-fold choice appears in the adjacent classification Example 6.4. LOO is reasonable here because five-fold CV would leave only 24 training cases per fold, fewer than the 25 requested centers.

The map coordinate units, kernel and decay details, seeds, LOO design, width grid, rank cutoff, tanh parameterization, standardized input, L-BFGS-B, and restart policy are implementation choices. Quantization and nearest-neighbor diagnostics, the U-matrix, the 50-seed analysis, softmax and numerical gradient checks, grid MSE, and package pins are supplementary. I found no requirements in HW3 p. 1 for an exact textbook figure, a submission page limit, a particular solver tolerance, or a public repository.

## Problem 1 — Batch SOM

I parsed the CSV independently, checked its 17 unique column headers and all 270 feature rows, and transposed it. All entries are 0 or 1. Among the 170 word blocks of length 27, 149 have three ones and 21 have two. The English column, decoded using the alphabet order in Fig. 6.22, agrees with the first three letters of all ten requested words. The other languages' encoded columns were used under their original headers. The CSV has no original spelling strings for independently verifying transliterations. There are 17 distinct feature vectors.

I used Euclidean distances to assign every BMU from the current prototypes, then recomputed each of the 16 prototypes as a single Gaussian-weighted average over all 17 observations. This is a batch update. The implementation's squared Euclidean argmin is equivalent and the reported quantization error uses unsquared distances. Seed 0 samples 16 distinct input vectors, then uses row-major tie-breaking. The geometric decay uses exactly 70 widths from 1 to 0.15, inclusive. The final BMUs are evaluated again after the last prototype update. Every CSV assignment, prototype distance, nearest-language distance and tie, and all 16 stored prototype vectors matched at their saved precision. The final quantization error is **1.8778207271** with **nine occupied units**. Assignments last changed after 49 updates.

| Unit | Independently verified languages |
| --- | --- |
| (0,0) | Finnish, Estonian |
| (0,1) | Hungarian |
| (0,2) | Polish |
| (0,3) | Czech, Slovakian, Croatian |
| (2,0) | French |
| (2,3) | German |
| (3,0) | Portuguese, Spanish, Italian |
| (3,2) | English |
| (3,3) | Norwegian, Swedish, Danish, Dutch |

**Map units.** With three unit spacings per side, scaling the grid to the unit square makes the Gaussian widths equivalent to 3→0.45 in unit-spacing coordinates. The weight for an immediate horizontal or vertical neighbor therefore goes from 0.946 to 0.0847. With the same numeric widths and ordinary integer coordinates it goes from 0.607 to about 2.23×10⁻¹⁰. Changing only this convention with seed 0 produced 12 occupied units and QE 1.08289. Finnish and Estonian were then assigned to separate cells, as were Norwegian and Danish. The smaller QE accompanies more occupied units and is an insufficient basis for choosing a map that represents neighborhoods well. Section 6.7 specifies the endpoint numbers but provides neither the Gaussian distance units nor an implementation that resolves them. The disclosed map-side convention is acceptable on the supplied specification. It is materially different from running 1→0.15 **in lattice spacings**, so exact equivalence to the textbook implementation cannot be claimed.

**Seed and interpretation.** The production path uses seed 0 directly, with names and known families absent from the update and selection logic. No seed search feeds the main map. Seed 0 ranks 10th of 51 by QE, and independent runs at seeds 1–50 confirmed QE min/median/max 1.67372/1.99311/2.21615. Finnish–Estonian, Czech–Slovakian, and Portuguese–Spanish co-locate 50/50 times. The Portuguese–Spanish cell also contains Italian in 48/50 runs. Norwegian–Danish co-locate 47/50, Croatian with either Czech or Slovakian 21/50, and Dutch with each Scandinavian member 28–35/50. Hungarian and Finnish co-locate 17/50 and instead occupy immediate neighboring cells 21/50. The code and sensitivity results support a fixed seed independent of labels. The chronology of choosing seed 0 before seeing any maps is the author's account and has no pre-run versioned baseline.

The family labels and reported adjacencies are supported. Finnish and Estonian are Finnic within Uralic, with Hungarian a more distant Uralic member. Dutch, German, and English belong to West Germanic, and the Scandinavian trio is North Germanic. Croatian is South Slavic, while Czech, Slovakian, and Polish are West Slavic. The map's sharing and adjacency do not imply that these subgroups are genealogically interchangeable. Hungarian has the largest nearest-neighbor distance, 6.63325, with the four reported ties. The input-space pairwise min/median/max are 1.41421/6.55744/7.41620. The German–Dutch and German–Swedish distances are 5.56776 and 4.69042. English is closest to Norwegian and then Danish, at 4.69042 and 5.09902. The report's use of a distance threshold to explain separate BMUs overstates what these distances establish. BMUs depend on learned prototypes and competition across the full map. [University of Vienna Uralic studies course materials](https://copius.univie.ac.at/intro/slides_families.pdf) · [Language-family overview hosted by MIT](https://dsg.csail.mit.edu/6.S079-2022/lectures/6.S079_Lec14.pdf)

## Problem 2 — Backpropagation

For one sample, let a = Wx + b, h = g(a), z = vᵀh + bₒ and p = sigmoid(z). The Bernoulli likelihood is pʸ(1 − p)¹⁻ʸ. Taking its negative log and differentiating gives dℓ/dp = (p − y)/[p(1 − p)]. Multiplying by dp/dz = p(1 − p) gives output error δₒ = p − y. Since dz/dh = v, the hidden error is δₕ = g′(a) ⊙ vδₒ. The four per-sample gradients are δₕxᵀ, δₕ, hδₒ, and δₒ for W, b, v, and bₒ.

For row-oriented X of shape n×d, the hidden activation H and stacked hidden errors Δ are n×m, and dₒ is n×1. Mean loss gradients are ΔᵀX/n (m×d), Δᵀ1/n (m×1), Hᵀdₒ/n (m×1), and 1ᵀdₒ/n (scalar). The sum-loss gradients are n times as large. All updates subtract the gradient times the step size, using the parameters from the same forward pass. In the softmax case, ℓ = log Σ exp(zⱼ) − tᵀz for Σtⱼ = 1, so δₒ = p − t. With output weights V of shape K×m, δₕ = g′(a) ⊙ Vᵀδₒ, and the per-sample output weight gradient is δₒhᵀ of shape K×m. For two logits the first class probability is sigmoid(z₁ − z₂). The PDF presents these derivations across pp. 3–4, including the online sign and the optional squared-loss comparison.

I evaluated a separately written scalar objective at θ±10⁻⁶eⱼ, checked every parameter, and compared the independent analytic gradient against the production gradient. The denominator floor used in code was immaterial to these cases.

| Loss / hidden activation | Parameters | Maximum relative difference | Maximum absolute difference |
| --- | ---: | ---: | ---: |
| Binary NLL / logistic | 21 | 2.7995×10⁻⁸ | 1.052×10⁻¹⁰ |
| Binary NLL / tanh | 21 | 1.0382×10⁻⁷ | 8.230×10⁻¹¹ |
| Three-class softmax NLL / logistic | 31 | 3.6221×10⁻⁸ | 1.502×10⁻¹⁰ |
| Linear MSE / tanh | 21 | 1.9809×10⁻⁸ | 2.207×10⁻¹⁰ |
| Additional four-class softmax NLL / tanh | 39 | 6.668×10⁻⁸ | 1.755×10⁻¹⁰ |

## Problem 3 — Shared data and independently recomputed results

Regenerating the uniform draw and subsequent Gaussian draw from PCG64 seed 0 matched every published sample coordinate and target within 4.99×10⁻¹¹. The realized noise SD is 0.09365, consistent with the generating SD of 0.1. The four largest input gaps agree with the PDF. All fits receive the same full-precision 30 input/target pairs. The regression curves were independently evaluated at all training inputs and on the published 1001-point grid. The sampled target and all 12 output columns agree with the saved precision. The summary CSV and JSON agree.

| m | RBF width | RBF LOO MSE | RBF train MSE | RBF grid MSE | MLP train MSE | MLP grid MSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.199526 | 0.0589704 | 0.0465789 | 0.0515694 | 0.0476908 | 0.0914933 |
| 5 | 0.251189 | 0.0206044 | 0.0125832 | 0.0257108 | 0.00257412 | **0.0182944** |
| 10 | 0.0794328 | 0.00812139 | 0.00334367 | **0.00872619** | 0.000924829 | 0.574312 |
| 15 | 0.0794328 | 0.0133723 | 0.00263428 | 0.0239627 | 0.000551114 | 0.711608 |
| 20 | 0.0199526 | 0.0197301 | 0.00131290 | 0.0465153 | 0.000546829 | 1.90460 |
| 25 | 0.00794328 | 0.921036 | 0.000652928 | 0.638480 | 0.000533588 | 1.57257 |

### RBF — Width selection and conditioning

The design uses an intercept and one Gaussian per center, exp[−(x − cⱼ)²/(2s²)], with s as the common standard-deviation parameter in the input's units. I reconstructed all 156 width scores with independently assembled design matrices and SciPy's explicit SVD, using the same ten-start scikit-learn k-means to control center initialization. For every m and left-out observation, k-means saw only the other 29 inputs. Its centers were reused across widths within that fold because centers do not depend on s. Each width had separately fit output coefficients using only the 29 responses. The held-out pairs contribute prediction errors, which are then aggregated to choose s. The final fit recomputes the centers and coefficients on all 30 points. All fold minimum ranks and admissibility flags matched. The maximum relative difference in the rounded width-curve scores was 4.18×10⁻⁶.

The current code chooses widths using only these fold scores and ranks. The noise-free grid is evaluated outside fitting and does not feed either selection path. The code also records the unrestricted LOO winner. The report says the rank filter was added based on the rank diagnostic alone. With no versioned first run or contemporaneous decision log, the historical claim that the grid did not influence the revision remains unverified. There is no evidence in the available execution path that it did.

At rcond = 10⁻¹⁰, the first-run result is reproducible. The same 0.630957 width wins by ordinary LOO for each m ≥ 10. Every fold and each final design has numerical rank 9 at that width. The full-rank selection leaves m = 2 and 5 unchanged. For the remaining widths, the contrasts are substantial.

| m | Unrestricted LOO MSE | Unrestricted train MSE | Unrestricted grid MSE | Full-rank LOO MSE | Full-rank grid MSE | Selected full-rank design κ₂, final / worst fold |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.00796181 | 0.00438570 | 0.00620915 | 0.00812139 | 0.00872619 | 111 / 151 |
| 15 | 0.00796159 | 0.00438566 | 0.00620927 | 0.0133723 | 0.0239627 | 9,478 / 11,429 |
| 20 | 0.00796140 | 0.00438561 | 0.00620952 | 0.0197301 | 0.0465153 | 75.9 / 293 |
| 25 | 0.00796131 | 0.00438559 | 0.00620967 | 0.921036 | 0.638480 | 219 / 1,600 |

Truncated SVD discards small-singular-value directions, which are linear combinations of columns. The nine retained directions can still use all m Gaussians. The cutoff is a defensible, explicit numerical convention for a nearly collinear design and provides a deterministic truncated minimum-norm fit. It is considerably larger than the roughly 6.44×10⁻¹⁵ dimension-scaled floating-point threshold for the folds. The cutoff is neither a textbook stipulation nor evidence of exact algebraic rank. At width 0.631, raw final condition estimates are about 5×10¹³ for m = 10 and at least 10¹⁷ for m ≥ 15, where the smallest singular values are at double-precision resolution. Even the retained directions give condition estimates around 1.7×10⁹–2.8×10⁹ in the final fits and coefficient norms about 1.45×10⁷–3.02×10⁷. The predictive advantage is repeatable on this sample and grid. It gives no assurance that the individual coefficients are stable.

Requiring full numerical rank in all folds is an optional way to enforce m+1 retained directions throughout LOO. It is unnecessary for obtaining a reproducible predictor by truncated least squares. It adds an explicit complexity constraint by excluding wide, effectively lower-dimensional fits and pushes the high-m search toward narrower bases. The largest allowable widths for m = 2, 5, 10, 15, 20, 25 are 1, 1, 0.316, 0.158, 0.100, and 0.0631. The restriction disqualifies the better-scoring candidates shown above. Rank alone also gives weak protection against poor predictions. At m = 25, s = 0.0501 passes every fold with worst-fold κ₂ ≈ 8.85×10⁷ and LOO MSE ≈ 930.7. It predicts about 136.6 at a held-out input with observed y ≈ 0.766. The selected s = 0.00794 is much better conditioned but still gives a prediction of 4.04 against an observed 0.474 in one fold, and defaults toward its negative intercept across broad gaps. These examples separate numerical sensitivity from poor generalization.

I repeated the sweep with cutoffs 10⁻⁸, 10⁻¹², and 29 times float64 epsilon. The full-rank winners and the reported high-m degradation stayed the same. Allowing truncated fits changed the winning widths (roughly 0.398–0.501, 0.794, and 1, respectively). Across those runs, at m ≥ 10 the unrestricted winners still had rank 9 and grid MSE about 0.00613–0.00626. Thus the result is robust **conditional on the gate** and fails as a general conclusion about increasing nominal m on this sample. The PDF documents the chronology, width and rank, but omits the performance comparison that changes the conclusion. No model rerun is needed to correct the interpretation.

### MLP — Optimization and generalization

The independent objective used one tanh hidden layer, a linear output, training-only standardization, the documented initialization and mean squared training loss. I independently implemented its analytic gradients and ran all 60 L-BFGS-B restarts with the declared limits. Selection used only training MSE. All winning restart indices, convergence flags, training losses, and grid curves reproduced. All recorded gradients and predictions were finite.

| m | Winning restart, zero-based | Training MSE across restarts, min–max | Restarts meeting an L-BFGS-B stop test | Winning gradient, ∞-norm / 2-norm |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 0.0476908–0.0559974 | 10/10 | 4.51×10⁻⁹ / 5.04×10⁻⁹ |
| 5 | 1 | 0.00257412–0.00370675 | 8/10 | 1.27×10⁻⁶ / 2.20×10⁻⁶ |
| 10 | 0 | 0.000924829–0.00252525 | 0/10 | 1.56×10⁻⁵ / 3.92×10⁻⁵ |
| 15 | 5 | 0.000551114–0.00192577 | 0/10 | 4.08×10⁻⁴ / 6.76×10⁻⁴ |
| 20 | 5 | 0.000546829–0.00231131 | 0/10 | 1.30×10⁻⁴ / 3.17×10⁻⁴ |
| 25 | 9 | 0.000533588–0.00159951 | 0/10 | 3.13×10⁻⁵ / 7.77×10⁻⁵ |

All 40 restarts at m ≥ 10 returned the iteration-limit status at 10,000 steps. The final ∞-norms across those runs span 1.436×10⁻⁵ to 2.440×10⁻³. At m = 5, eight stops met the relative objective-change test and two hit the iteration limit. At m = 2, nine met the objective-change test and one the gradient test. The successful status alone does not certify a local or global optimum. Saturation is substantial in the 2- and 5-unit winners, with maximum standardized input weights about 259 and 13,889. The PDF explicitly calls the larger fits budget-limited. Its separate statement that restarts reached different local minima is unsupported, and Figure 3's title can more clearly say that the selected restart had the lowest observed training loss.

Empirical overfitting is established by low training MSE together with large noise-free grid errors and gap spikes. Being below the generating noise variance alone is insufficient evidence. The m = 10, 15, 20, and 25 models reach about 5.48, 3.59, 5.76, and 5.48 at x ≈ 0.783, 0.766, 0.471, and 0.766, inside the cited input gaps. A 100,001-point evaluation confirmed peak heights and changed the larger-model grid MSEs by at most 0.00188. A fixed 1,000-step check of each original winning initialization and a fixed 2,000-step continuation from each final winner distinguished training trajectory from architecture. For example, m = 10 had train/grid MSE 0.002446/0.00879 at 1,000 steps, 0.000925/0.574 at 10,000, and 0.000924/0.591 after continuation. At m = 15, continuation improved the grid MSE from 0.712 to 0.664 while training loss also fell. None of these diagnostics selected a fit or a training budget from the grid. They show trajectory sensitivity and continuing optimization, without establishing a cause for the discrepancy with the textbook. Example 6.1 says the goal was thorough training-MSE minimization and does not state that small initial weights or early stopping produced its curves. Figure 6.6 introduces early stopping in the preceding discussion.

### Figures and submission PDF

I visually checked each page at rendered size. Page 1 has the name **黃竑喆**, ID **61547048S**, SOM method and map. Page 2 has a complete 17-row table and the map discussion. Pages 3–4 contain legible, intact derivations, updates and gradient table, and page 4 starts the regression setup. Page 5 describes both fitters. Page 6 has the complete comparison table and all six RBF panels. Page 7 has all six MLP panels, convergence details and interpretation. Page 8 finishes the limitations and gives reproduction commands. No tables or equations are visibly truncated. There are short paragraph continuations across pp. 2–3 and 7–8 and generous space on pp. 6 and 8. These do not impair comprehension.

Both 2×3 figures show the same 30 training observations, the correct solid noise-free target, dashed fits and the correct panel labels. The common y window [−0.5, 1.5] clips the lower tail of RBF m = 25 (minimum −0.544, 322 grid values below the frame). It clips 64, 128, 155 and 262 upper grid values for MLP m = 10, 15, 20 and 25. The red panel ranges agree with the stored curves, and the captions disclose the shared frame and MLP spikes up to 5.8. There is no undisclosed clipping. For readability, say explicitly in Figure 3's caption that the extreme segments are clipped, and state the peak range in the prose adjacent to the plot. With that disclosure and the available full-range CSV, supplementary full-height plots are optional for this assignment.

The PDF has a valid URI annotation to the public repository's `main/hw3` directory. Authenticated GitHub reads returned 404 for both that directory and its README, and the local `HEAD` and `origin/main` at 3606597 contain no HW3 tree. The PDF's claim about the currently linked source is premature. [Repository](https://github.com/aaronhhc/Predictive_Learning) · [PDF link destination](https://github.com/aaronhhc/Predictive_Learning/tree/main/hw3)

## Reproduction and baseline checks

- Replayed `som_languages.py`, `backprop.py`, and `regression_networks.py` in a scratch copy with Python 3.13.14 on macOS arm64 and the six exact direct-dependency versions from `requirements-lock.txt`, loaded from locally cached packages. The regenerated `results/` directory, including CSV, JSON and PNG files, was byte-for-byte identical. All **21 tests passed** and `report/check_numbers.py` passed. The test run emitted one non-fatal joblib physical-core detection warning. The independent evidence above goes beyond the project tests and generated-table check.
- The README's `uv` flags and direct package list cover the compute, test and report scripts. The command block is explicitly Bash. The scalar `$RUN` expansion works in Bash and fails as copied into default zsh unless shell word splitting is enabled. The named requirements file pins direct dependencies and the command requests Python 3.13, so a fresh resolver or different OS can vary the patch release, indirect libraries, BLAS and fonts. This audit used cached versions and did not test a clean online dependency installation. I ran the Markdown render stage and checked the already-built PDF visually. The networked Chrome/KaTeX PDF build was not replayed. Its hard-coded macOS Chrome path and CDN are disclosed or visible in `report/build_pdf.py:16–17,61–75`.
- Tracked HW1 and HW2 files match Git HEAD. Two HW2 scans, `section2_4.pdf` and `section4_4.pdf`, were already untracked when the audit began and remained outside the tracked comparison. The four HW3 instructor PDFs and CSV match the audit-start SHA-256 baseline, and I found no earlier Git version to establish identity with Moodle downloads. The pre-audit workspace file hashes match after computation. The requested audit report is the sole repository addition.
- Keep the instructor handout `HW3.pdf`, the three textbook excerpt scans `Section_6_7.pdf`, `Example_6_1.pdf`, `Example_6_3.pdf`, and Moodle-distributed `data/euro_lang.csv` out of a public GitHub upload unless redistribution is authorized. The same applies to the two existing untracked HW2 textbook scans. A course-submission bundle or instructor-provided download reference can preserve access to the input without public reposting.

## Findings and secondary review

P0 denotes a fundamental result or submission failure without a viable correction. P1 denotes a material result-interpretation or delivery issue to resolve before final sign-off. P2 denotes a smaller precision, documentation or presentation issue. No P0 findings.

| Severity | Finding and evidence | Necessary correction or optional improvement |
| --- | --- | --- |
| **P1** | RBF conclusion is stated more generally than the evidence supports. The rank gate excludes better-predicting fits at all m ≥ 10, including a reduction in grid MSE from 0.63848 to 0.00621 at m = 25. `report/final_homework3.md:186,194,233–236`, PDF pp. 5 and 7–8, `README.md:30,35`, `regression_networks.py:78–81,110–121`. | **Necessary.** Show the two LOO and grid outcomes side by side, qualify the high-m claim and the asserted role of m, and describe the SVD as truncating directions. Preserve the rank-restricted models as the reported experiment if desired. |
| **P1** | The clickable submission link does not resolve to the claimed reproducibility materials. `report/final_homework3.md:5,242`, PDF pp. 1 and 8. | **Necessary for delivery.** Provide an authorized, accessible source bundle or link, and align the PDF's statement with that destination. Confirm redistribution rights before publishing course materials. GitHub itself is optional under the handout. |
| **P2** | LOO prose says held-out observations do not influence width choice, even though their prediction errors choose the width. The fold code correctly excludes them from center and coefficient fitting. `report/final_homework3.md:192`, PDF p. 5, `regression_networks.py:84–113`. | **Necessary wording correction.** The observation is held out of its fold fit and contributes to the CV width score. |
| **P2** | The MLP text correctly reports iteration limits, then claims different local minima and favors an undocumented explanation of the textbook run. Some legitimate stopping details are omitted, including the declared function-evaluation cap, which did not trigger here. `report/final_homework3.md:200,227,234–238`, PDF pp. 5, 7–8, `regression_networks.py:52–53,148–164`. | **Necessary wording correction.** Refer to observed solutions and optimizer/budget dependence. Treat small initialization and early stopping in the textbook as unverified hypotheses. The MLP claim should rest on training/grid error and the fitted spikes. No convergence rescue is necessary for this assignment. |
| **P2** | SOM geometry is documented, but equivalence in lattice units and pairwise explanations of BMU membership could be clearer. `report/final_homework3.md:15–27,62–73`, PDF pp. 1–2, `som_languages.py:49–78`. | **Optional.** State 3→0.45 in lattice spacings and describe family groupings as observations from this encoding and map. |
| **P2** | Small numerical and display wording differences. The gradient maximum rounds to 1.0×10⁻⁷, while the PDF's relative-error formula omits the floor and describes the softplus expression as directly stable. The red range labels are small. `report/final_homework3.md:103,165,219,224`, `backprop.py:59–61,106–109`, PDF pp. 3–4 and 6–7, `README.md:17,43–51`. | **Optional.** Say “approximately”, state the floor and stable softplus evaluation, make the clipping disclosure prominent, and make the command example portable to zsh. Full-range supplementary figures are optional. |

**Secondary review.** The numerical evidence is ready for review. Final sign-off should verify the RBF comparison and qualifications, the held-out and MLP wording, and a working authorized delivery path. A different SOM seed, a converged fit for every MLP restart, additional samples, or replication of textbook figures are unnecessary for this sign-off.
