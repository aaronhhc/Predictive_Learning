"""Verify that the numbers quoted in the prose of final_homework2.md agree with the saved result files.

    python report/check_numbers.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
md = (ROOT / "report" / "final_homework2.md").read_text()
r1 = {(r["scenario"], r["method"]): r for r in csv.DictReader(open(ROOT / "results/problem1/problem1_summary.csv"))}
val = json.load(open(ROOT / "results/problem1/highprecision_validation_summary.json"))
meta1 = json.load(open(ROOT / "results/problem1/problem1_meta.json"))
s2 = json.load(open(ROOT / "results/problem2/problem2_summary.json"))
ref = json.load(open(ROOT / "results/reference_checks.json"))
sens = list(csv.DictReader(open(ROOT / "results/problem2/sensitivity.csv")))

bad = []


def expect(label, text):
    if text not in md:
        bad.append(f"{label}: '{text}' not found in report")


def g(v, d=3):
    return f"{float(v):.{d}g}"


for sc in ("noise_n30", "noise_n100"):
    expect(f"vc median {sc}", g(r1[(sc, "vc")]["risk_p50"]))
expect("vc DoF1 n=30", f"{round(100 * float(r1[('noise_n30', 'vc')]['frac_dof_1']))}%")
for m in ("fpe", "gcv", "cv"):
    expect(f"median {m} n=30", g(r1[("noise_n30", m)]["risk_p50"]))
for m in ("fpe", "gcv", "cv", "vc"):
    expect(f"sinesq p95 {m}", g(r1[("sinesq_n100", m)]["risk_p95"]))
for m in ("gcv", "vc", "cv"):
    expect(f"sinesq median {m}", g(r1[("sinesq_n100", m)]["risk_p50"]))
excluded = [meta1["scenarios"][k]["n_loo_excluded_by_tolerance"] / (meta1["scenarios"][k]["candidates_per_rep"] * 300)
            for k in ("sinesq_n100", "noise_n100")]
expect("LOO excluded fraction", f"about {round(100 * sum(excluded) / 2)}%")
expect("VC table error", "$5\\times10^{-5}$")

# arbitrary-precision validation
scen = ("noise_n30", "sinesq_n100", "noise_n100")
assert sum(val[k]["realizations_validated"] for k in scen) == 900
expect("repository link", "[https://github.com/aaronhhc/Predictive_Learning/tree/main/hw2](https://github.com/aaronhhc/Predictive_Learning/tree/main/hw2)")
assert all(v == 0 for k in scen for v in val[k]["selection_mismatches"].values()), "selection mismatch"
assert all(val[k]["cv_selection_changes_if_tolerance_removed"] == 0 for k in scen)
expect("validated all", "every candidate fit in all 900 realizations")
# strict upper bounds quoted in the report: the measured maxima must not exceed them
sel_err = max(val[k]["max_selected_risk_relerr"] for k in scen)
if not sel_err <= 5.1e-4:
    bad.append(f"selected risk relerr {sel_err:.3g} exceeds the quoted bound 5.1e-4")
expect("selected risk relerr", "within a relative error of $5.1\\times10^{-4}$")
cand_err = max(val[k]["max_candidate_risk_relerr"] for k in scen)
if not cand_err <= 0.054:
    bad.append(f"candidate risk relerr {cand_err:.3g} exceeds the quoted bound 5.4%")
expect("candidate risk relerr", "off by up to 5.4%")
cand_mse = max(val[k]["max_candidate_trainmse_relerr"] for k in scen)
if not cand_mse <= 0.001:
    bad.append(f"candidate training-MSE relerr {cand_mse:.3g} exceeds the quoted bound 0.1%")
expect("candidate train mse relerr", "training MSE by up to 0.1%")
if not ref["problem1"]["vc_penalty_vs_textbook_fig4_9_max_abs_diff"] <= 5e-5:
    bad.append("VC factor difference exceeds the quoted bound 5e-5")
pc = val["precision_checks"]
assert all(c["max_relchange"] < 1e-12 for c in pc)
expect("dps checks", f"unchanged at {pc[0]['dps_high'] - pc[0]['dps']} more digits for the {len(pc)} hardest realizations")
expect("dps", f"{val['dps']['30']} digits for $n=30$ and {val['dps']['100']} for $n=100$")
assert val.get("invariant_failures") == [], val.get("invariant_failures")
ce = {c["scenario"]: c for c in val["withdrawn_extended_range_counterexamples"]}
expect("counterexample", f"FPE selected DoF {ce['sinesq_n100']['float64_fpe_selected_dof']} in one sine-squared realization where exact arithmetic gives DoF {ce['sinesq_n100']['exact_fpe_selected_dof']}")
rc = {(e["n"], e["dof"]): e for e in ref["problem1"]["trainmse_error_vs_exact_raw_basis"]}
expect("raw 56% at DoF 49", f"{round(100 * rc[(100, 49)]['trainmse_relerr_float64_raw_basis'])}% wrong at DoF 49")
orth49 = rc[(100, 49)]["trainmse_relerr_float64_orthonormal_basis"]
if not 3e-11 <= orth49 <= 3e-10:
    bad.append(f"orthonormal DoF-49 error {orth49:.3g} is not 'about 1e-10'")
expect("orth about 1e-10", "has a relative error of about $10^{-10}$")

perf = s2["performance_2005"]
for n in ("Linear", "Quadratic", "Buy-and-Hold"):
    expect(f"gain {n}", f"{perf[n]['gain_pct']:.2f}")
expect("linear exposure", f"{100 * perf['Linear']['exposure']:.1f}%")
expect("quadratic exposure", f"{100 * perf['Quadratic']['exposure']:.1f}%")
expect("switches", f"{perf['Linear']['switches']} and {perf['Quadratic']['switches']}")
d = s2["diagnostics"]
expect("corr train gspc", f"{d['corr_gspc_target_train']:.2f} in 2004")
expect("corr test gspc", f"{d['corr_gspc_target_test']:.2f} in 2005")
expect("corr eurusd", f"{d['corr_eurusd_target_train']:.2f} and {d['corr_eurusd_target_test']:.2f}".replace("-", "−"))
for n, key in (("linear", "Linear"), ("quadratic", "Quadratic")):
    expect(f"correct {n}", f"{d[n]['correct_predictions_test']}/243")
    expect(f"cash days {n}", f"{d[n]['cash_days']} cash days")
expect("cash mean linear", f"{d['linear']['mean_next_day_change_cash_days_pct']:.3f}%".replace("-", "−"))
expect("cash se linear", f"{d['linear']['std_err_cash_days_pct']:.3f}%")
expect("cash mean quad", f"+{d['quadratic']['mean_next_day_change_cash_days_pct']:.3f}%")
expect("always up", f"{100 * d['always_up_test_accuracy']:.1f}%")
expect("boundary", f"{-d['linear_boundary_gspc_at_eurusd_0']:.2f}%")
q = s2["quadratic_model"]["fit_info"]
expect("newton iterations", f"converged in {q['iterations']} iterations")
expect("hessian cond", f"{q['cond_hessian']:.1f}")
expect("distribution day", f"{abs(s2['distribution_day_2005_12_02']['close_change_pct']):.2f}%")
expect("distribution day adj", f"{s2['distribution_day_2005_12_02']['adj_close_change_pct']:.2f}%")
for r in sens:
    v = r["variant"]
    if (v.startswith("Adj")) or (v.startswith("year") and r["strategy"] == "Buy-and-Hold") or (v.startswith("zero") and r["strategy"] == "Quadratic"):
        expect(f"sens {v[:12]} {r['strategy']}", f"{float(r['gain_pct']):.2f}%")
expect("eta confidence", f"$1-\\eta\\approx {round(100 * (1 - vq_eta))}\\%$" if (vq_eta := s2["vc_quantities"]["linear (h = 3)"]["eta"]) else "")
expect("zero excluded n", f"({241 - s2['labels']['train_zero_change_labelled_down']} examples)")
cl = s2["classification"]
for k in ("linear_train", "linear_test", "quadratic_train", "quadratic_test"):
    expect(f"accuracy {k}", f"{100 * cl[k]['accuracy']:.1f}%")
vq = s2["vc_quantities"]
expect("n/h", f"is {vq['linear (h = 3)']['n_over_h']:.0f} and {vq['quadratic (h = 6)']['n_over_h']:.0f}")

print("\n".join(bad) if bad else f"all quoted numbers match the saved results")
raise SystemExit(1 if bad else 0)
