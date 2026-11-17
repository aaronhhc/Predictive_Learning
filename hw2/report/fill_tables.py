"""Regenerate every numeric table of final_homework2.md from the saved result files.

Tables sit between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->`` markers in the Markdown; this script rewrites
only the text between the markers.   python report/fill_tables.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R1, R2 = ROOT / "results" / "problem1", ROOT / "results" / "problem2"
MD = ROOT / "report" / "final_homework2.md"

SCEN = {"noise_n30": "Pure noise, n = 30, σ = 1", "sinesq_n100": "Sine-squared, n = 100, σ = 0.2",
        "noise_n100": "Pure noise, n = 100, σ = 1"}
METH = {"fpe": "fpe", "gcv": "gcv", "vc": "vc", "cv": "cv (LOO)", "oracle": "best candidate (oracle)"}


def g(v, digits=3):
    v = float(v)
    return f"{v:.{digits}g}"


def pct(v, digits=0):
    return f"{100 * float(v):.{digits}f}"


def md_table(header, rows, align=None):
    align = align or ["l"] + ["r"] * (len(header) - 1)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep[a] for a in align) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def p1_main():
    rows = []
    for r in read(R1 / "problem1_summary.csv"):
        vs = "–" if r["method"] in ("vc", "oracle") else f"{pct(r['frac_risk_above_vc'])} / {pct(r['frac_risk_below_vc'])}"
        rows.append([SCEN[r["scenario"]] if r["method"] == "fpe" else "", METH[r["method"]], g(r["risk_p5"]), g(r["risk_p50"]),
                     g(r["risk_p95"]), g(r["test_mse_noisy_median"]), f"{float(r['dof_p50']):.0f}",
                     f"{float(r['dof_p5']):.0f}–{float(r['dof_p95']):.0f}", vs])
    return md_table(["Scenario", "Selection", "Risk 5%", "Risk median", "Risk 95%", "Median MSE, noisy test y", "DoF median",
                     "DoF 5–95%", "Risk worse / better than vc (% of runs)"], rows, ["l", "l"] + ["r"] * 7)


def p1_diag():
    meta = json.loads((R1 / "problem1_meta.json").read_text())
    val = json.loads((R1 / "highprecision_validation_summary.json").read_text())
    rows = []
    for key, sc in meta["scenarios"].items():
        v = val[key]
        rows.append([SCEN[key], sc["max_dof"], sc["candidates_per_rep"] * sc["n_reps"], sc["n_loo_excluded_by_tolerance"],
                     v["cv_selection_changes_if_tolerance_removed"], sc["n_vc_infinite"], sc["n_inadmissible"]])
    return md_table(["Scenario", "Max DoF", "Candidate fits", "LOO excluded by tolerance",
                     "CV selections changed without the tolerance (exact)", "VC bound infinite", "Rank safeguard triggered"],
                    rows, ["l"] + ["r"] * 6)


def p1_cond():
    ref = json.loads((ROOT / "results" / "reference_checks.json").read_text())["problem1"]["trainmse_error_vs_exact_raw_basis"]
    rows = [[e["n"], e["dof"], g(e["raw_cond"], 2), e["raw_numerical_rank"], g(e["trainmse_relerr_float64_raw_basis"], 2),
             g(e["trainmse_relerr_float64_orthonormal_basis"], 2)] for e in ref]
    return md_table(["n", "DoF = 2m+1", "cond(raw columns)", "Numerical rank of raw matrix (float64)",
                     "Training-MSE rel. error, raw float64 LS", "Training-MSE rel. error, orthonormal float64 LS"], rows,
                    ["r"] * 6)


def p2_data():
    s = json.loads((R2 / "problem2_summary.json").read_text())
    c = s["counts"]
    fl = s["first_last"]
    rows = []
    for y, tag in (("2004", "train"), ("2005", "test")):
        rows.append([y, c[y]["gspc_rows"], c[y]["eurusd_rows"], c[y]["figrx_rows"], c[y]["aligned_dates"], c[y]["daily_changes"],
                     c[y]["lagged_examples"], f"{fl[tag + '_first_feature']} → {fl[tag + '_first_target']}",
                     f"{fl[tag + '_last_feature']} → {fl[tag + '_last_target']}"])
    return md_table(["Year", "GSPC rows", "EURUSD rows", "FIGRX rows", "Common dates", "Daily changes", "Lagged examples",
                     "First example (t → t+1)", "Last example (t → t+1)"], rows, ["l"] + ["r"] * 6 + ["l", "l"])


def p2_coef():
    s = json.loads((R2 / "problem2_summary.json").read_text())
    lin, q = s["linear_model"], s["quadratic_model"]
    rows = [["Linear (OLS on % change)", g(lin["w0"], 4), g(lin["w1_gspc"], 4), g(lin["w2_eurusd"], 4), "–", "–", "–"],
            ["Quadratic (logistic MLE)"] + [g(q[f"w{i}"], 4) for i in (0, 1, 2, 3, 4, 5)]]
    return md_table(["Model", "w0 (intercept)", "w1 (x1)", "w2 (x2)", "w3 (x1²)", "w4 (x2²)", "w5 (x1x2)"], rows)


def p2_perf():
    s = json.loads((R2 / "problem2_summary.json").read_text())
    p, cl = s["performance_2005"], s["classification"]
    rows = []
    for name, key in (("Linear classifier", "Linear"), ("Quadratic classifier", "Quadratic"), ("Buy-and-Hold", "Buy-and-Hold")):
        acc = "–"
        if key != "Buy-and-Hold":
            lo = key.lower()
            acc = f"{pct(cl[lo + '_train']['accuracy'], 1)} / {pct(cl[lo + '_test']['accuracy'], 1)}"
        elif True:
            acc = f"– / {pct(s['diagnostics']['always_up_test_accuracy'], 1)}"
        rows.append([name, f"{p[key]['gain_pct']:.2f}", f"{pct(p[key]['exposure'], 1)}", p[key]["switches"], p[key]["days"], acc])
    return md_table(["Strategy", "GAIN (%)", "EXPOSURE (%)", "Position switches", "Days", "Accuracy 2004 / 2005 (%)"], rows)


def p2_sens():
    rows = []
    seen = {}
    for r in read(R2 / "sensitivity.csv"):
        seen.setdefault(r["variant"], {})[r["strategy"]] = r
    for v, d in seen.items():
        rows.append([v, d["Linear"]["n_test"], f"{float(d['Linear']['gain_pct']):.2f}", f"{float(d['Quadratic']['gain_pct']):.2f}",
                     f"{float(d['Buy-and-Hold']['gain_pct']):.2f}"])
    return md_table(["Variant", "Test days", "GAIN Linear (%)", "GAIN Quadratic (%)", "GAIN Buy-and-Hold (%)"], rows, ["l", "r", "r", "r", "r"])


def p2_vc():
    s = json.loads((R2 / "problem2_summary.json").read_text())["vc_quantities"]
    rows = []
    for k, v in s.items():
        rp = g(v["regression_penalty"], 3) if k.startswith("linear") else "–"
        rows.append([k, v["n"], g(v["n_over_h"], 3), g(v["eta"], 3), g(v["phi_classification"], 3), rp])
    return md_table(["Model", "n", "n / h", "η = min(4/√n, 1)", "Φ (confidence interval, 4.11b)", "Regression factor r(p, n), (4.15)"], rows)


TABLES = {"p1_main": p1_main, "p1_diag": p1_diag, "p1_cond": p1_cond, "p2_data": p2_data, "p2_coef": p2_coef,
          "p2_perf": p2_perf, "p2_sens": p2_sens, "p2_vc": p2_vc}


def main():
    text = MD.read_text()
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->).*?(<!-- END:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"marker {name} missing in {MD}")
        text = pat.sub(lambda m: m.group(1) + "\n" + fn() + "\n" + m.group(2), text)
    MD.write_text(text)
    print(f"Tables refreshed in {MD}")


if __name__ == "__main__":
    main()
