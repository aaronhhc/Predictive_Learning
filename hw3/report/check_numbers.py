"""Check that the tables and the numbers quoted in final_homework3.md agree with results/.

    python report/check_numbers.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
md = (ROOT / "report/final_homework3.md").read_text()
som = json.load(open(RES / "problem1/som_summary.json"))
grad = json.load(open(RES / "problem2/gradient_check.json"))
p3 = {int(r["m"]): r for r in csv.DictReader(open(RES / "problem3/summary.csv"))}
runs = list(csv.DictReader(open(RES / "problem3/mlp_restarts.csv")))
big_m = (10, 15, 20, 25)
bad = []


def expect(label, text):
    if text not in md:
        bad.append(f"{label}: {text!r} not found")


def f(m, key):
    return float(p3[m][key])


def sci(v):
    mant, exp = f"{v:.2e}".split("e")
    return mant, int(exp)


for name, t in (("SOM table", tables.som_table()), ("gradient table", tables.gradcheck_table()),
                ("regression table", tables.regression_table()), ("RBF comparison", tables.rbf_comparison_table())):
    expect(name, t)

# Problem 1
expect("QE", f"{som['quantization_error']:.3f}")
expect("occupied units", f"to {som['occupied_units']} of the 16 units")
expect("last change", f"after iteration {som['last_iteration_with_assignment_change']} of 70")
assert not som["assignment_changed_by_last_update"]
lo, _, hi = som["sensitivity"]["qe_min_median_max"]
expect("QE range", f"from {lo:.2f} to {hi:.2f}")
pairs = som["sensitivity"]["pairs_sharing_a_unit_in_seed0_map__fraction_of_other_seeds_also_sharing"]
for k in ("Finnish-Estonian", "Czech-Slovakian", "Portuguese-Spanish"):
    assert pairs[k] == 1.0, k
expect("Italian", f"{round(100 * pairs['Portuguese-Italian'])}%")
expect("No-Da", f"{round(100 * pairs['Norwegian-Danish'])}%")
expect("Croatian", f"({round(100 * pairs['Czech-Croatian'])}%)")
dutch = [pairs[k] for k in ("Norwegian-Dutch", "Swedish-Dutch", "Danish-Dutch")]
expect("Dutch", f"({round(100 * min(dutch))}–{round(100 * max(dutch))}%)")

# Problem 2
worst = max(c["max_relative_error"] for c in grad["cases"])
assert 0.5e-7 < worst < 2e-7, worst
expect("gradient max", "approximately $10^{-7}$")
expect("floor", r"\max(10^{-8},")

# Problem 3, RBF: two conventions
assert all(p3[m]["rbf_width"] == p3[10]["rbf_width"] for m in big_m)
expect("ordinary width", f"$s={f(10, 'rbf_width'):.3f}$")
assert all(int(p3[m]["rbf_rank"]) == 9 and int(p3[m]["rbf_min_fold_rank"]) == 9 for m in big_m)
expect("rank 9", "numerical rank 9 under the $10^{-10}$ cut-off")
expect("ordinary grid", f"(grid MSE {f(10, 'rbf_grid_mse'):.4f})")
expect("ordinary grid again", f"reaches {f(10, 'rbf_grid_mse'):.4f} for $m\\ge10$")
assert max(f(m, "rbf_grid_mse") for m in big_m) - min(f(m, "rbf_grid_mse") for m in big_m) < 1e-6
ck = [f(m, "rbf_cond_kept") for m in big_m]
expect("cond kept", f"${min(ck) / 1e9:.2f}$–${max(ck) / 1e9:.2f}\\times10^{{9}}$")
cn = [f(m, "rbf_coef_norm") for m in big_m]
expect("coef norm", f"${min(cn) / 1e7:.2f}$–${max(cn) / 1e7:.2f}\\times10^{{7}}$")
adm = ", ".join(f"{f(m, 'rbf_fr_largest_admissible_width'):.3f}" for m in (10, 15, 20))
expect("admissible widths", f"{adm}, and {f(25, 'rbf_fr_largest_admissible_width'):.3f} for $m=10$")
assert f(5, "rbf_fr_largest_admissible_width") == 1.0
for m in (2, 5):
    assert p3[m]["rbf_width"] == p3[m]["rbf_fr_width"]
expect("m=2 grids", f"({f(2, 'rbf_grid_mse'):.3f} for the RBF network and {f(2, 'mlp_grid_mse'):.3f} for the MLP)")
expect("RBF 2->5", f"(grid MSE {f(2, 'rbf_grid_mse'):.3f} to {f(5, 'rbf_grid_mse'):.3f})")
expect("FR m=25", f"(LOO MSE {f(25, 'rbf_fr_loo_mse'):.2f}, grid MSE {f(25, 'rbf_fr_grid_mse'):.2f})")

# Problem 3, MLP
expect("MLP m=5 grid", f"({f(5, 'mlp_grid_mse'):.3f})")
expect("MLP m=2 weight", f"about {round(f(2, 'mlp_max_abs_hidden_weight'), -1):.0f}")
expect("MLP spikes", f"up to {max(f(m, 'mlp_curve_max') for m in p3):.1f}")
ranges = ", ".join(f"[{f(m, 'mlp_curve_min'):.2f}, {f(m, 'mlp_curve_max'):.2f}]" for m in (10, 15, 20))
expect("MLP clipped ranges", (ranges + f", and [{f(25, 'mlp_curve_min'):.2f}, {f(25, 'mlp_curve_max'):.2f}]").replace("-", "−"))
big = [f(m, "mlp_grid_mse") for m in big_m]
expect("MLP grid range", f"between {min(big):.2f} and {max(big):.2f}")
assert sum(1 for r in runs if int(r["m"]) >= 10) == 40
assert all(r["success"] == "False" and int(r["iterations"]) == 10000 and "ITERATIONS" in r["message"]
           for r in runs if int(r["m"]) >= 10)
expect("40 restarts", "All 40 restarts for $m\\ge10$ reached the 10,000-iteration limit")
g = sorted(float(r["max_abs_grad"]) for r in runs if int(r["m"]) >= 10)
(m0, e0), (m1, e1) = sci(g[0]), sci(g[-1])
expect("grad range", f"between ${float(m0):.1f}\\times10^{{{e0}}}$ and ${float(m1):.1f}\\times10^{{{e1}}}$")
m5 = [float(r["train_mse"]) for r in runs if r["m"] == "5"]
expect("m=5 restarts", f"from {min(m5):.4f} to {max(m5):.4f}")

print("\n".join(bad) if bad else "All report numbers match results/.")
sys.exit(1 if bad else 0)
