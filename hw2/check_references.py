"""Independent cross-checks of the main implementation (uses scikit-learn / scipy / mpmath, which the solution itself
does not depend on).  Results are written to results/reference_checks.json.

    uv run --no-project --isolated --with-requirements requirements-lock.txt python check_references.py
"""
import csv
import datetime as dt
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

import problem1_model_selection as p1
import problem2_trading as p2
import validate_problem1_highprecision as hp
from trig_basis import OrthonormalTrigBasis, raw_design

HERE = Path(__file__).resolve().parent
OUT = {}


# ---------------------------------------------------------------- Problem 2: rebuild the data with plain-Python code
def raw_rows(path, kind):
    rows = list(csv.reader(open(path)))
    if kind == "yahoo":
        return {r[0]: float(r[4]) for r in rows[1:]}
    return {dt.datetime.strptime(r[1], "%m/%d/%Y").strftime("%Y-%m-%d"): float(r[3]) for r in rows}


def independent_dataset(year):
    d = p2.DATA_DIR
    g, e, f = (raw_rows(d / f"GSPC_{year}.csv", "yahoo"), raw_rows(d / f"EURUSD_{year}.csv", "ubc"),
               raw_rows(d / f"FIGRX_{year}.csv", "yahoo"))
    days = sorted(set(g) & set(e) & set(f))                       # ISO strings sort chronologically
    X, Y = [], []
    for i in range(1, len(days) - 1):
        a, b, c = days[i - 1], days[i], days[i + 1]
        X.append([100 * (g[b] / g[a] - 1), 100 * (e[b] / e[a] - 1)])
        Y.append(100 * (f[c] / f[b] - 1))
    return np.array(X), np.array(Y), len(days)


exp = p2.run_experiment()
checks = {}
for year, ds in ((2004, exp["train"]), (2005, exp["test"])):
    X, Y, n_days = independent_dataset(year)
    checks[f"dataset_{year}_max_abs_diff"] = float(max(np.abs(X - ds.X).max(), np.abs(Y - ds.Y).max()))
    checks[f"dataset_{year}_rows"] = [len(Y), len(ds.Y), n_days]

Xtr, Ytr, Ltr = exp["train"].X, exp["train"].Y, exp["train"].labels
lr = LinearRegression().fit(Xtr, Ytr)
checks["linear_vs_sklearn_max_abs_diff"] = float(np.abs(np.r_[lr.intercept_, lr.coef_] - exp["lin"].w).max())

Z = p2.quadratic_features(Xtr)
t01 = (Ltr > 0).astype(int)
sk = LogisticRegression(C=1e12, fit_intercept=False, max_iter=10000, tol=1e-12).fit(Z, t01)      # effectively unregularised
checks["quadratic_vs_sklearn_C1e12_max_abs_diff"] = float(np.abs(sk.coef_.ravel() - exp["quad"].w).max())
mean_nll = lambda w: np.mean(np.logaddexp(0, Z @ w) - t01 * (Z @ w))                            # noqa: E731
bfgs = minimize(mean_nll, np.zeros(6), method="BFGS", options={"gtol": 1e-11})
checks["quadratic_vs_scipy_bfgs_max_abs_diff"] = float(np.abs(bfgs.x - exp["quad"].w).max())
checks["quadratic_nll_ours_vs_bfgs"] = [float(mean_nll(exp["quad"].w)), float(bfgs.fun)]

te = exp["test"]
for name, mdl in (("Linear", exp["lin"]), ("Quadratic", exp["quad"])):
    signal = mdl.predict_up(te.X)
    wealth = np.prod(np.where(signal, 1 + te.Y / 100, 1.0))
    checks[f"{name}_gain_recomputed_pct"] = [float(100 * (wealth - 1)), exp["sims"][name]["gain_pct"]]
OUT["problem2"] = checks

# ---------------------------------------------------------------- Problem 1
p = {}
basis = OrthonormalTrigBasis(13)
sc = p1.SCENARIO_BY_KEY["noise_n30"]
rng_tr, rng_te = p1.make_rngs(sc, 0)
x = rng_tr.uniform(0, 1, 30)
y = sc.f(x) + rng_tr.standard_normal(30)
xt = rng_te.uniform(0, 1, 200)
fits = p1.fit_all_models(basis.design(x, 13), y, basis.design(xt, 13), 13)
loo_sk, loo_sk_tight = {}, {}
for m in range(0, 11):
    a = basis.design(x, m)
    pred = cross_val_predict(LinearRegression(fit_intercept=False), a, y, cv=LeaveOneOut())
    loo_sk[m] = float(np.mean((y - pred) ** 2))
    pred = cross_val_predict(LinearRegression(fit_intercept=False, tol=1e-12), a, y, cv=LeaveOneOut())
    loo_sk_tight[m] = float(np.mean((y - pred) ** 2))
p["library_versions"] = {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "mpmath": mp.__version__}
p["sklearn_LinearRegression_default_tol"] = LinearRegression().tol
p["loo_closed_form_vs_sklearn_LeaveOneOut_max_rel_diff_m0_8"] = float(max(abs(loo_sk[m] - fits["loo"][m]) / fits["loo"][m] for m in range(9)))
p["loo_closed_form_vs_sklearn_tol1e-12_max_rel_diff_m0_10"] = float(max(abs(loo_sk_tight[m] - fits["loo"][m]) / fits["loo"][m] for m in range(11)))

# exact LOO (100-digit arithmetic, raw sin/cos columns, hat-matrix identity) as the arbiter for the large-DoF cases
mp.mp.dps = 100
exact_loo = []
for m in (8, 9, 10):
    a = mp.matrix([[mp.mpf(1)] + [f(i * mp.mpf(float(xv))) for i in range(1, m + 1) for f in (mp.sin, mp.cos)] for xv in x])
    ym = mp.matrix(y.tolist())
    inv = (a.T * a) ** -1
    res = ym - a * (inv * (a.T * ym))
    loo = sum((res[i] / (1 - (a[i, :] * inv * a[i, :].T)[0])) ** 2 for i in range(len(x))) / len(x)
    exact_loo.append(dict(m=m, dof=2 * m + 1, exact_100_digit=float(loo), closed_form_orthonormal=fits["loo"][m],
                          sklearn_LinearRegression_default_tol=loo_sk[m], sklearn_LinearRegression_tol_1e_12=loo_sk_tight[m],
                          brute_force_refits=p1.loo_bruteforce(basis.design(x, 13), y, 2 * m + 1)))
p["loo_exact_arithmetic_comparison_n30"] = exact_loo
p["note"] = ("These DoF (17-21 at n = 30) lie outside the Problem 1 candidate range; they only test the LOO formula. "
             "sklearn 1.9.1 passes LinearRegression.tol (default 1e-6) as the singular-value cutoff of its dense least-squares "
             "solver, which truncates the near-rank-deficient leave-one-out refits at DoF >= 19; with tol=1e-12 it agrees "
             "with the exact value. The difference is a configurable cutoff, not a disagreement about the model.")

# training MSE of double-precision fits (raw sin/cos columns versus orthonormal parameterisation) compared with exact
# raw-basis least squares from the independent mpmath oracle, at candidates inside the Problem 1 range DoF <= n/2
rows = []
for key, rep, ms in (("noise_n30", 0, (3, 6, 7)), ("sinesq_n100", 0, (10, 17, 24))):
    xk, yk, _, _ = hp.data(key, rep)
    n = len(yk)
    exact = hp.oracle(key, rep, max(ms), hp.DPS[n])
    bk = OrthonormalTrigBasis(max(ms))
    for m in ms:
        raw = raw_design(xk, m)
        sv = np.linalg.svd(raw, compute_uv=False)
        mse_raw = float(np.mean((yk - raw @ np.linalg.lstsq(raw, yk, rcond=None)[0]) ** 2))
        orth = bk.design(xk, m)
        mse_orth = float(np.mean((yk - orth @ np.linalg.lstsq(orth, yk, rcond=None)[0]) ** 2))
        e = float(exact[m]["train_mse"])
        rows.append(dict(scenario=key, rep=rep, n=n, m=m, dof=2 * m + 1, raw_cond=float(sv[0] / sv[-1]),
                         raw_numerical_rank=int((sv > sv[0] * np.finfo(float).eps * n).sum()),
                         trainmse_relerr_float64_raw_basis=abs(mse_raw - e) / e,
                         trainmse_relerr_float64_orthonormal_basis=abs(mse_orth - e) / e))
p["trainmse_error_vs_exact_raw_basis"] = rows

table = {1: 2.4307, 2: 2.9623, 3: 3.5643, 4: 4.2677, 5: 5.1097, 6: 6.1403, 7: 7.4320, 8: 9.0943, 9: 11.3037, 10: 14.3639}
p["vc_penalty_vs_textbook_fig4_9_max_abs_diff"] = float(max(abs(p1.penalty_vc((m + 1) / 25, 25) - v) for m, v in table.items()))
OUT["problem1"] = p

path = HERE / "results" / "reference_checks.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(OUT, indent=2))
print(json.dumps(OUT, indent=2))
