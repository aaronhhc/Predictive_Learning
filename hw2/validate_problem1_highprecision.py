"""Arbitrary-precision validation of the Problem 1 double-precision fits (raw sin/cos basis, mpmath).

The oracle below does not use the project's basis or fitting code.  For one realization it
  * rebuilds the training/test data from the documented seed rule SeedSequence([20261117, s, rep]).spawn(2),
  * evaluates the prescribed raw columns 1, sin(ix), cos(ix) at the exact float inputs in `dps`-digit arithmetic,
  * solves every nested least-squares candidate through one Cholesky factor of B^T B (leading blocks are nested),
  * computes training MSE, exact leave-one-out MSE and min(1 - h_ii), risk on the 1000 test points, the four criteria,
    and the selections (CV both with the production tolerance rule and without it).
It is then compared with the saved production rows (results/problem1/problem1_replications.csv) and, candidate by
candidate, with the production float64 fits.

    uv run --no-project --isolated --with-requirements requirements-lock.txt python validate_problem1_highprecision.py
    (options: --scenarios, --reps, --workers, --dps-check, --saved, --no-counterexamples)

Exit status: 0 if every invariant holds, 1 otherwise (the CSV/JSON diagnostics are written in both cases).
Invariants: no selection mismatch between saved and exact results, no CV selection change when the LOO tolerance is
removed, the production LOO exclusions follow the exact rule, and the higher-precision re-runs agree (rel. change <= 1e-12).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
MASTER_SEED = 20261117
N_TEST = 1000
LOO_TOL = 1e-9                    # same exclusion rule as the production code (applied to the exact leverages)
SCEN = {"noise_n30": dict(index=0, n=30, sigma=1.0, target="zero"),
        "sinesq_n100": dict(index=1, n=100, sigma=0.2, target="sin2"),
        "noise_n100": dict(index=2, n=100, sigma=1.0, target="zero")}
DPS = {30: 80, 100: 160}          # working precision; checked against DPS + 120 on a subset (--dps-check)


def data(key, rep):
    """Training and test data exactly as produced by the documented seed rule (float64 values = exact inputs)."""
    s = SCEN[key]
    tr, te = np.random.SeedSequence([MASTER_SEED, s["index"], rep]).spawn(2)
    rt, re_ = np.random.default_rng(tr), np.random.default_rng(te)
    f = (lambda v: np.zeros_like(v)) if s["target"] == "zero" else (lambda v: np.sin(2 * np.pi * v) ** 2)
    x = rt.uniform(0.0, 1.0, s["n"])
    y = f(x) + s["sigma"] * rt.standard_normal(s["n"])
    xt = re_.uniform(0.0, 1.0, N_TEST)
    return x, y, xt, f(xt)


def raw_rows(xs, m):
    """Rows [1, sin x, cos x, ..., sin mx, cos mx] in current mp precision (angle-addition recurrence)."""
    out = []
    for xv in xs:
        X = mp.mpf(float(xv))
        s1, c1 = mp.sin(X), mp.cos(X)
        s, c = mp.mpf(0), mp.mpf(1)
        row = [mp.mpf(1)]
        for _ in range(m):
            s, c = s * c1 + c * s1, c * c1 - s * s1
            row += [s, c]
        out.append(row)
    return out


def vc_penalty(p, n):
    d = 1 - mp.sqrt(p - p * mp.log(p) + mp.log(n) / (2 * n))
    return 1 / d if d > 0 else mp.inf


def argmin_finite(vals):
    best, arg = mp.inf, None
    for i, v in enumerate(vals):
        if v != mp.inf and v < best:
            best, arg = v, i
    return arg


def oracle(key, rep, m_max, dps):
    """Exact (dps-digit) candidate-level quantities for m = 0..m_max."""
    mp.mp.dps = dps
    n = SCEN[key]["n"]
    x, y, xt, ft = data(key, rep)
    K = 2 * m_max + 1
    B = raw_rows(x, m_max)
    Bt = raw_rows(xt, m_max)
    Y = [mp.mpf(float(v)) for v in y]
    FT = [mp.mpf(float(v)) for v in ft]
    # Gram matrix and Cholesky (leading k x k block of L is the Cholesky factor of the leading block of G)
    G = [[mp.fdot([B[i][a] for i in range(n)], [B[i][b] for i in range(n)]) for b in range(a + 1)] for a in range(K)]
    L = [[mp.mpf(0)] * K for _ in range(K)]
    for a in range(K):
        for b in range(a + 1):
            s = G[a][b] - mp.fdot(L[a][:b], L[b][:b])
            L[a][b] = mp.sqrt(s) if a == b else s / L[b][b]
    # Z = L^{-1} B^T, column by column (z_i for data point i)
    Z = []
    for i in range(n):
        z = [mp.mpf(0)] * K
        for a in range(K):
            z[a] = (B[i][a] - mp.fdot(L[a][:a], z[:a])) / L[a][a]
        Z.append(z)
    c = [mp.fdot([Z[i][a] for i in range(n)], Y) for a in range(K)]
    fitted = [mp.mpf(0)] * n
    lev = [mp.mpf(0)] * n
    res = []
    for m in range(m_max + 1):
        k = 2 * m + 1
        for a in ([0] if m == 0 else [k - 2, k - 1]):
            for i in range(n):
                fitted[i] += Z[i][a] * c[a]
                lev[i] += Z[i][a] ** 2
        r = [Y[i] - fitted[i] for i in range(n)]
        one_minus_h = [1 - lev[i] for i in range(n)]
        train_mse = mp.fsum(v * v for v in r) / n
        loo = mp.fsum((r[i] / one_minus_h[i]) ** 2 for i in range(n)) / n
        # coefficients: L_k^T beta = c_k
        beta = [mp.mpf(0)] * k
        for a in range(k - 1, -1, -1):
            beta[a] = (c[a] - mp.fsum(L[b][a] * beta[b] for b in range(a + 1, k))) / L[a][a]
        risk = mp.fsum((mp.fdot(Bt[t][:k], beta) - FT[t]) ** 2 for t in range(N_TEST)) / N_TEST
        res.append(dict(m=m, dof=k, train_mse=train_mse, loo=loo, min_1mh=min(one_minus_h), risk=risk))
    return res


def selections(res, n):
    p = [mp.mpf(r["dof"]) / n for r in res]
    crit = {"fpe": [r["train_mse"] * (1 + q) / (1 - q) for r, q in zip(res, p)],
            "gcv": [r["train_mse"] / (1 - q) ** 2 for r, q in zip(res, p)],
            "vc": [r["train_mse"] * vc_penalty(q, n) for r, q in zip(res, p)],
            "cv": [r["loo"] if r["min_1mh"] >= LOO_TOL else mp.inf for r in res],
            "cv_exact_no_tolerance": [r["loo"] for r in res],
            "oracle": [r["risk"] for r in res]}
    return {k: argmin_finite(v) for k, v in crit.items()}, crit


def production_fits(key, rep, m_max):
    """Candidate-level double-precision fits of the production pipeline (the object being validated)."""
    import problem1_model_selection as p1
    from trig_basis import OrthonormalTrigBasis
    global _BASIS
    if _BASIS.get(m_max) is None:
        _BASIS[m_max] = OrthonormalTrigBasis(m_max)
    basis = _BASIS[m_max]
    x, y, xt, ft = data(key, rep)
    fits = p1.fit_all_models(basis.design(x, m_max), y, basis.design(xt, m_max), m_max)
    fits["risk"] = [float(np.mean((pr - ft) ** 2)) for pr in fits["pred_test"]]
    return fits


_BASIS = {}


def rel(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(abs(b), 1e-300)


def validate_rep(args):
    key, rep, saved = args
    n = SCEN[key]["n"]
    m_max = (n // 2 - 1) // 2
    t0 = time.time()
    res = oracle(key, rep, m_max, DPS[n])
    sel, crit = selections(res, n)
    prod = production_fits(key, rep, m_max)
    row = dict(scenario=key, rep=rep)
    for meth in ("fpe", "gcv", "vc", "cv", "oracle"):
        row[f"{meth}_m_saved"] = saved[meth]["m"]
        row[f"{meth}_m_exact"] = sel[meth]
        row[f"{meth}_risk_relerr"] = rel(saved[meth]["risk"], res[saved[meth]["m"]]["risk"])
        row[f"{meth}_trainmse_relerr"] = rel(saved[meth]["train_mse"], res[saved[meth]["m"]]["train_mse"])
    row["cv_m_exact_no_tolerance"] = sel["cv_exact_no_tolerance"]
    row["n_loo_excluded_by_tolerance"] = sum(r["min_1mh"] < LOO_TOL for r in res)
    finite_loo = [i for i, v in enumerate(prod["loo"]) if math.isfinite(v)]
    row["max_cand_trainmse_relerr"] = max(rel(prod["train_mse"][i], res[i]["train_mse"]) for i in range(m_max + 1))
    row["max_cand_risk_relerr"] = max(rel(prod["risk"][i], res[i]["risk"]) for i in range(m_max + 1))
    row["max_cand_loo_relerr_where_finite"] = max(rel(prod["loo"][i], res[i]["loo"]) for i in finite_loo)
    row["prod_loo_exclusions_match_exact_rule"] = [not math.isfinite(v) for v in prod["loo"]] == [r["min_1mh"] < LOO_TOL for r in res]
    row["max_risk_exact"] = float(max(r["risk"] for r in res))
    row["seconds"] = round(time.time() - t0, 2)
    return row


def dps_check(key, rep):
    """Same oracle at DPS and DPS + 120 digits: maximum relative change of every candidate quantity."""
    n = SCEN[key]["n"]
    m_max = (n // 2 - 1) // 2
    a = oracle(key, rep, m_max, DPS[n])
    b = oracle(key, rep, m_max, DPS[n] + 120)
    return dict(scenario=key, rep=rep, dps=DPS[n], dps_high=DPS[n] + 120,
                max_relchange=max(rel(ra[q], rb[q]) for ra, rb in zip(a, b) for q in ("train_mse", "loo", "risk")))


def counterexample(key, rep, dps=300):
    """Withdrawn extended range (DoF up to n - 2): float64 production fit versus exact raw-basis fit."""
    import problem1_model_selection as p1
    from trig_basis import OrthonormalTrigBasis
    n = SCEN[key]["n"]
    m_full = (n - 3) // 2
    res = oracle(key, rep, m_full, dps)
    x, y, xt, ft = data(key, rep)
    basis = OrthonormalTrigBasis(m_full)
    prod = p1.fit_all_models(basis.design(x, m_full), y, basis.design(xt, m_full), m_full)
    fpe_float = [p1.penalty_fpe((2 * m + 1) / n) * prod["train_mse"][m] if prod["ok"][m] else math.inf for m in range(m_full + 1)]
    sel, _ = selections(res, n)
    m_f = p1.select_min(fpe_float)
    risk_f = float(np.mean((prod["pred_test"][m_f] - ft) ** 2))
    return dict(scenario=key, rep=rep, dps=dps, float64_fpe_selected_dof=2 * m_f + 1, exact_fpe_selected_dof=2 * sel["fpe"] + 1,
                dof_checked=2 * m_f + 1, float64_train_mse=prod["train_mse"][m_f], exact_train_mse=float(res[m_f]["train_mse"]),
                float64_risk=risk_f, exact_risk=float(res[m_f]["risk"]),
                primary_range_selections_exact={k: 2 * v + 1 for k, v in selections(res[: (n // 2 - 1) // 2 + 1], n)[0].items()})


DEFAULT_SAVED = HERE / "results" / "problem1" / "problem1_replications.csv"
PRECISION_TOL = 1e-12


def load_saved(path=DEFAULT_SAVED):
    saved = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            saved.setdefault((r["scenario"], int(r["rep"])), {})[r["method"]] = dict(m=int(r["m"]), risk=float(r["risk"]),
                                                                                 train_mse=float(r["train_mse"]))
    return saved


def check_invariants(summary, scenarios):
    """List of failed invariants (empty if the validation passes)."""
    failures = []
    for k in scenarios:
        v = summary[k]
        for meth, cnt in v["selection_mismatches"].items():
            if cnt:
                failures.append(f"{k}: {cnt} {meth} selection(s) differ from exact arithmetic")
        if v["cv_selection_changes_if_tolerance_removed"]:
            failures.append(f"{k}: removing the LOO tolerance changes {v['cv_selection_changes_if_tolerance_removed']} CV selection(s)")
        if not v["production_exclusions_match_exact_rule_in_all_reps"]:
            failures.append(f"{k}: production LOO exclusions do not follow the exact tolerance rule")
    for c in summary.get("precision_checks", []):
        if not c["max_relchange"] <= PRECISION_TOL:
            failures.append(f"{c['scenario']} rep {c['rep']}: result changes by {c['max_relchange']:.3g} at higher precision")
    return failures


def _map(workers, fn, jobs, star=False):
    if workers <= 1:
        return [fn(*j) if star else fn(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.starmap(fn, jobs) if star else pool.map(fn, jobs, chunksize=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="*", default=list(SCEN))
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--dps-check", type=int, default=8, help="realizations per scenario re-run at higher precision")
    ap.add_argument("--outdir", type=Path, default=HERE / "results" / "problem1")
    ap.add_argument("--saved", type=Path, default=DEFAULT_SAVED, help="saved production replications CSV to validate")
    ap.add_argument("--no-counterexamples", action="store_true", help="skip the withdrawn-range counterexamples")
    args = ap.parse_args(argv)
    saved = load_saved(args.saved)
    t0 = time.time()
    jobs = [(k, r, saved[(k, r)]) for k in args.scenarios for r in range(args.reps)]
    rows = _map(args.workers, validate_rep, jobs)
    # precision check on the realizations with the largest exact risk (the hardest tail cases) of each scenario
    hard = []
    for k in args.scenarios:
        rk = sorted((r for r in rows if r["scenario"] == k), key=lambda r: -r["max_risk_exact"])
        hard += [(k, r["rep"]) for r in rk[: args.dps_check]]
    checks = _map(args.workers, dps_check, hard, star=True)
    ce = [] if args.no_counterexamples else _map(args.workers, counterexample, [("sinesq_n100", 224), ("noise_n100", 105)], star=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(args.outdir / "highprecision_validation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {"description": "production double-precision Problem 1 fits versus exact raw-basis least squares (mpmath)",
               "dps": {str(k): v for k, v in DPS.items()}, "loo_tolerance_rule": f"exclude if min(1 - h_ii) < {LOO_TOL}"}
    for k in args.scenarios:
        rk = [r for r in rows if r["scenario"] == k]
        summary[k] = {
            "realizations_validated": len(rk),
            "selection_mismatches": {m: sum(r[f"{m}_m_saved"] != r[f"{m}_m_exact"] for r in rk) for m in ("fpe", "gcv", "vc", "cv", "oracle")},
            "cv_selection_changes_if_tolerance_removed": sum(r["cv_m_exact"] != r["cv_m_exact_no_tolerance"] for r in rk),
            "loo_candidates_excluded_by_tolerance": sum(r["n_loo_excluded_by_tolerance"] for r in rk),
            "production_exclusions_match_exact_rule_in_all_reps": all(r["prod_loo_exclusions_match_exact_rule"] for r in rk),
            "max_selected_risk_relerr": max(max(r[f"{m}_risk_relerr"] for m in ("fpe", "gcv", "vc", "cv")) for r in rk),
            "max_selected_trainmse_relerr": max(max(r[f"{m}_trainmse_relerr"] for m in ("fpe", "gcv", "vc", "cv")) for r in rk),
            "max_candidate_trainmse_relerr": max(r["max_cand_trainmse_relerr"] for r in rk),
            "max_candidate_risk_relerr": max(r["max_cand_risk_relerr"] for r in rk),
            "max_candidate_loo_relerr_where_finite": max(r["max_cand_loo_relerr_where_finite"] for r in rk),
            "rep_with_max_candidate_risk_relerr": max(rk, key=lambda r: r["max_cand_risk_relerr"])["rep"],
        }
    summary["precision_checks"] = checks
    summary["withdrawn_extended_range_counterexamples"] = ce
    failures = check_invariants(summary, args.scenarios)
    summary["invariant_failures"] = failures
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (args.outdir / "highprecision_validation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("precision_checks",)}, indent=2, default=float))
    if failures:
        print("VALIDATION FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print("validation passed: all invariants hold")


if __name__ == "__main__":
    main()
