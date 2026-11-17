"""Homework 2, Problem 1: model selection for trigonometric regression (Cherkassky Sec. 4.4 protocol).

Model:      f_m(x) = b + sum_{i=1}^m [w_i sin(ix) + v_i cos(ix)],   DoF = 2m + 1.
Criteria (Sec. 2.4 and 4.4), each an estimate of prediction risk r(p, n) * R_emp with p = DoF / n:
    fpe : r = (1 + p) / (1 - p)                                  (2.11)
    gcv : r = (1 - p)^(-2)                                       (2.13)
    vc  : r = [1 - sqrt(p - p ln p + ln(n) / (2 n))]_+^(-1)      (4.15), h = DoF
    cv  : leave-one-out cross-validation, (1/n) sum_i (y_i - f^(-i)(x_i))^2   (Sec. 2.4)

Candidates: m = 0, 1, ..., m_max with DoF = 2m + 1 <= n/2 (a conservative implementation choice, see Scenario.m_max).

    python problem1_model_selection.py            # full run, 300 repetitions per scenario
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trig_basis import OrthonormalTrigBasis, raw_design

HERE = Path(__file__).resolve().parent
MASTER_SEED = 20261117
N_REPS = 300
N_TEST = 1000
METHODS = ("fpe", "gcv", "vc", "cv")
RANK_TOL = 1e-10      # safeguard: candidate dropped if some |R_jj| < RANK_TOL * |R_00| (never triggered in the
                      # primary range; NOT sufficient on its own to detect numerical rank loss at larger DoF)
LOO_TOL = 1e-9        # LOO value is excluded as numerically unresolved if 1 - h_ii < LOO_TOL for some i.  The exact
                      # LOO value is still finite (1 - h_ii > 0); the candidate is excluded by tolerance, not undefined.


@dataclass(frozen=True)
class Scenario:
    key: str
    index: int
    n: int
    sigma: float
    target: str            # "zero" or "sin2"
    label: str

    @property
    def m_max(self):
        """Largest candidate m, with DoF = 2m + 1 <= n / 2 (DoF <= 15 for n = 30, <= 49 for n = 100).

        This is a conservative implementation choice, not a requirement of HW2.  It follows the remark in Sec. 4.4 that
        h <= 0.5 n should hold, and it is the range in which the double-precision fits were validated against
        arbitrary-precision raw-basis least squares (validate_problem1_highprecision.py).  A wider range (up to
        DoF = n - 2) was tried in an earlier version and withdrawn: its high-DoF fits were numerically wrong."""
        return (self.n // 2 - 1) // 2

    def f(self, x):
        x = np.asarray(x, dtype=float)
        return np.zeros_like(x) if self.target == "zero" else np.sin(2 * np.pi * x) ** 2


SCENARIOS = (
    Scenario("noise_n30", 0, 30, 1.0, "zero", "Pure noise, n = 30, sigma = 1"),
    Scenario("sinesq_n100", 1, 100, 0.2, "sin2", "Sine-squared, n = 100, sigma = 0.2"),
    Scenario("noise_n100", 2, 100, 1.0, "zero", "Pure noise, n = 100, sigma = 1"),
)
SCENARIO_BY_KEY = {s.key: s for s in SCENARIOS}


# --------------------------------------------------------------------------- criteria (textbook formulas)
def penalty_fpe(p):
    """Akaike's final prediction error, r(p) = (1 + p) / (1 - p); undefined (inf) for p >= 1."""
    return (1.0 + p) / (1.0 - p) if p < 1.0 else math.inf


def penalty_gcv(p):
    """Generalized cross-validation, r(p) = (1 - p)^-2; undefined (inf) for p >= 1."""
    return (1.0 - p) ** -2 if p < 1.0 else math.inf


def vc_denominator(p, n):
    """1 - sqrt(p - p ln p + ln(n) / (2n)), the quantity that must be positive for a finite VC bound."""
    xlogx = p * math.log(p) if p > 0 else 0.0
    return 1.0 - math.sqrt(p - xlogx + math.log(n) / (2.0 * n))


def penalty_vc(p, n):
    """VC penalisation factor (4.15) with h = DoF.  Where the bracket is <= 0 the bound is infinite: returned as inf."""
    d = vc_denominator(p, n)
    return 1.0 / d if d > 0 else math.inf


def estimated_risks(train_mse, dof, n):
    """FPE / GCV / VC estimates of prediction risk for one candidate (R_emp times penalty)."""
    p = dof / n
    return {"fpe": penalty_fpe(p) * train_mse, "gcv": penalty_gcv(p) * train_mse, "vc": penalty_vc(p, n) * train_mse}


def select_min(values):
    """Index of the smallest finite value; exact ties resolved to the smallest index (= lowest complexity).
    Non-finite values (FPE/GCV at p >= 1, an infinite VC bound, a LOO value excluded by tolerance) are never selected."""
    best, arg = math.inf, None
    for i, v in enumerate(values):
        if math.isfinite(v) and v < best:
            best, arg = v, i
    if arg is None:
        raise ValueError("no finite criterion value")
    return arg


# --------------------------------------------------------------------------- least squares (nested QR)
def fit_all_models(phi_train, y, phi_test, m_max):
    """Least-squares fits for m = 0..m_max with one Householder QR of the orthonormalised design.

    Because phi_0..phi_{2m} are nested, the leading k = 2m+1 columns of Q span the same space as the leading
    k columns of the design, so ``fitted_m = Q[:, :k] Q[:, :k]^T y`` is the least-squares fit of model m.
    Returns arrays over m: train MSE, leave-one-out CV MSE (hat-matrix identity), test predictions, admissibility.
    """
    n = len(y)
    q, r = np.linalg.qr(phi_train[:, : 2 * m_max + 1])
    diag = np.abs(np.diag(r))
    qty = q.T @ y
    out = {"train_mse": [], "loo": [], "pred_test": [], "ok": []}
    lev = np.zeros(n)
    for m in range(m_max + 1):
        k = 2 * m + 1
        lev += q[:, k - 1] ** 2 if m == 0 else q[:, k - 2] ** 2 + q[:, k - 1] ** 2
        fitted = q[:, :k] @ qty[:k]
        resid = y - fitted
        ok = bool(diag[:k].min() > RANK_TOL * diag[0])
        beta = np.linalg.solve(r[:k, :k], qty[:k])
        denom = 1.0 - lev
        loo = float(np.mean((resid / denom) ** 2)) if denom.min() > LOO_TOL else math.inf
        out["train_mse"].append(float(np.mean(resid ** 2)))
        out["loo"].append(loo)
        out["pred_test"].append(phi_test[:, :k] @ beta)
        out["ok"].append(ok)
    return out


def loo_bruteforce(phi, y, k):
    """Reference leave-one-out MSE by explicitly refitting n times (used by tests/reference checks)."""
    n = len(y)
    errs = []
    for i in range(n):
        keep = np.arange(n) != i
        beta, *_ = np.linalg.lstsq(phi[keep, :k], y[keep], rcond=None)
        errs.append(y[i] - phi[i, :k] @ beta)
    return float(np.mean(np.square(errs)))


# --------------------------------------------------------------------------- one realization / one scenario
def make_rngs(scenario, rep, master_seed=MASTER_SEED):
    """Independent streams for training and test data of (scenario, repetition)."""
    train_ss, test_ss = np.random.SeedSequence([master_seed, scenario.index, rep]).spawn(2)
    return np.random.default_rng(train_ss), np.random.default_rng(test_ss)


def run_replication(scenario, rep, basis, n_test=N_TEST, master_seed=MASTER_SEED):
    rng_tr, rng_te = make_rngs(scenario, rep, master_seed)
    n, m_max = scenario.n, scenario.m_max
    x = rng_tr.uniform(0.0, 1.0, n)
    y = scenario.f(x) + scenario.sigma * rng_tr.standard_normal(n)
    xt = rng_te.uniform(0.0, 1.0, n_test)
    ft = scenario.f(xt)
    yt = ft + scenario.sigma * rng_te.standard_normal(n_test)

    fits = fit_all_models(basis.design(x, m_max), y, basis.design(xt, m_max), m_max)
    dofs = [2 * m + 1 for m in range(m_max + 1)]
    risk_clean = [float(np.mean((p - ft) ** 2)) for p in fits["pred_test"]]
    risk_noisy = [float(np.mean((p - yt) ** 2)) for p in fits["pred_test"]]
    est = {k: [] for k in ("fpe", "gcv", "vc")}
    for mse, dof, ok in zip(fits["train_mse"], dofs, fits["ok"]):
        e = estimated_risks(mse, dof, n)
        for k in est:
            est[k].append(e[k] if ok else math.inf)
    est["cv"] = [v if ok else math.inf for v, ok in zip(fits["loo"], fits["ok"])]

    rows = []
    for name in METHODS:
        m = select_min(est[name])
        rows.append(dict(scenario=scenario.key, rep=rep, method=name, m=m, dof=dofs[m], train_mse=fits["train_mse"][m],
                         risk=risk_clean[m], test_mse_noisy=risk_noisy[m], criterion=est[name][m]))
    m_or = int(np.argmin(risk_clean))
    rows.append(dict(scenario=scenario.key, rep=rep, method="oracle", m=m_or, dof=dofs[m_or], train_mse=fits["train_mse"][m_or],
                     risk=risk_clean[m_or], test_mse_noisy=risk_noisy[m_or], criterion=math.nan))
    diag = dict(n_inadmissible=int(sum(not ok for ok in fits["ok"])),
                n_vc_infinite=int(sum(not math.isfinite(penalty_vc(d / n, n)) for d in dofs)),
                n_loo_excluded_by_tolerance=int(sum(not math.isfinite(v) for v in fits["loo"])))
    return rows, diag


def run_scenario(scenario, n_reps=N_REPS, basis=None, master_seed=MASTER_SEED, n_test=N_TEST):
    basis = basis or OrthonormalTrigBasis(scenario.m_max)
    rows = []
    diag = dict(candidates_per_rep=scenario.m_max + 1, n_inadmissible=0, n_vc_infinite=0, n_loo_excluded_by_tolerance=0)
    for rep in range(n_reps):
        r, d = run_replication(scenario, rep, basis, n_test, master_seed)
        rows += r
        for k, v in d.items():
            diag[k] += v
    return rows, diag


# --------------------------------------------------------------------------- summaries
PCTS = (5, 25, 50, 75, 95)


def summarize(rows, scenario):
    """Per-method percentile summaries, boundary/degeneracy counts and paired comparisons against VC."""
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    max_dof = 2 * scenario.m_max + 1
    vc_risk = np.array([r["risk"] for r in by["vc"]])
    out = []
    for method in (*METHODS, "oracle"):
        rs = by[method]
        risk = np.array([r["risk"] for r in rs])
        noisy = np.array([r["test_mse_noisy"] for r in rs])
        dof = np.array([r["dof"] for r in rs])
        fit = np.array([r["train_mse"] for r in rs])
        rec = dict(scenario=scenario.key, max_dof=max_dof, method=method, n_reps=len(rs))
        for q, v in zip(PCTS, np.percentile(risk, PCTS)):
            rec[f"risk_p{q}"] = float(v)
        for q, v in zip(PCTS, np.percentile(dof, PCTS)):
            rec[f"dof_p{q}"] = float(v)
        rec["risk_mean"] = float(risk.mean())
        rec["risk_geomean"] = float(np.exp(np.mean(np.log(risk))))
        rec["test_mse_noisy_median"] = float(np.median(noisy))
        rec["fit_mse_median"] = float(np.median(fit))
        rec["dof_mean"] = float(dof.mean())
        rec["frac_dof_1"] = float(np.mean(dof == 1))
        rec["frac_dof_max"] = float(np.mean(dof == max_dof))
        rec["frac_risk_below_vc"] = float(np.mean(risk < vc_risk)) if method != "vc" else math.nan
        rec["frac_risk_above_vc"] = float(np.mean(risk > vc_risk)) if method != "vc" else math.nan
        out.append(rec)
    return out


def penalty_table(ns=(30, 100), dof_max_by_n=None):
    """Penalty factors as functions of (DoF, n) only (no fitting); listed up to DoF = n - 2 to show where VC becomes infinite."""
    rows = []
    for n in ns:
        top = dof_max_by_n[n] if dof_max_by_n else n - 2
        for dof in range(1, top + 1, 2):
            p = dof / n
            d = vc_denominator(p, n)
            rows.append(dict(n=n, dof=dof, p=p, fpe=penalty_fpe(p), gcv=penalty_gcv(p), vc_denominator=d,
                             vc=penalty_vc(p, n)))
    return rows


def raw_conditioning_table(basis_by_n, n_draws=50):
    """Why the prescribed raw columns cannot be used directly: condition number and numerical rank in float64."""
    rows = []
    for sc in SCENARIOS:
        if sc.key == "noise_n100":
            continue  # same n and design as sinesq_n100
        basis = basis_by_n[sc.key]
        for m in range(0, sc.m_max + 1):
            conds_raw, ranks_raw, conds_orth = [], [], []
            for rep in range(n_draws):
                rng_tr, _ = make_rngs(sc, rep)
                x = rng_tr.uniform(0.0, 1.0, sc.n)
                s = np.linalg.svd(raw_design(x, m), compute_uv=False)
                conds_raw.append(s[0] / s[-1])
                ranks_raw.append(int((s > s[0] * np.finfo(float).eps * sc.n).sum()))
                so = np.linalg.svd(basis.design(x, m), compute_uv=False)
                conds_orth.append(so[0] / so[-1])
            rows.append(dict(n=sc.n, m=m, dof=2 * m + 1, raw_cond_median=float(np.median(conds_raw)),
                             raw_cond_max=float(np.max(conds_raw)), raw_min_numerical_rank=int(min(ranks_raw)),
                             orthonormal_cond_median=float(np.median(conds_orth)),
                             orthonormal_cond_max=float(np.max(conds_orth))))
    return rows


# --------------------------------------------------------------------------- figures
# Categorical slots 1-4 of the course-neutral palette; identity is also carried by the x tick labels.
COLORS = {"fpe": "#2a78d6", "gcv": "#eb6834", "vc": "#1baf7a", "cv": "#6250d6"}


def _boxpanel(ax, data_by_method, ylabel, log=False, ylim=None, integer=False):
    import matplotlib.colors as mc
    pos = np.arange(1, len(METHODS) + 1)
    bp = ax.boxplot([data_by_method[m] for m in METHODS], positions=pos, whis=(5, 95), showfliers=False, widths=0.6,
                    patch_artist=True, medianprops=dict(color="#0b0b0b", linewidth=1.6),
                    whiskerprops=dict(color="#52514e", linewidth=1.0), capprops=dict(color="#52514e", linewidth=1.0),
                    boxprops=dict(linewidth=1.0))
    for patch, m in zip(bp["boxes"], METHODS):
        patch.set_facecolor(mc.to_rgba(COLORS[m], 0.35))
        patch.set_edgecolor(COLORS[m])
    ax.set_xticks(pos, METHODS)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    if integer:
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color="#e3e3e0", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _collect(rows, key):
    out = {}
    for r in rows:
        if r["method"] in METHODS:
            out.setdefault(r["method"], []).append(r[key])
    return out


def _save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def make_figures(all_rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "figure.dpi": 150,
                         "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    paths = []

    # Fig. 4.10 analogue: pure noise, n = 30
    rows = all_rows["noise_n30"]
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.0), constrained_layout=True)
    _boxpanel(axes[0], _collect(rows, "risk"), "Risk (MSE)", log=True)
    _boxpanel(axes[1], _collect(rows, "dof"), "Degrees of freedom", integer=True)
    axes[1].set_ylim(bottom=0)
    axes[0].set_title("Pure Gaussian noise, n = 30, $\\sigma$ = 1")
    paths.append(_save(fig, outdir / "fig_4_10_noise_n30.png"))

    # Fig. 4.11 analogue: n = 100, (a) sine-squared, (b) pure noise
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.0), constrained_layout=True)
    for col, key, title in ((0, "sinesq_n100", "(a) Sine-squared, $\\sigma$ = 0.2"), (1, "noise_n100", "(b) Pure noise, $\\sigma$ = 1")):
        _boxpanel(axes[0, col], _collect(all_rows[key], "risk"), "Risk (MSE)", log=True)
        _boxpanel(axes[1, col], _collect(all_rows[key], "dof"), "Degrees of freedom", integer=True)
        axes[1, col].set_ylim(bottom=0)
        axes[0, col].set_title(f"{title}, n = 100")
    paths.append(_save(fig, outdir / "fig_4_11_n100.png"))

    return paths


# --------------------------------------------------------------------------- IO
def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=N_REPS)
    ap.add_argument("--outdir", type=Path, default=HERE / "results" / "problem1")
    args = ap.parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    basis_cache = {}
    all_rows, summaries, diagnostics = {}, [], {}
    for sc in SCENARIOS:
        if sc.m_max not in basis_cache:
            basis_cache[sc.m_max] = OrthonormalTrigBasis(sc.m_max)
        rows, diag = run_scenario(sc, args.reps, basis_cache[sc.m_max])
        all_rows[sc.key] = rows
        summaries += summarize(rows, sc)
        diagnostics[sc.key] = dict(n=sc.n, sigma=sc.sigma, m_max=sc.m_max, max_dof=2 * sc.m_max + 1, n_reps=args.reps, **diag)
        print(f"{sc.key}: done ({time.time() - t0:.0f}s)", flush=True)

    flat = [r for sc in SCENARIOS for r in all_rows[sc.key]]
    write_csv(args.outdir / "problem1_replications.csv", flat,
              ["scenario", "rep", "method", "m", "dof", "train_mse", "risk", "test_mse_noisy", "criterion"])
    write_csv(args.outdir / "problem1_summary.csv", summaries)
    write_csv(args.outdir / "penalty_factors.csv", penalty_table())
    write_csv(args.outdir / "raw_basis_conditioning.csv",
              raw_conditioning_table({s.key: basis_cache[s.m_max] for s in SCENARIOS}))
    figs = make_figures(all_rows, args.outdir)
    meta = dict(master_seed=MASTER_SEED, n_reps=args.reps, n_test=N_TEST, rank_tol=RANK_TOL, loo_tol=LOO_TOL,
                candidate_range="DoF = 2m + 1 <= n/2 (conservative implementation choice; validated range)",
                seed_rule="SeedSequence([master_seed, scenario_index, rep]).spawn(2) -> (training stream, test stream)",
                scenarios=diagnostics, figures=[p.name for p in figs],
                runtime_seconds=round(time.time() - t0, 1))
    (args.outdir / "problem1_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote results to {args.outdir}")


if __name__ == "__main__":
    main()
