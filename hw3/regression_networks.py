"""Problem 3: RBF (Example 6.3) and MLP (Example 6.1) regression of a noisy sine-squared target.

Data (Example 6.1): n = 30, x ~ U[0, 1], y = sin^2(2 pi x) + noise, noise ~ N(0, 0.1^2). The textbook's
realization was not supplied, so one training set is drawn with DATA_SEED = 0 and shared by all 12 models.

RBF network, m Gaussian units (Example 6.3 two-stage procedure)
    f(x) = w0 + sum_j w_j exp(-(x - c_j)^2 / (2 s^2)),   one common width s for all units.
    1. centers c_j: k-means on the training inputs (scikit-learn KMeans, 10 k-means++ starts, random_state 0);
    2. width s: leave-one-out CV over a fixed log grid of 26 values from 10^-2.5 (~0.003) to 1. In each fold the
       held-out point is excluded from the k-means centers and from the least-squares weights; its prediction
       error then contributes to the LOO score used to choose s. (5-fold CV would leave 24 points per fold,
       too few for 25 distinct k-means centers.)
    3. weights w: truncated-SVD least squares (singular values below 1e-10 * largest treated as zero; the
       numerical rank is recorded). Finally centers and weights are refit on all 30 points with the chosen s.

    Two width-selection conventions are reported (they share the same folds, centers and LOO scores):
    * primary ("ordinary"): the width with the smallest LOO MSE, whatever the numerical rank of the design;
    * comparison ("full-rank"): only widths whose design [1, phi_1..phi_m] has full numerical rank m + 1 in
      every fold are admissible. This gate is an extra implementation constraint, not a textbook requirement;
      it was introduced after the first run and is kept only as a comparison experiment.
    Ties go to the larger width in both conventions.

MLP network, m tanh hidden units, linear output (Example 6.1)
    f(x) = v0 + sum_j v_j tanh(a_j z + b_j), z = (x - mean(x_train)) / std(x_train).
    Objective: training MSE only (no weight decay, no early stopping). Gradients come from backpropagation
    (backprop.py, loss = "mse"); the weights are updated with scipy's L-BFGS-B (no bounds) with stopping limits
    maxiter 10000, maxfun 50000, gtol 1e-8 (largest projected-gradient component) and ftol 1e-12 (relative
    decrease of the objective). Ten random initializations per m
    (a, b ~ N(0, 1); v ~ N(0, 1/m); v0 = mean(y_train)); the restart with the lowest observed training MSE is
    kept. It is the best solution found within the budget, not a certified optimum.

Evaluation only (never used to fit or select anything): MSE against the noise-free target on 1001 equally
spaced points in [0, 1].  ``python regression_networks.py`` writes results/problem3/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans

import backprop

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "problem3"

N_TRAIN, NOISE_SD, DATA_SEED = 30, 0.1, 0
M_VALUES = (2, 5, 10, 15, 20, 25)
GRID = np.linspace(0.0, 1.0, 1001)

KMEANS_SEED, KMEANS_INIT = 0, 10
WIDTH_GRID = np.logspace(-2.5, 0.0, 26)
RCOND = 1e-10

MLP_SEED, MLP_RESTARTS = 0, 10
LBFGS = {"maxiter": 10000, "maxfun": 50000, "gtol": 1e-8, "ftol": 1e-12}


def target(x):
    return np.sin(2 * np.pi * x) ** 2


def make_data(n: int = N_TRAIN, sd: float = NOISE_SD, seed: int = DATA_SEED):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = target(x) + rng.normal(0.0, sd, n)
    return x, y


# ----------------------------------------------------------------------------------------------- RBF
def kmeans_centers(x: np.ndarray, m: int) -> np.ndarray:
    km = KMeans(n_clusters=m, n_init=KMEANS_INIT, random_state=KMEANS_SEED).fit(x.reshape(-1, 1))
    return np.sort(km.cluster_centers_.ravel())


def rbf_design(x: np.ndarray, centers: np.ndarray, width: float) -> np.ndarray:
    phi = np.exp(-((x[:, None] - centers[None, :]) ** 2) / (2.0 * width ** 2))
    return np.column_stack([np.ones(len(x)), phi])


def rbf_weights(x, y, centers, width):
    """Least-squares output weights and the numerical rank of the design matrix."""
    w, _, rank, _ = np.linalg.lstsq(rbf_design(x, centers, width), y, rcond=RCOND)
    return w, int(rank)


def rbf_loo_curve(x: np.ndarray, y: np.ndarray, m: int, widths=WIDTH_GRID):
    """LOO MSE for every width. Centers are re-estimated inside each fold from the training part only."""
    n = len(x)
    sq_err = np.zeros((len(widths), n))
    min_rank = np.full(len(widths), m + 1)
    for i in range(n):
        keep = np.arange(n) != i
        centers = kmeans_centers(x[keep], m)
        for k, s in enumerate(widths):
            w, rank = rbf_weights(x[keep], y[keep], centers, s)
            sq_err[k, i] = (rbf_design(x[i:i + 1], centers, s) @ w - y[i])[0] ** 2
            min_rank[k] = min(min_rank[k], rank)
    return sq_err.mean(axis=1), min_rank


def select_width(loo: np.ndarray, admissible=None, widths=WIDTH_GRID) -> int:
    if admissible is None:
        admissible = np.ones(len(loo), bool)
    if not admissible.any():
        raise RuntimeError("no width gives a full-rank RBF design in every fold")
    finite = np.where(np.isfinite(loo) & admissible, loo, np.inf)
    best = finite.min()
    ties = np.flatnonzero(finite <= best * (1 + 1e-12))
    return int(ties[np.argmax(widths[ties])])


def design_diagnostics(x, centers, width):
    """Raw condition number and condition number of the directions kept by the SVD cut-off."""
    sv = np.linalg.svd(rbf_design(x, centers, width), compute_uv=False)
    kept = sv[sv > RCOND * sv[0]]
    return float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"), float(kept[0] / kept[-1])


def _final_rbf(x, y, m, k):
    centers = kmeans_centers(x, m)
    s = WIDTH_GRID[k]
    w, rank = rbf_weights(x, y, centers, s)
    cond_raw, cond_kept = design_diagnostics(x, centers, s)
    return {"width_index": k, "width": float(s), "centers": centers, "weights": w, "rank": rank,
            "coef_norm": float(np.linalg.norm(w)), "cond_raw": cond_raw, "cond_kept": cond_kept,
            "predict": lambda t: rbf_design(np.asarray(t, float), centers, s) @ w}


def fit_rbf(x, y, m):
    """LOO curve once; then the primary (ordinary) and the comparison (full-rank) width choices."""
    loo, min_rank = rbf_loo_curve(x, y, m)
    full_rank = min_rank == m + 1
    return {"loo_curve": loo, "loo_min_rank": min_rank, "admissible": full_rank,
            "ordinary": _final_rbf(x, y, m, select_width(loo)),
            "full_rank": _final_rbf(x, y, m, select_width(loo, full_rank))}


# ----------------------------------------------------------------------------------------------- MLP


def _shapes(m):
    return [("W1", (m, 1)), ("b1", (m,)), ("W2", (1, m)), ("b2", (1,))]


def pack(params, m):
    return np.concatenate([params[k].ravel() for k, _ in _shapes(m)])


def unpack(theta, m):
    out, i = {}, 0
    for k, shape in _shapes(m):
        size = int(np.prod(shape))
        out[k] = theta[i:i + size].reshape(shape)
        i += size
    return out


def fit_mlp(x, y, m, restarts: int = MLP_RESTARTS, seed: int = MLP_SEED):
    mu, sd = x.mean(), x.std()
    Z, Y = ((x - mu) / sd).reshape(-1, 1), y.reshape(-1, 1)

    def objective(theta):
        value, grads = backprop.loss_and_grad(unpack(theta, m), Z, Y, hidden="tanh", loss="mse")
        return value, pack(grads, m)

    runs = []
    for r in range(restarts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, m, r]))
        p0 = {"W1": rng.normal(0, 1, (m, 1)), "b1": rng.normal(0, 1, m),
              "W2": rng.normal(0, 1 / np.sqrt(m), (1, m)), "b2": np.array([y.mean()])}
        res = minimize(objective, pack(p0, m), jac=True, method="L-BFGS-B", options=LBFGS)
        runs.append({"restart": r, "train_mse": float(res.fun), "success": bool(res.success), "nit": int(res.nit),
                     "message": str(res.message), "max_abs_grad": float(np.max(np.abs(res.jac))), "theta": res.x})
    best = min(runs, key=lambda run: run["train_mse"])
    params = unpack(best["theta"], m)
    return {"best": best, "runs": runs, "params": params,
            "predict": lambda t: backprop.predict(params, ((np.asarray(t, float) - mu) / sd).reshape(-1, 1),
                                                  "tanh", "mse").ravel()}


# ----------------------------------------------------------------------------------------------- output
def plot_fits(x, y, panels, styles, title, path, ylim):
    """panels: [(m, [curve, ...])]; styles: [(label, color, linestyle, linewidth), ...] one per curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    for ax, (m, curves) in zip(axes.ravel(), panels):
        ax.plot(GRID, target(GRID), color="k", lw=1.6, label="true $\\sin^2(2\\pi x)$")
        notes = []
        for curve, (label, color, ls, lw) in zip(curves, styles):
            ax.plot(GRID, curve, color=color, lw=lw, ls=ls, label=label)
            lo, hi = curve.min(), curve.max()
            if lo < ylim[0] or hi > ylim[1]:
                prefix = f"{label.split(' LOO')[0]}: " if len(styles) > 1 else ""
                notes.append((f"{prefix}clipped, range [{lo:.2f}, {hi:.2f}]", color))
        ax.scatter(x, y, s=18, facecolors="none", edgecolors="#1f4e9c", lw=1.0, label="training data (n = 30)")
        for i, (text, color) in enumerate(notes):
            ax.text(0.03, 0.04 + 0.11 * i, text, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
                    color=color, bbox={"facecolor": "white", "edgecolor": color, "alpha": 0.95, "pad": 2})
        ax.set_title(f"m = {m} hidden units", fontsize=11)
        ax.set_ylim(*ylim)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x, y = make_data()
    with open(OUT_DIR / "training_data.csv", "w", newline="") as f:
        csv.writer(f).writerows([["x", "y"]] + [[f"{a:.10f}", f"{b:.10f}"] for a, b in zip(x, y)])

    f_true = target(GRID)
    rows, rbf_curves, rbf_fr_curves, mlp_curves, cv_rows, mlp_runs = [], [], [], [], [], []
    for m in M_VALUES:
        rbf = fit_rbf(x, y, m)
        mlp = fit_mlp(x, y, m)
        primary, gated = rbf["ordinary"], rbf["full_rank"]
        rc, rfc, mc = primary["predict"](GRID), gated["predict"](GRID), mlp["predict"](GRID)
        rbf_curves.append((m, rc))
        rbf_fr_curves.append((m, rfc))
        mlp_curves.append((m, mc))
        for s, v, rk in zip(WIDTH_GRID, rbf["loo_curve"], rbf["loo_min_rank"]):
            cv_rows.append([m, f"{s:.6g}", f"{v:.6g}", int(rk), bool(rk == m + 1)])
        for run in mlp["runs"]:
            mlp_runs.append([m, run["restart"], f"{run['train_mse']:.6g}", run["success"], run["nit"],
                             f"{run['max_abs_grad']:.2e}", run["message"]])
        row = {"m": m}
        for tag, fit, curve in (("rbf", primary, rc), ("rbf_fr", gated, rfc)):
            k = fit["width_index"]
            row.update({
                f"{tag}_width": fit["width"], f"{tag}_width_at_grid_edge": k in (0, len(WIDTH_GRID) - 1),
                f"{tag}_loo_mse": float(rbf["loo_curve"][k]), f"{tag}_min_fold_rank": int(rbf["loo_min_rank"][k]),
                f"{tag}_rank": fit["rank"], f"{tag}_params": m + 1,
                f"{tag}_train_mse": float(np.mean((fit["predict"](x) - y) ** 2)),
                f"{tag}_grid_mse": float(np.mean((curve - f_true) ** 2)),
                f"{tag}_coef_norm": fit["coef_norm"], f"{tag}_cond_raw": fit["cond_raw"],
                f"{tag}_cond_kept": fit["cond_kept"],
                f"{tag}_curve_min": float(curve.min()), f"{tag}_curve_max": float(curve.max())})
        row["rbf_fr_largest_admissible_width"] = float(WIDTH_GRID[rbf["admissible"]].max())
        rows.append(row)
        row.update({
            "mlp_train_mse": mlp["best"]["train_mse"],
            "mlp_grid_mse": float(np.mean((mc - f_true) ** 2)),
            "mlp_best_restart": mlp["best"]["restart"], "mlp_best_success": mlp["best"]["success"],
            "mlp_best_nit": mlp["best"]["nit"], "mlp_best_max_abs_grad": mlp["best"]["max_abs_grad"],
            "mlp_restarts_converged": sum(r["success"] for r in mlp["runs"]),
            "mlp_max_abs_hidden_weight": float(np.max(np.abs(mlp["params"]["W1"]))),
            "mlp_max_abs_output_weight": float(np.max(np.abs(mlp["params"]["W2"]))),
            "mlp_curve_min": float(mc.min()), "mlp_curve_max": float(mc.max()),
            "mlp_params": 3 * m + 1,
        })
        r = rows[-1]
        print(f"m={m:2d} RBF s={r['rbf_width']:.4f} LOO={r['rbf_loo_mse']:.6g} rank={r['rbf_rank']}/{m + 1} "
              f"grid={r['rbf_grid_mse']:.6g} |w|={r['rbf_coef_norm']:.3g} | full-rank s={r['rbf_fr_width']:.4f} "
              f"LOO={r['rbf_fr_loo_mse']:.6g} grid={r['rbf_fr_grid_mse']:.6g} |w|={r['rbf_fr_coef_norm']:.3g}")
        print(f"      MLP train={r['mlp_train_mse']:.4f} "
              f"grid={r['mlp_grid_mse']:.4f} conv={r['mlp_restarts_converged']}/{MLP_RESTARTS} "
              f"range RBF[{r['rbf_curve_min']:.2f},{r['rbf_curve_max']:.2f}] MLP[{r['mlp_curve_min']:.2f},{r['mlp_curve_max']:.2f}]")

    with open(OUT_DIR / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT_DIR / "rbf_loo_curves.csv", "w", newline="") as f:
        csv.writer(f).writerows([["m", "width", "loo_mse", "min_rank_over_folds", "admissible"]] + cv_rows)
    with open(OUT_DIR / "mlp_restarts.csv", "w", newline="") as f:
        csv.writer(f).writerows([["m", "restart", "train_mse", "success", "iterations", "max_abs_grad", "message"]]
                                + mlp_runs)
    curves = np.column_stack([GRID, f_true] + [c for _, c in rbf_curves] + [c for _, c in rbf_fr_curves]
                             + [c for _, c in mlp_curves])
    header = ",".join(["x", "true"] + [f"rbf_m{m}" for m in M_VALUES] + [f"rbf_fr_m{m}" for m in M_VALUES]
                      + [f"mlp_m{m}" for m in M_VALUES])
    np.savetxt(OUT_DIR / "fitted_curves.csv", curves, delimiter=",", header=header, comments="", fmt="%.8f")
    meta = {"n": N_TRAIN, "noise_sd": NOISE_SD, "data_seed": DATA_SEED, "m_values": list(M_VALUES),
            "eval_grid": "1001 equally spaced points on [0, 1]",
            "rbf": {"width_grid": [float(s) for s in WIDTH_GRID], "cv": "leave-one-out (29 training points per fold)",
                    "primary_selection": "ordinary LOO: smallest LOO MSE (columns rbf_*)",
                    "comparison_selection": "full-rank gate: design rank m+1 in every fold (columns rbf_fr_*)",
                    "kmeans": {"n_init": KMEANS_INIT, "random_state": KMEANS_SEED}, "lstsq_rcond": RCOND},
            "mlp": {"hidden": "tanh", "output": "linear", "optimizer": "L-BFGS-B with backprop gradients",
                    "options": LBFGS, "restarts": MLP_RESTARTS, "seed": MLP_SEED, "selection": "lowest training MSE"},
            "results": rows}
    (OUT_DIR / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")

    ylim = (-0.5, 1.5)    # fixed for all 12 panels; a curve leaving this window is flagged in its panel
    plot_fits(x, y, [(m, [a, b]) for (m, a), (_, b) in zip(rbf_curves, rbf_fr_curves)],
              [("ordinary LOO (primary)", "#d62728", "--", 1.8), ("full-rank LOO (comparison)", "#e69f00", "-", 1.1)],
              "RBF networks (k-means centers, width by LOO CV, truncated-SVD least-squares weights)",
              OUT_DIR / "rbf_fits.png", ylim)
    plot_fits(x, y, [(m, [c]) for m, c in mlp_curves], [("fitted model", "#d62728", "--", 1.6)],
              "MLP networks (tanh hidden units, linear output; lowest observed training MSE of 10 restarts)",
              OUT_DIR / "mlp_fits.png", ylim)
    print("shared y-limits:", [round(v, 3) for v in ylim])


if __name__ == "__main__":
    main()
