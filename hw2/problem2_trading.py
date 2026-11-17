"""Homework 2, Problem 2: timing FIGRX with GSPC and EURUSD daily % changes (train 2004, test 2005).

Pipeline
  1. Parse the three differently formatted daily closing-price files of each year.
  2. Align by date: keep only dates present in all three series (instructor's preprocessing note, step 3).
  3. Daily % change on the aligned calendar: change(t) = 100 (P(t) - P(t-1)) / P(t-1), where t-1 is the previous
     *aligned* date.
  4. Example for date t:  x = (GSPC change(t), EURUSD change(t)),  target = FIGRX change(t+1).
  5. Fit the two classifiers on 2004 only, evaluate on 2005 only, simulate the three strategies.

    python problem2_trading.py
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# The six instructor CSV files are expected in hw2/data/ (hw2/ itself is accepted as a fallback).
DATA_DIR = HERE / "data" if (HERE / "data" / "GSPC_2004.csv").exists() else HERE
YEARS = (2004, 2005)
LIM = 2.0   # plotting range for both inputs: [-2%, +2%]


# --------------------------------------------------------------------------- parsing
def read_yahoo_csv(path):
    """Yahoo-style file: header 'Date,Open,High,Low,Close,...'.  Returns {date: (close, adj_close)}.
    Row order is not assumed (GSPC files are newest-first, FIGRX files oldest-first)."""
    out = {}
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip() for h in rows[0]]
    i_date, i_close, i_adj = header.index("Date"), header.index("Close"), header.index("Adj Close")
    for r in rows[1:]:
        if not r:
            continue
        d = dt.date.fromisoformat(r[i_date])
        if d in out:
            raise ValueError(f"duplicate date {d} in {path}")
        out[d] = (float(r[i_close]), float(r[i_adj]))
    return out


def read_ubc_csv(path):
    """UBC Sauder EURUSD file, no header: day-number, M/D/YYYY, weekday, rate.  Returns {date: (rate, rate)}."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.reader(fh):
            if not r:
                continue
            d = dt.datetime.strptime(r[1].strip(), "%m/%d/%Y").date()
            if r[2].strip() != d.strftime("%a"):
                raise ValueError(f"weekday mismatch on {r}")
            if d in out:
                raise ValueError(f"duplicate date {d} in {path}")
            out[d] = (float(r[3]), float(r[3]))
    return out


def load_year(year, data_dir=DATA_DIR):
    series = {"GSPC": read_yahoo_csv(Path(data_dir) / f"GSPC_{year}.csv"),
              "EURUSD": read_ubc_csv(Path(data_dir) / f"EURUSD_{year}.csv"),
              "FIGRX": read_yahoo_csv(Path(data_dir) / f"FIGRX_{year}.csv")}
    for name, s in series.items():
        bad = [d for d in s if d.year != year]
        if bad or any(v[0] <= 0 for v in s.values()):
            raise ValueError(f"{name} {year}: dates outside the year or non-positive prices")
    return series


# --------------------------------------------------------------------------- alignment, changes, lagging
@dataclass
class YearData:
    year: int
    aligned_dates: list          # common dates of the three series (chronological)
    feature_dates: list          # date t of each example
    target_dates: list           # date t+1 (next aligned date) of each example
    X: np.ndarray                # (n, 2): GSPC change(t), EURUSD change(t)  [%]
    Y: np.ndarray                # (n,):   FIGRX change(t+1)                 [%]
    counts: dict

    @property
    def labels(self):
        """+1 (UP) if the next-day FIGRX change is positive, -1 (DOWN) otherwise (an exactly unchanged price counts as DOWN)."""
        return np.where(self.Y > 0, 1, -1)


def pct_change(prev, cur):
    return 100.0 * (cur - prev) / prev


def build_year_dataset(series, year, use_adj=False, prior=None):
    """Aligned, lagged dataset of one calendar year.

    `prior` = None  : strictly within-year.  N aligned dates -> N-1 changes -> N-2 examples (the first aligned
                      date has no previous close, the last has no next-day target).
    `prior` = (dict name -> price on the last aligned date of the previous year): the first change of the year is
                      computed against that earlier close -> N-1 examples.  Only past *prices* are used as inputs;
                      no previous-year target is added to the example set (sensitivity analysis).
    """
    k = 1 if use_adj else 0
    dates = sorted(set(series["GSPC"]) & set(series["EURUSD"]) & set(series["FIGRX"]))
    price = {name: np.array([series[name][d][k] for d in dates]) for name in series}
    counts = {"gspc_rows": len(series["GSPC"]), "eurusd_rows": len(series["EURUSD"]), "figrx_rows": len(series["FIGRX"]),
              "aligned_dates": len(dates)}
    if prior is None:
        chg = {name: pct_change(price[name][:-1], price[name][1:]) for name in price}   # changes on dates[1:]
        first_change_idx = 1
    else:
        chg = {name: pct_change(np.concatenate([[prior[name]], price[name][:-1]]), price[name]) for name in price}
        first_change_idx = 0
    # change arrays are indexed from first_change_idx; the example for date t needs change(t) and FIGRX change(t+1)
    n_chg = len(chg["GSPC"])
    X = np.column_stack([chg["GSPC"][: n_chg - 1], chg["EURUSD"][: n_chg - 1]])
    Y = chg["FIGRX"][1:n_chg]
    feature_dates = dates[first_change_idx: first_change_idx + n_chg - 1]
    target_dates = dates[first_change_idx + 1: first_change_idx + n_chg]
    counts.update(daily_changes=n_chg, lagged_examples=len(Y),
                  dropped_first_date_no_previous_close=int(prior is None), dropped_last_date_no_next_day_target=1)
    return YearData(year, dates, feature_dates, target_dates, X, Y, counts)


def last_aligned_prices(series, use_adj=False):
    k = 1 if use_adj else 0
    d = max(set(series["GSPC"]) & set(series["EURUSD"]) & set(series["FIGRX"]))
    return d, {name: series[name][d][k] for name in series}


# --------------------------------------------------------------------------- the two classifiers
def linear_features(X):
    return np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1]])


def quadratic_features(X):
    """Columns in the order of g(x,w) = w0 + w1 x1 + w2 x2 + w3 x1^2 + w4 x2^2 + w5 x1 x2."""
    x1, x2 = X[:, 0], X[:, 1]
    return np.column_stack([np.ones(len(X)), x1, x2, x1 ** 2, x2 ** 2, x1 * x2])


@dataclass
class LinearClassifier:
    """OLS regression of the real-valued next-day change; UP iff the fitted value is > 0."""
    w: np.ndarray = None   # [w0, w1, w2]

    def fit(self, X, Y):
        self.w, *_ = np.linalg.lstsq(linear_features(X), Y, rcond=None)
        return self

    def score(self, X):
        return linear_features(X) @ self.w

    def predict_up(self, X):
        return self.score(X) > 0.0


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _nll(Z, t, w):
    """Mean negative log-likelihood of the logistic model, written in a numerically stable way."""
    s = Z @ w
    return float(np.mean(np.logaddexp(0.0, s) - t * s))


@dataclass
class QuadraticClassifier:
    """Unregularised logistic regression on the six quadratic terms, fitted by Newton's method.

    Maximum-likelihood fit of P(UP | x) = sigmoid(g(x, w)); the decision rule is sign(g) (UP iff g > 0).
    The negative log-likelihood is convex, so a unique optimum exists unless the classes are perfectly separable
    by a quadratic curve (checked: convergence of the gradient to ~0 and bounded weights are required)."""
    w: np.ndarray = None
    info: dict = None

    def fit(self, X, labels, max_iter=100, tol=1e-10):
        Z = quadratic_features(X)
        t = (np.asarray(labels) > 0).astype(float)
        w = np.zeros(Z.shape[1])
        f = _nll(Z, t, w)
        for it in range(1, max_iter + 1):
            p = _sigmoid(Z @ w)
            grad = Z.T @ (p - t) / len(t)
            if np.max(np.abs(grad)) < tol:
                break
            hess = (Z * (p * (1 - p))[:, None]).T @ Z / len(t)
            step = np.linalg.solve(hess, grad)
            a = 1.0
            while _nll(Z, t, w - a * step) > f - 1e-4 * a * grad @ step:   # Armijo backtracking
                a *= 0.5
                if a < 1e-12:
                    raise RuntimeError("line search failed")
            w = w - a * step
            f = _nll(Z, t, w)
        grad = Z.T @ (_sigmoid(Z @ w) - t) / len(t)
        if np.all((2 * t - 1) * (Z @ w) > 0):
            # The MLE of non-separable data never classifies every point correctly (scaling w up would raise the
            # likelihood), so zero training errors means the classes are quadratically separable: no finite MLE.
            raise RuntimeError("training data are perfectly separable by a quadratic curve: unregularised MLE does not exist")
        if not (np.max(np.abs(grad)) < 1e-8 and np.max(np.abs(w)) < 1e4):
            raise RuntimeError("Newton iteration did not converge")
        self.w = w
        self.info = {"iterations": it, "grad_inf_norm": float(np.max(np.abs(grad))), "mean_nll": f,
                     "cond_hessian": float(np.linalg.cond((Z * (_sigmoid(Z @ w) * (1 - _sigmoid(Z @ w)))[:, None]).T @ Z))}
        return self

    def score(self, X):
        return quadratic_features(X) @ self.w

    def predict_up(self, X):
        return self.score(X) > 0.0


# --------------------------------------------------------------------------- trading simulation
def simulate(invested, next_day_change_pct):
    """Account is 100% FIGRX or 100% cash (cash return 0, no costs, no shorting).

    invested[j] = 1 if the signal at the close of day t_j is BUY/hold, else 0;  the position earns FIGRX's change on
    the next aligned date.  GAIN = compounded end-of-period return in %, EXPOSURE = fraction of days invested."""
    s = np.asarray(invested, dtype=float)
    r = np.asarray(next_day_change_pct, dtype=float) / 100.0
    growth = np.cumprod(1.0 + s * r)
    return {"gain_pct": float(100.0 * (growth[-1] - 1.0)), "exposure": float(s.mean()), "cum_gain_pct": 100.0 * (growth - 1.0),
            "switches": int(np.abs(np.diff(s)).sum()), "days": len(s)}


# --------------------------------------------------------------------------- experiment
ZERO_LABEL_POLICIES = ("down", "up", "exclude")


def quadratic_training_set(train, zero_label="down"):
    """Training inputs/labels for the quadratic classifier under a convention for exactly-zero next-day changes.
    "down" (primary): label DOWN; "up": label UP; "exclude": drop those days from the classifier's training set."""
    if zero_label == "down":
        return train.X, train.labels
    if zero_label == "up":
        return train.X, np.where(train.Y >= 0, 1, -1)
    if zero_label == "exclude":
        keep = train.Y != 0
        return train.X[keep], np.where(train.Y[keep] > 0, 1, -1)
    raise ValueError(zero_label)


def run_experiment(data_dir=DATA_DIR, use_adj=False, bridge=False, zero_label="down"):
    """Fit both models once on the 2004 training set, then evaluate all strategies on the 2005 test set.
    `zero_label` only changes the quadratic classifier's training labels (the linear model uses the real-valued y)."""
    series = {y: load_year(y, data_dir) for y in YEARS}
    train = build_year_dataset(series[2004], 2004, use_adj)
    prior = None
    if bridge:
        _, prior = last_aligned_prices(series[2004], use_adj)
    test = build_year_dataset(series[2005], 2005, use_adj, prior)
    assert max(train.target_dates).year == 2004 and min(test.feature_dates).year == 2005

    lin = LinearClassifier().fit(train.X, train.Y)
    Xq, yq = quadratic_training_set(train, zero_label)
    quad = QuadraticClassifier().fit(Xq, yq)
    n_fit = {"Linear": len(train.Y), "Quadratic": len(yq), "Buy-and-Hold": 0}   # examples actually used to fit each model

    up = {"Linear": lin.predict_up(test.X), "Quadratic": quad.predict_up(test.X), "Buy-and-Hold": np.ones(len(test.Y), bool)}
    sims = {k: simulate(v, test.Y) for k, v in up.items()}
    return dict(train=train, test=test, lin=lin, quad=quad, up=up, sims=sims, series=series, n_fit=n_fit)


def classification_stats(model, data):
    pred = np.where(model.predict_up(data.X), 1, -1)
    return {"accuracy": float(np.mean(pred == data.labels)), "pred_up_fraction": float(np.mean(pred > 0)),
            "actual_up_fraction": float(np.mean(data.labels > 0))}


# --------------------------------------------------------------------------- figures
UP_COLOR, DOWN_COLOR = "#2a78d6", "#eb6834"      # categorical slots 1 and 2; markers also differ in shape


def decision_plot(model, data, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "savefig.dpi": 200,
                         "font.family": "DejaVu Sans"})
    g = np.linspace(-LIM, LIM, 500)
    G1, G2 = np.meshgrid(g, g)
    grid = np.column_stack([G1.ravel(), G2.ravel()])
    S = model.score(grid).reshape(G1.shape)
    fig, ax = plt.subplots(figsize=(4.3, 4.3), constrained_layout=True)
    ax.contourf(G1, G2, (S > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=["#fbd9cb", "#cfe0f7"], zorder=0)
    if S.min() < 0 < S.max():
        ax.contour(G1, G2, S, levels=[0.0], colors="#0b0b0b", linewidths=1.6, zorder=2)
    lab = data.labels
    inside = (np.abs(data.X) <= LIM).all(axis=1)
    for val, color, marker, size in ((1, UP_COLOR, "o", 16), (-1, DOWN_COLOR, "^", 18)):
        m = (lab == val) & inside
        ax.scatter(data.X[m, 0], data.X[m, 1], s=size, c=color, marker=marker, edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_xlabel("GSPC daily change (%)")
    ax.set_ylabel("EURUSD daily change (%)")
    ax.set_title(title)
    ax.set_xticks(np.arange(-2, 2.1, 1))
    ax.set_yticks(np.arange(-2, 2.1, 1))
    ax.set_aspect("equal")
    handles = [Line2D([], [], marker="o", color="none", markerfacecolor=UP_COLOR, markeredgecolor="white", label="actual UP"),
               Line2D([], [], marker="^", color="none", markerfacecolor=DOWN_COLOR, markeredgecolor="white", label="actual DOWN"),
               Patch(facecolor="#cfe0f7", label="predicted UP"), Patch(facecolor="#fbd9cb", label="predicted DOWN"),
               Line2D([], [], color="#0b0b0b", linewidth=1.6, label="decision boundary")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5, frameon=False,
              columnspacing=1.0, handletextpad=0.4)
    fig.savefig(path)
    plt.close(fig)
    return int((~inside).sum())


def cumulative_plot(test, sims, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    colors = {"Linear": "#2a78d6", "Quadratic": "#eb6834", "Buy-and-Hold": "#6b6a66"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    days = np.arange(1, len(test.Y) + 1)
    for name in ("Buy-and-Hold", "Linear", "Quadratic"):
        ax.plot(days, sims[name]["cum_gain_pct"], color=colors[name], linewidth=1.6, label=f"{name} (GAIN {sims[name]['gain_pct']:.2f}%)",
                linestyle="--" if name == "Buy-and-Hold" else "-")
    ax.axhline(0, color="#a8a7a2", linewidth=0.7)
    ax.set_xlabel("Trading day of the 2005 test period")
    ax.set_ylabel("Cumulative gain (%)")
    ax.grid(axis="y", color="#e3e3e0", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- VC quantities for the two fixed models
def vc_quantities(h, n):
    """Textbook quantities for a model with VC dimension h and n training samples (Sec. 4.4):
    eta = min(4 / sqrt(n), 1)                                          (4.12)
    Phi = sqrt([h (ln(2n/h) + 1) - ln(eta/4)] / n)   classification confidence interval (4.11b)
    r   = [1 - sqrt(p - p ln p + ln(n) / (2n))]_+^-1, p = h/n          regression penalisation factor (4.15)"""
    eta = min(4.0 / np.sqrt(n), 1.0)
    phi = float(np.sqrt((h * (np.log(2.0 * n / h) + 1.0) - np.log(eta / 4.0)) / n))
    p = h / n
    d = 1.0 - np.sqrt(p - p * np.log(p) + np.log(n) / (2.0 * n))
    return {"h": h, "n": n, "n_over_h": n / h, "eta": float(eta), "phi_classification": phi,
            "regression_penalty": float(1.0 / d) if d > 0 else float("inf")}


# --------------------------------------------------------------------------- IO
def _w(path, rows, fields):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(fields)
        for r in rows:
            wr.writerow([repr(v) if isinstance(v, float) else v for v in r])


def dataset_rows(d):
    return [(a.isoformat(), b.isoformat(), float(x[0]), float(x[1]), float(y), int(l))
            for a, b, x, y, l in zip(d.feature_dates, d.target_dates, d.X, d.Y, d.labels)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, default=HERE / "results" / "problem2")
    args = ap.parse_args(argv)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    primary = run_experiment()
    train, test, lin, quad, sims = primary["train"], primary["test"], primary["lin"], primary["quad"], primary["sims"]
    fields = ["feature_date", "target_date", "gspc_change", "eurusd_change", "figrx_next_change", "label"]
    _w(out / "dataset_2004_train.csv", dataset_rows(train), fields)
    _w(out / "dataset_2005_test.csv", dataset_rows(test), fields)

    # four required plots: each model is fitted once (above) and reused for its test plot
    outside = {}
    outside["linear_train"] = decision_plot(lin, train, f"Linear classifier, 2004 training data (n = {len(train.Y)})", out / "fig_linear_train_2004.png")
    outside["linear_test"] = decision_plot(lin, test, f"Linear classifier, 2005 test data (n = {len(test.Y)})", out / "fig_linear_test_2005.png")
    outside["quadratic_train"] = decision_plot(quad, train, f"Quadratic classifier, 2004 training data (n = {len(train.Y)})", out / "fig_quadratic_train_2004.png")
    outside["quadratic_test"] = decision_plot(quad, test, f"Quadratic classifier, 2005 test data (n = {len(test.Y)})", out / "fig_quadratic_test_2005.png")
    cumulative_plot(test, sims, out / "fig_supplementary_cumulative_gain_2005.png")

    # trading results
    names = ["Linear", "Quadratic", "Buy-and-Hold"]
    _w(out / "performance_2005.csv", [(n, sims[n]["gain_pct"], sims[n]["exposure"], sims[n]["switches"], sims[n]["days"]) for n in names],
       ["strategy", "gain_pct", "exposure", "position_switches", "days"])
    _w(out / "cumulative_gain_2005.csv",
       [(test.feature_dates[j].isoformat(), test.target_dates[j].isoformat(), float(test.Y[j]))
        + tuple(int(primary["up"][n][j]) for n in names[:2]) + tuple(float(sims[n]["cum_gain_pct"][j]) for n in names)
        for j in range(len(test.Y))],
       ["signal_date", "return_date", "figrx_change_pct", "linear_invested", "quadratic_invested", "cum_linear_pct", "cum_quadratic_pct", "cum_buyhold_pct"])

    # sensitivity analyses (each refits on its own 2004 training set; 2005 targets are never used for fitting)
    variants = {"primary (Close, within-year)": primary,
                "year-boundary bridge (2005-01-04 change uses 2004-12-31 close)": run_experiment(bridge=True),
                "Adj Close instead of Close": run_experiment(use_adj=True),
                "zero-change training days labelled UP (quadratic only)": run_experiment(zero_label="up"),
                "zero-change training days excluded (quadratic only)": run_experiment(zero_label="exclude")}
    sens = []
    for vname, r in variants.items():
        for n in names:
            sens.append((vname, n, len(r["train"].Y), r["n_fit"][n], len(r["test"].Y), r["sims"][n]["gain_pct"],
                         r["sims"][n]["exposure"]))
    # n_train_base: 2004 lagged examples; n_fit: examples used to fit this strategy's model (0 for Buy-and-Hold)
    _w(out / "sensitivity.csv", sens, ["variant", "strategy", "n_train_base", "n_fit", "n_test", "gain_pct", "exposure"])

    # December 2005 distribution check: FIGRX Close change on 2005-12-02
    f05 = primary["series"][2005]["FIGRX"]
    ds = sorted(f05)
    i = ds.index(dt.date(2005, 12, 2))
    dist_day = {"date": "2005-12-02", "close_change_pct": pct_change(f05[ds[i - 1]][0], f05[ds[i]][0]),
                "adj_close_change_pct": pct_change(f05[ds[i - 1]][1], f05[ds[i]][1])}
    j = test.target_dates.index(dt.date(2005, 12, 2))
    dist_day["linear_invested_that_day"] = bool(primary["up"]["Linear"][j])
    dist_day["quadratic_invested_that_day"] = bool(primary["up"]["Quadratic"][j])

    diagnostics = {"corr_gspc_target_train": float(np.corrcoef(train.X[:, 0], train.Y)[0, 1]),
                   "corr_eurusd_target_train": float(np.corrcoef(train.X[:, 1], train.Y)[0, 1]),
                   "corr_gspc_target_test": float(np.corrcoef(test.X[:, 0], test.Y)[0, 1]),
                   "corr_eurusd_target_test": float(np.corrcoef(test.X[:, 1], test.Y)[0, 1]),
                   "linear_boundary_gspc_at_eurusd_0": float(-lin.w[0] / lin.w[1]),
                   "always_up_test_accuracy": float(np.mean(test.labels > 0))}
    for name in ("Linear", "Quadratic"):
        cash = ~primary["up"][name]
        r = test.Y[cash]
        diagnostics[name.lower()] = {"cash_days": int(cash.sum()), "mean_next_day_change_cash_days_pct": float(r.mean()),
                                     "std_err_cash_days_pct": float(r.std(ddof=1) / np.sqrt(len(r))),
                                     "mean_next_day_change_invested_days_pct": float(test.Y[~cash].mean()),
                                     "correct_predictions_test": int((np.where(primary["up"][name], 1, -1) == test.labels).sum()),
                                     "in_sample_2004_gain_pct": simulate((lin if name == "Linear" else quad).predict_up(train.X), train.Y)["gain_pct"]}
    diagnostics["buy_and_hold_2004_gain_pct"] = simulate(np.ones(len(train.Y)), train.Y)["gain_pct"]

    summary = {
        "calendar_policy": "aligned = dates present in GSPC, EURUSD and FIGRX of the same calendar year; changes use the previous aligned date; "
                           "example (t): features = changes at t, target = FIGRX change at the next aligned date",
        "price_field": "Close (primary); Adj Close only in the sensitivity run",
        "counts": {"2004": train.counts, "2005": test.counts},
        "instructor_note_2004_rows": 243,
        "first_last": {"train_first_feature": train.feature_dates[0].isoformat(), "train_last_feature": train.feature_dates[-1].isoformat(),
                       "train_first_target": train.target_dates[0].isoformat(), "train_last_target": train.target_dates[-1].isoformat(),
                       "test_first_feature": test.feature_dates[0].isoformat(), "test_last_feature": test.feature_dates[-1].isoformat(),
                       "test_first_target": test.target_dates[0].isoformat(), "test_last_target": test.target_dates[-1].isoformat(),
                       "aligned_2004_first_last": [train.aligned_dates[0].isoformat(), train.aligned_dates[-1].isoformat()],
                       "aligned_2005_first_last": [test.aligned_dates[0].isoformat(), test.aligned_dates[-1].isoformat()]},
        "labels": {"train_up": int((train.labels > 0).sum()), "train_down": int((train.labels < 0).sum()),
                   "train_zero_change_labelled_down": int((train.Y == 0).sum()),
                   "test_up": int((test.labels > 0).sum()), "test_down": int((test.labels < 0).sum()),
                   "test_zero_change_labelled_down": int((test.Y == 0).sum())},
        "linear_model": {"w0": float(lin.w[0]), "w1_gspc": float(lin.w[1]), "w2_eurusd": float(lin.w[2])},
        "quadratic_model": {f"w{i}": float(v) for i, v in enumerate(quad.w)} | {"fit_info": quad.info},
        "classification": {"linear_train": classification_stats(lin, train), "linear_test": classification_stats(lin, test),
                           "quadratic_train": classification_stats(quad, train), "quadratic_test": classification_stats(quad, test)},
        "vc_quantities": {"linear (h = 3)": vc_quantities(3, len(train.Y)), "quadratic (h = 6)": vc_quantities(6, len(train.Y))},
        "diagnostics": diagnostics,
        "points_outside_plot_range": outside,
        "distribution_day_2005_12_02": dist_day,
        "performance_2005": {n: {"gain_pct": sims[n]["gain_pct"], "exposure": sims[n]["exposure"],
                                 "switches": sims[n]["switches"], "days": sims[n]["days"]} for n in names},
    }
    (out / "problem2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["performance_2005"], indent=2))
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()
