"""Tests for Problem 2: parsing, alignment, lagging, train/test separation, classifiers, financial metrics, outputs."""
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import problem2_trading as p2

D = dt.date
pct = lambda a, b: 100.0 * (b - a) / a     # noqa: E731


@pytest.fixture(scope="module")
def exp():
    return p2.run_experiment()


# ------------------------------------------------------------------ parsing and alignment
def test_parsers_handle_the_three_formats():
    s = p2.load_year(2004)
    assert (len(s["GSPC"]), len(s["EURUSD"]), len(s["FIGRX"])) == (252, 250, 252)
    assert s["GSPC"][D(2004, 1, 6)][0] == 1123.67                       # newest-first Yahoo file
    assert s["FIGRX"][D(2004, 1, 6)] == (24.620001, 14.264784)         # oldest-first, Close and Adj Close differ
    assert s["EURUSD"][D(2004, 1, 6)][0] == 0.78284                    # header-less UBC file, M/D/YYYY
    assert min(s["EURUSD"]) == D(2004, 1, 6) and max(s["EURUSD"]) == D(2004, 12, 31)
    assert min(s["GSPC"]) == D(2004, 1, 2)


def test_alignment_counts_and_excluded_dates(exp):
    tr, te = exp["train"], exp["test"]
    assert len(tr.aligned_dates) == 243 and len(te.aligned_dates) == 245
    assert tr.aligned_dates[0] == D(2004, 1, 6) and tr.aligned_dates[-1] == D(2004, 12, 31)
    assert te.aligned_dates[0] == D(2005, 1, 4) and te.aligned_dates[-1] == D(2005, 12, 30)
    s = exp["series"][2004]
    for d in tr.aligned_dates:
        assert d in s["GSPC"] and d in s["EURUSD"] and d in s["FIGRX"]
    assert D(2004, 1, 2) not in tr.aligned_dates       # GSPC/FIGRX only (EURUSD starts 1/6)
    assert D(2004, 1, 19) not in tr.aligned_dates      # EURUSD only (US holiday)
    assert D(2004, 12, 24) not in tr.aligned_dates


def test_lagged_example_count_is_not_the_raw_common_date_count(exp):
    tr, te = exp["train"], exp["test"]
    assert (len(tr.Y), len(te.Y)) == (241, 243)                         # N - 2, not N
    assert tr.counts["lagged_examples"] == tr.counts["aligned_dates"] - 2
    assert te.X.shape == (243, 2) and tr.X.shape == (241, 2)


# ------------------------------------------------------------------ hand-checked first / last observations
def test_first_training_example_by_hand(exp):
    tr = exp["train"]
    assert tr.feature_dates[0] == D(2004, 1, 7) and tr.target_dates[0] == D(2004, 1, 8)
    assert tr.X[0, 0] == pytest.approx(pct(1123.67, 1126.33))           # GSPC 1/6 -> 1/7
    assert tr.X[0, 1] == pytest.approx(pct(0.78284, 0.78948))           # EURUSD 1/6 -> 1/7
    assert tr.Y[0] == pytest.approx(pct(24.450001, 24.870001))          # FIGRX 1/7 -> 1/8  (the *next* day)
    assert tr.labels[0] == 1


def test_last_training_example_stays_inside_2004(exp):
    tr = exp["train"]
    assert tr.feature_dates[-1] == D(2004, 12, 30) and tr.target_dates[-1] == D(2004, 12, 31)
    assert tr.X[-1, 0] == pytest.approx(pct(1213.45, 1213.55))
    assert tr.X[-1, 1] == pytest.approx(pct(0.73706, 0.7341))
    assert tr.Y[-1] == pytest.approx(pct(28.190001, 28.200001))
    assert all(d.year == 2004 for d in tr.feature_dates + tr.target_dates)


def test_first_and_last_test_examples_by_hand(exp):
    te = exp["test"]
    assert te.feature_dates[0] == D(2005, 1, 5) and te.target_dates[0] == D(2005, 1, 6)
    assert te.X[0, 0] == pytest.approx(pct(1188.05, 1183.74))
    assert te.X[0, 1] == pytest.approx(pct(0.7523, 0.75214))
    assert te.Y[0] == pytest.approx(pct(27.50, 27.41))
    assert te.feature_dates[-1] == D(2005, 12, 29) and te.target_dates[-1] == D(2005, 12, 30)
    assert te.X[-1, 0] == pytest.approx(pct(1258.17, 1254.42))
    assert te.X[-1, 1] == pytest.approx(pct(0.84206, 0.84415))
    assert te.Y[-1] == pytest.approx(pct(31.83, 31.66))
    assert all(d.year == 2005 for d in te.feature_dates + te.target_dates)


def test_target_is_strictly_the_next_aligned_day(exp):
    for ds in (exp["train"], exp["test"]):
        assert all(t > f for f, t in zip(ds.feature_dates, ds.target_dates))
        assert ds.feature_dates[1:] == ds.target_dates[:-1]              # consecutive examples chain without gaps
        idx = {d: i for i, d in enumerate(ds.aligned_dates)}
        assert all(idx[t] == idx[f] + 1 for f, t in zip(ds.feature_dates, ds.target_dates))
        fig = exp["series"][ds.year]["FIGRX"]
        for f, t, y in list(zip(ds.feature_dates, ds.target_dates, ds.Y))[:5]:
            prev = ds.aligned_dates[idx[t] - 1]
            assert y == pytest.approx(pct(fig[prev][0], fig[t][0]))


def test_year_boundary_policies():
    base = p2.run_experiment()
    bridged = p2.run_experiment(bridge=True)
    assert len(bridged["test"].Y) == len(base["test"].Y) + 1
    assert bridged["test"].feature_dates[0] == D(2005, 1, 4)
    assert bridged["test"].X[0, 0] == pytest.approx(pct(1211.92, 1188.05))   # 2004-12-31 close is the previous price
    assert bridged["test"].X[0, 1] == pytest.approx(pct(0.73877, 0.7523))
    assert bridged["test"].Y[0] == pytest.approx(pct(27.549999, 27.50))
    assert np.array_equal(bridged["train"].X, base["train"].X)               # training set untouched
    assert bridged["train"].target_dates[-1] == D(2004, 12, 31)


# ------------------------------------------------------------------ train / test separation
def _copy_data(tmp_path):
    for f in p2.DATA_DIR.glob("*.csv"):
        shutil.copy(f, tmp_path / f.name)
    return tmp_path


def _scramble(path, seed):
    rng = np.random.default_rng(seed)
    lines = Path(path).read_text().splitlines()
    out = [lines[0]] if "Date" in lines[0] else []
    for ln in lines[(1 if out else 0):]:
        f = ln.split(",")
        if "Date" in lines[0]:
            for k in range(1, len(f)):
                if k in (4, 5, 6) and "FIGRX" in str(path) or k in (4, 6) and "GSPC" in str(path):
                    f[k] = repr(float(f[k]) * rng.uniform(0.7, 1.3))
        else:
            f[3] = repr(float(f[3]) * rng.uniform(0.7, 1.3))
        out.append(",".join(f))
    Path(path).write_text("\n".join(out) + "\n")


def test_2005_data_cannot_influence_the_fitted_models(tmp_path, exp):
    d = _copy_data(tmp_path)
    for name in ("FIGRX_2005.csv", "GSPC_2005.csv", "EURUSD_2005.csv"):
        _scramble(d / name, 7)
    mod = p2.run_experiment(d)
    assert np.array_equal(mod["lin"].w, exp["lin"].w) and np.array_equal(mod["quad"].w, exp["quad"].w)
    assert not np.allclose(mod["test"].Y, exp["test"].Y)                     # the test data did change
    assert mod["sims"]["Buy-and-Hold"]["gain_pct"] != exp["sims"]["Buy-and-Hold"]["gain_pct"]


def test_2004_data_does_change_the_fit(tmp_path, exp):
    d = _copy_data(tmp_path)
    _scramble(d / "FIGRX_2004.csv", 11)
    assert not np.allclose(p2.run_experiment(d)["lin"].w, exp["lin"].w)


def test_fit_uses_exactly_the_2004_examples(exp):
    tr = exp["train"]
    z = p2.linear_features(tr.X)
    assert np.allclose(exp["lin"].w, np.linalg.solve(z.T @ z, z.T @ tr.Y))   # normal equations on the 241 training rows


# ------------------------------------------------------------------ classifiers
def test_linear_classifier_is_ols_with_sign_rule():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    Y = 0.3 + 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.01 * rng.normal(size=200)
    m = p2.LinearClassifier().fit(X, Y)
    assert np.allclose(m.w, [0.3, 1.5, -0.7], atol=0.01)
    assert np.array_equal(m.predict_up(X), (m.w[0] + X @ m.w[1:]) > 0)


def test_quadratic_feature_order():
    x = np.array([[2.0, 3.0]])
    assert p2.quadratic_features(x).tolist() == [[1.0, 2.0, 3.0, 4.0, 9.0, 6.0]]   # 1, x1, x2, x1^2, x2^2, x1 x2


def test_quadratic_classifier_solves_the_logistic_normal_equations():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30000, 2))
    w_true = np.array([0.2, 0.5, -0.4, -0.6, 0.8, 0.5])
    p = 1 / (1 + np.exp(-p2.quadratic_features(X) @ w_true))
    labels = np.where(rng.uniform(size=len(X)) < p, 1, -1)
    m = p2.QuadraticClassifier().fit(X, labels)
    z = p2.quadratic_features(X)
    grad = z.T @ (1 / (1 + np.exp(-z @ m.w)) - (labels > 0)) / len(X)
    assert np.abs(grad).max() < 1e-9                                        # first-order optimality of the MLE
    assert np.allclose(m.w, w_true, atol=0.08)
    assert m.info["iterations"] < 20


def test_quadratic_fit_on_course_data_is_a_stationary_point(exp):
    tr, q = exp["train"], exp["quad"]
    z = p2.quadratic_features(tr.X)
    t = (tr.labels > 0).astype(float)
    assert np.abs(z.T @ (1 / (1 + np.exp(-z @ q.w)) - t)).max() < 1e-8
    f = lambda w: p2._nll(z, t, w)                                         # noqa: E731
    rng = np.random.default_rng(0)
    assert all(f(q.w + 1e-3 * rng.normal(size=6)) > f(q.w) for _ in range(20))   # convex objective: local = global minimum


def test_separable_data_is_reported_not_silently_fitted():
    X = np.array([[-1.0, 0], [-0.5, 0.3], [0.6, -0.2], [1.0, 0.1]] * 3)
    labels = np.array([-1, -1, 1, 1] * 3)
    with pytest.raises(RuntimeError):
        p2.QuadraticClassifier().fit(X, labels)


def test_labels_threshold(exp):
    tr = exp["train"]
    assert np.array_equal(tr.labels > 0, tr.Y > 0) and set(np.unique(tr.labels)) <= {-1, 1}


# ------------------------------------------------------------------ financial metrics
def test_simulate_hand_computed_case():
    r = np.array([1.0, -2.0, 3.0, 0.5])
    s = p2.simulate([1, 0, 1, 1], r)
    assert s["gain_pct"] == pytest.approx(100 * (1.01 * 1.0 * 1.03 * 1.005 - 1))
    assert s["exposure"] == pytest.approx(0.75) and s["switches"] == 2
    assert s["cum_gain_pct"][1] == pytest.approx(1.0)                       # cash day earns nothing and loses nothing


def test_all_cash_and_buy_and_hold_limits():
    r = np.array([5.0, -10.0, 4.0])
    assert p2.simulate([0, 0, 0], r)["gain_pct"] == 0.0 and p2.simulate([0, 0, 0], r)["exposure"] == 0.0
    bh = p2.simulate([1, 1, 1], r)
    assert bh["gain_pct"] == pytest.approx(100 * (1.05 * 0.90 * 1.04 - 1)) and bh["exposure"] == 1.0


def test_strategies_share_the_same_evaluation_dates_and_bh_matches_prices(exp):
    te = exp["test"]
    assert all(len(v) == len(te.Y) for v in exp["up"].values())
    fig = exp["series"][2005]["FIGRX"]
    expected = 100 * (fig[D(2005, 12, 30)][0] / fig[D(2005, 1, 5)][0] - 1)  # base = close before the first target day
    assert exp["sims"]["Buy-and-Hold"]["gain_pct"] == pytest.approx(expected, rel=1e-9)
    assert exp["sims"]["Buy-and-Hold"]["exposure"] == 1.0
    for n in ("Linear", "Quadratic"):
        assert exp["sims"][n]["exposure"] == pytest.approx(exp["up"][n].mean())
        assert exp["sims"][n]["days"] == 243


def test_strategy_gain_matches_independent_recomputation(exp):
    te = exp["test"]
    for n in ("Linear", "Quadratic"):
        w = 1.0
        for signal, change in zip(exp["up"][n], te.Y):
            w *= 1 + (change / 100 if signal else 0.0)
        assert exp["sims"][n]["gain_pct"] == pytest.approx(100 * (w - 1))


# ------------------------------------------------------------------ outputs
def test_main_is_reproducible_and_writes_exactly_the_required_figures(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    p2.main(["--outdir", str(a)])
    p2.main(["--outdir", str(b)])
    assert (a / "problem2_summary.json").read_text() == (b / "problem2_summary.json").read_text()
    assert (a / "performance_2005.csv").read_text() == (b / "performance_2005.csv").read_text()
    figs = sorted(f.name for f in a.glob("fig_*.png"))
    assert figs == ["fig_linear_test_2005.png", "fig_linear_train_2004.png", "fig_quadratic_test_2005.png",
                    "fig_quadratic_train_2004.png", "fig_supplementary_cumulative_gain_2005.png"]
    summary = json.loads((a / "problem2_summary.json").read_text())
    assert summary["counts"]["2004"]["lagged_examples"] == 241 and summary["counts"]["2005"]["lagged_examples"] == 243


def test_decision_plot_axes_are_plus_minus_two_percent(tmp_path, exp, monkeypatch):
    import matplotlib.axes
    seen = {}
    orig = matplotlib.axes.Axes.set_xlim
    monkeypatch.setattr(matplotlib.axes.Axes, "set_xlim", lambda self, *a, **k: (seen.__setitem__("x", tuple(np.ravel(a))), orig(self, *a, **k))[1])
    p2.decision_plot(exp["lin"], exp["test"], "t", tmp_path / "x.png")
    assert seen["x"] == (-2.0, 2.0) and (tmp_path / "x.png").stat().st_size > 5000


def test_vc_quantities_match_textbook_formulas_and_problem1():
    import problem1_model_selection as p1
    q = p2.vc_quantities(3, 241)
    eta = 4 / np.sqrt(241)
    assert q["eta"] == pytest.approx(eta)
    assert q["phi_classification"] == pytest.approx(np.sqrt((3 * (np.log(2 * 241 / 3) + 1) - np.log(eta / 4)) / 241))
    assert q["regression_penalty"] == pytest.approx(p1.penalty_vc(3 / 241, 241))
    assert p2.vc_quantities(6, 241)["phi_classification"] > q["phi_classification"]
    assert p2.vc_quantities(3, 4)["eta"] == 1.0                      # eta = min(4/sqrt(n), 1)


def test_zero_change_label_policy_only_changes_quadratic_training(exp):
    tr = exp["train"]
    assert int((tr.Y == 0).sum()) == 7
    X, lab = p2.quadratic_training_set(tr, "down")
    assert np.array_equal(lab, tr.labels) and int((lab[tr.Y == 0] == -1).sum()) == 7     # primary: zero -> DOWN
    assert int((p2.quadratic_training_set(tr, "up")[1][tr.Y == 0] == 1).sum()) == 7
    assert len(p2.quadratic_training_set(tr, "exclude")[1]) == 241 - 7
    up = p2.run_experiment(zero_label="up")
    assert np.array_equal(up["lin"].w, exp["lin"].w)                                      # linear model unaffected
    assert not np.allclose(up["quad"].w, exp["quad"].w)                                   # the classifier itself changes
    assert up["sims"]["Quadratic"]["gain_pct"] == pytest.approx(15.513300687, abs=1e-6)
    ex = p2.run_experiment(zero_label="exclude")
    assert ex["sims"]["Quadratic"]["gain_pct"] == pytest.approx(16.383777067, abs=1e-6)
    assert ex["n_fit"] == {"Linear": 241, "Quadratic": 234, "Buy-and-Hold": 0}
    assert exp["n_fit"] == {"Linear": 241, "Quadratic": 241, "Buy-and-Hold": 0}


def test_sensitivity_csv_records_the_fitted_sample_size(tmp_path):
    import csv
    p2.main(["--outdir", str(tmp_path)])
    rows = {(r["variant"], r["strategy"]): r for r in csv.DictReader(open(tmp_path / "sensitivity.csv"))}
    r = rows[("zero-change training days excluded (quadratic only)", "Quadratic")]
    assert (r["n_train_base"], r["n_fit"], r["n_test"]) == ("241", "234", "243")
    assert rows[("zero-change training days excluded (quadratic only)", "Linear")]["n_fit"] == "241"
