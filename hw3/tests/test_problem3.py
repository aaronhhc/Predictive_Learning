"""Problem 3: data, RBF fitting/CV without leakage, MLP training, and saved results."""
import csv

import numpy as np
import pytest

import regression_networks as rn


def test_training_data_is_reproducible_and_saved():
    x, y = rn.make_data()
    x2, y2 = rn.make_data()
    assert len(x) == 30 and np.array_equal(x, x2) and np.array_equal(y, y2)
    assert x.min() >= 0 and x.max() <= 1
    saved = np.loadtxt(rn.OUT_DIR / "training_data.csv", delimiter=",", skiprows=1)
    assert np.allclose(saved[:, 0], x, atol=1e-9) and np.allclose(saved[:, 1], y, atol=1e-9)
    assert 0.03 < np.std(y - rn.target(x)) < 0.2      # noise sd 0.1 (loose check on one draw)


def test_least_squares_recovers_exact_rbf_weights():
    x = np.linspace(0, 1, 30)
    centers, s = np.array([0.2, 0.5, 0.8]), 0.15
    w_true = np.array([0.3, 1.0, -2.0, 0.5])
    y = rn.rbf_design(x, centers, s) @ w_true
    w, rank = rn.rbf_weights(x, y, centers, s)
    assert rank == 4 and np.allclose(w, w_true)


def test_loo_never_sees_the_held_out_point(monkeypatch):
    x, y = rn.make_data()
    x, y = x[:12], y[:12]
    seen = []
    real = rn.kmeans_centers

    def spy(xs, m):
        seen.append(xs.copy())
        return real(xs, m)

    monkeypatch.setattr(rn, "kmeans_centers", spy)
    loo, _ = rn.rbf_loo_curve(x, y, 3, widths=np.array([0.1, 0.3]))
    assert len(seen) == 12
    for i, xs in enumerate(seen):                         # fold i: centers use the other 11 inputs only
        assert len(xs) == 11 and x[i] not in xs
    # the held-out target never enters the fold fit: changing y[i] changes only its own squared error
    y2 = y.copy()
    y2[0] += 10.0
    monkeypatch.setattr(rn, "kmeans_centers", real)
    sq = []
    for yy in (y, y2):
        keep = np.arange(12) != 0
        c = real(x[keep], 3)
        w, _ = rn.rbf_weights(x[keep], yy[keep], c, 0.1)
        sq.append(rn.rbf_design(x[:1], c, 0.1) @ w)
    assert np.allclose(sq[0], sq[1])


def test_width_selection_rules():
    widths = np.array([0.01, 0.1, 1.0])
    assert rn.select_width(np.array([0.3, 0.2, 0.1]), np.array([True, True, False]), widths) == 1
    assert rn.select_width(np.array([0.2, 0.2, 0.5]), None, widths) == 1       # tie -> larger width
    with pytest.raises(RuntimeError):
        rn.select_width(np.array([0.1, 0.2, 0.3]), np.zeros(3, bool), widths)


def test_mlp_training_is_deterministic_and_fits():
    x, y = rn.make_data()
    a = rn.fit_mlp(x, y, 3, restarts=2)
    b = rn.fit_mlp(x, y, 3, restarts=2)
    assert a["best"]["train_mse"] == b["best"]["train_mse"]
    assert a["best"]["train_mse"] < np.var(y)
    assert a["best"]["train_mse"] == min(r["train_mse"] for r in a["runs"])
    pred = a["predict"](x)
    assert np.mean((pred - y) ** 2) == pytest.approx(a["best"]["train_mse"], rel=1e-9)


def test_both_selection_conventions_on_the_real_data():
    x, y = rn.make_data()
    fit = rn.fit_rbf(x, y, 10)
    loo, ok = fit["loo_curve"], fit["admissible"]
    ordinary, gated = fit["ordinary"], fit["full_rank"]
    # ordinary LOO: the global minimum of the LOO curve, regardless of rank
    assert loo[ordinary["width_index"]] == loo.min()
    # full-rank comparison: the minimum over widths whose design has rank m + 1 in every fold
    assert ok[gated["width_index"]] and loo[gated["width_index"]] == loo[ok].min()
    assert np.all(fit["loo_min_rank"][ok] == 11) and gated["rank"] == 11
    assert loo[ordinary["width_index"]] <= loo[gated["width_index"]]
    # same folds and centers feed both conventions: only the choice of width differs
    for f in (ordinary, gated):
        assert np.allclose(f["centers"], rn.kmeans_centers(x, 10))
        assert np.all(np.isfinite(f["predict"](rn.GRID)))


def test_design_diagnostics():
    x = np.linspace(0, 1, 30)
    raw, kept = rn.design_diagnostics(x, np.array([0.2, 0.5, 0.8]), 0.1)
    assert raw == pytest.approx(kept) and raw < 1e3              # well conditioned: nothing truncated
    raw, kept = rn.design_diagnostics(x, np.linspace(0, 1, 12), 0.6)
    assert raw > 1e10 and kept <= 1 / rn.RCOND                   # nearly collinear: SVD cut-off engaged


def test_saved_results_cover_all_12_models_consistently():
    with open(rn.OUT_DIR / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["m"]) for r in rows] == list(rn.M_VALUES)
    curves = np.genfromtxt(rn.OUT_DIR / "fitted_curves.csv", delimiter=",", names=True)
    with open(rn.OUT_DIR / "rbf_loo_curves.csv") as f:
        cv = list(csv.DictReader(f))
    assert len(curves) == 1001 and np.allclose(curves["x"], rn.GRID)
    for r in rows:
        m = int(r["m"])
        fold = [c for c in cv if int(c["m"]) == m]
        loo = np.array([float(c["loo_mse"]) for c in fold])
        ok = np.array([c["admissible"] == "True" for c in fold])
        assert float(r["rbf_loo_mse"]) == pytest.approx(loo.min(), rel=1e-5)           # ordinary LOO
        assert float(r["rbf_fr_loo_mse"]) == pytest.approx(loo[ok].min(), rel=1e-5)    # full-rank gate
        assert int(r["rbf_fr_rank"]) == m + 1 and int(r["rbf_rank"]) <= m + 1
        for tag in ("rbf", "rbf_fr"):
            assert r[f"{tag}_width_at_grid_edge"] == "False"
        for col in ("rbf", "rbf_fr", "mlp"):
            c = curves[f"{col}_m{m}"]
            assert np.all(np.isfinite(c))
            assert float(r[f"{col}_grid_mse"]) == pytest.approx(np.mean((c - curves["true"]) ** 2), rel=1e-6)
            assert 0 < float(r[f"{col}_train_mse"]) < 0.1
    with open(rn.OUT_DIR / "mlp_restarts.csv") as f:
        assert len(list(csv.DictReader(f))) == 6 * rn.MLP_RESTARTS


# Independently audited values (reviews/codex_primary_audit.md); used only as a regression check.
AUDITED = {10: (0.00796181, 0.00620915, 0.00812139, 0.00872619),
           15: (0.00796159, 0.00620927, 0.0133723, 0.0239627),
           20: (0.00796140, 0.00620952, 0.0197301, 0.0465153),
           25: (0.00796131, 0.00620967, 0.921036, 0.638480)}


@pytest.mark.parametrize("m", sorted(AUDITED))
def test_rbf_results_match_audited_reference(m):
    with open(rn.OUT_DIR / "summary.csv") as f:
        r = next(r for r in csv.DictReader(f) if int(r["m"]) == m)
    got = [float(r[k]) for k in ("rbf_loo_mse", "rbf_grid_mse", "rbf_fr_loo_mse", "rbf_fr_grid_mse")]
    assert got == pytest.approx(AUDITED[m], rel=1e-5)
