"""Tests for Problem 1: textbook formulas, basis, least squares, LOO, selection rules, reproducibility."""
import math

import mpmath as mp
import numpy as np
import pytest

import problem1_model_selection as p1
from trig_basis import OrthonormalTrigBasis, raw_design


@pytest.fixture(scope="module")
def basis():
    return OrthonormalTrigBasis(13)


# ------------------------------------------------------------------ textbook formulas
def test_fpe_gcv_hand_values():
    p = 0.4
    assert p1.penalty_fpe(p) == pytest.approx(1.4 / 0.6)          # (1+p)/(1-p)
    assert p1.penalty_gcv(p) == pytest.approx(1 / 0.36)           # (1-p)^-2
    assert math.isinf(p1.penalty_fpe(1.0)) and math.isinf(p1.penalty_gcv(1.0))


def test_vc_penalty_matches_textbook_table_fig_4_9():
    # Fig. 4.9: n = 25 samples, polynomial of degree m has h = m + 1; printed "penalization factor" column.
    printed = {1: 2.4307, 2: 2.9623, 3: 3.5643, 4: 4.2677, 5: 5.1097, 6: 6.1403, 7: 7.4320, 8: 9.0943, 9: 11.3037, 10: 14.3639}
    for m, value in printed.items():
        assert p1.penalty_vc((m + 1) / 25, 25) == pytest.approx(value, abs=6e-5)


def test_vc_penalty_hand_formula():
    n, h = 30, 5
    p = h / n
    expected = 1 / (1 - math.sqrt(p - p * math.log(p) + math.log(n) / (2 * n)))
    assert p1.penalty_vc(p, n) == pytest.approx(expected, rel=1e-14)


def test_vc_infinite_bound_is_inf_and_never_selected():
    assert math.isinf(p1.penalty_vc(21 / 30, 30)) and math.isfinite(p1.penalty_vc(19 / 30, 30))
    assert p1.vc_denominator(21 / 30, 30) < 0
    est = [p1.estimated_risks(0.9 ** k, 2 * k + 1, 30)["vc"] for k in range(14)]
    assert math.isinf(est[10]) and p1.select_min(est) != 10


def test_select_min_ties_and_non_finite():
    assert p1.select_min([3.0, 1.0, 1.0, 2.0]) == 1            # tie -> lowest complexity
    assert p1.select_min([math.inf, math.nan, 5.0, 4.0]) == 3
    with pytest.raises(ValueError):
        p1.select_min([math.inf, math.nan])


def test_scenarios_and_candidate_ranges():
    s30, s100 = p1.SCENARIO_BY_KEY["noise_n30"], p1.SCENARIO_BY_KEY["sinesq_n100"]
    assert (s30.n, s30.sigma, s100.n, s100.sigma, p1.SCENARIO_BY_KEY["noise_n100"].sigma) == (30, 1.0, 100, 0.2, 1.0)
    assert 2 * s30.m_max + 1 == 15 and 2 * s100.m_max + 1 == 49          # DoF <= n/2 (the only candidate range)
    x = np.array([0.0, 0.25, 0.5])
    assert np.allclose(s100.f(x), np.sin(2 * np.pi * x) ** 2) and np.all(s30.f(x) == 0)


# ------------------------------------------------------------------ trigonometric basis
def test_dof_is_2m_plus_1(basis):
    x = np.linspace(0, 1, 7)
    for m in range(0, 6):
        assert raw_design(x, m).shape[1] == 2 * m + 1 == basis.design(x, m).shape[1]


def test_orthonormal_basis_is_orthonormal(basis):
    g, w = np.polynomial.legendre.leggauss(300)
    x, w = (g + 1) / 2, w / 2
    phi = basis.design(x)
    assert np.abs(phi.T @ (w[:, None] * phi) - np.eye(phi.shape[1])).max() < 1e-9


def test_chebyshev_evaluation_matches_extended_precision(basis):
    xs = np.random.default_rng(0).uniform(0, 1, 5)
    fast = basis.design(xs)
    for x, row in zip(xs, fast):
        exact = np.array([float(v) for v in basis.phi_exact(mp.mpf(float(x)))])
        assert np.abs(row - exact).max() < 1e-10


def test_orthonormal_basis_spans_same_space_as_raw_basis(basis):
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 40)
    y = rng.standard_normal(40)
    for m in range(0, 4):                         # well-conditioned raw columns: float64 raw fit is trustworthy
        raw = raw_design(x, m)
        fit_raw = raw @ np.linalg.lstsq(raw, y, rcond=None)[0]
        orth = basis.design(x, m)
        fit_orth = orth @ np.linalg.lstsq(orth, y, rcond=None)[0]
        assert np.abs(fit_raw - fit_orth).max() < 1e-7


def test_orthonormal_fit_matches_exact_arithmetic_fit_of_raw_basis(basis):
    """m = 6 (DoF 13): LS fit with the raw sin/cos columns solved in 80-digit arithmetic equals the float64 fit
    in the orthonormal parameterisation."""
    rng = np.random.default_rng(2)
    n, m = 30, 6
    x = rng.uniform(0, 1, n)
    y = rng.standard_normal(n)
    mp.mp.dps = 80
    rows = []
    for xv in x:                                   # raw columns evaluated in 80-digit arithmetic at the exact float inputs
        xm = mp.mpf(float(xv))
        rows.append([mp.mpf(1)] + [f(i * xm) for i in range(1, m + 1) for f in (mp.sin, mp.cos)])
    a = mp.matrix(rows)
    beta = mp.lu_solve(a.T * a, a.T * mp.matrix(y.tolist()))
    fit_exact = np.array([float(v) for v in a * beta])
    orth = basis.design(x, m)
    fit_orth = orth @ np.linalg.lstsq(orth, y, rcond=None)[0]
    assert np.abs(fit_exact - fit_orth).max() < 1e-8


# ------------------------------------------------------------------ least squares and LOO
def _data(n=30, seed=3, m_max=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) ** 2 + 0.2 * rng.standard_normal(n)
    xt = rng.uniform(0, 1, 50)
    return x, y, xt


def test_nested_qr_fit_equals_lstsq_for_every_m(basis):
    x, y, xt = _data()
    m_max = 7
    fits = p1.fit_all_models(basis.design(x, m_max), y, basis.design(xt, m_max), m_max)
    for m in range(m_max + 1):
        a, at = basis.design(x, m), basis.design(xt, m)
        beta = np.linalg.lstsq(a, y, rcond=None)[0]
        assert fits["train_mse"][m] == pytest.approx(np.mean((y - a @ beta) ** 2), rel=1e-9, abs=1e-14)
        assert np.allclose(fits["pred_test"][m], at @ beta, atol=1e-8)
        assert fits["ok"][m]


def test_loo_closed_form_equals_bruteforce_refits(basis):
    x, y, xt = _data()
    m_max = 7
    phi = basis.design(x, m_max)
    fits = p1.fit_all_models(phi, y, basis.design(xt, m_max), m_max)
    for m in range(m_max + 1):
        assert fits["loo"][m] == pytest.approx(p1.loo_bruteforce(phi, y, 2 * m + 1), rel=1e-7)


def test_loo_on_tiny_known_case():
    # constant model, y = (0, 1, 5): the leave-one-out prediction is the mean of the other two points
    y = np.array([0.0, 1.0, 5.0])
    phi = np.ones((3, 1))
    expected = np.mean([(0 - 3.0) ** 2, (1 - 2.5) ** 2, (5 - 0.5) ** 2])
    assert expected == pytest.approx((9 + 2.25 + 20.25) / 3)
    assert p1.loo_bruteforce(phi, y, 1) == pytest.approx(expected)
    assert p1.fit_all_models(phi, y, np.ones((2, 1)), 0)["loo"][0] == pytest.approx(expected)


def test_estimated_risk_is_penalty_times_training_mse():
    e = p1.estimated_risks(0.5, 5, 25)
    p = 5 / 25
    assert e["fpe"] == pytest.approx(0.5 * (1 + p) / (1 - p))
    assert e["gcv"] == pytest.approx(0.5 / (1 - p) ** 2)
    assert e["vc"] == pytest.approx(0.5 * p1.penalty_vc(p, 25))


# ------------------------------------------------------------------ experiment protocol
def test_replication_selects_argmin_of_each_criterion(basis):
    sc = p1.SCENARIO_BY_KEY["noise_n30"]
    rows, diag = p1.run_replication(sc, 5, basis)
    rng_tr, rng_te = p1.make_rngs(sc, 5)
    x = rng_tr.uniform(0, 1, sc.n)
    y = sc.f(x) + sc.sigma * rng_tr.standard_normal(sc.n)
    fits = p1.fit_all_models(basis.design(x, sc.m_max), y, basis.design(np.array([0.5]), sc.m_max), sc.m_max)
    sel = {r["method"]: r for r in rows}
    mse = fits["train_mse"]
    for name in ("fpe", "gcv", "vc"):
        vals = [p1.estimated_risks(mse[k], 2 * k + 1, sc.n)[name] for k in range(sc.m_max + 1)]
        assert sel[name]["m"] == int(np.argmin(vals)) and sel[name]["dof"] == 2 * sel[name]["m"] + 1
    assert sel["cv"]["m"] == int(np.argmin(fits["loo"]))
    assert sel["vc"]["train_mse"] == pytest.approx(mse[sel["vc"]["m"]])
    assert all(sel[k]["risk"] >= sel["oracle"]["risk"] - 1e-15 for k in p1.METHODS)
    assert max(r["dof"] for r in rows) <= sc.n / 2
    assert diag["n_vc_infinite"] == 0                    # p <= 1/2: the VC bound is finite on the whole candidate range


def test_noisy_test_mse_is_clean_risk_plus_noise_variance_on_average(basis):
    sc = p1.SCENARIO_BY_KEY["noise_n30"]
    rows = []
    for rep in range(40):
        r, _ = p1.run_replication(sc, rep, basis, n_test=2000)
        rows += [x for x in r if x["method"] == "vc"]
    diff = np.mean([r["test_mse_noisy"] - r["risk"] for r in rows])
    assert diff == pytest.approx(sc.sigma ** 2, rel=0.1)


def test_reproducible_and_seed_sensitive(basis):
    sc = p1.SCENARIO_BY_KEY["noise_n30"]
    a, _ = p1.run_scenario(sc, 4, basis)
    b, _ = p1.run_scenario(sc, 4, basis)
    c, _ = p1.run_scenario(sc, 4, basis, master_seed=p1.MASTER_SEED + 1)
    assert a == b
    assert [r["risk"] for r in a] != [r["risk"] for r in c]


def test_train_and_test_streams_are_independent_and_rep_specific():
    sc = p1.SCENARIO_BY_KEY["noise_n30"]
    tr0, te0 = p1.make_rngs(sc, 0)
    tr1, _ = p1.make_rngs(sc, 1)
    x0, xt0, x1 = tr0.uniform(size=30), te0.uniform(size=30), tr1.uniform(size=30)
    assert not np.allclose(x0, xt0) and not np.allclose(x0, x1)
    other = p1.make_rngs(p1.SCENARIO_BY_KEY["noise_n100"], 0)[0].uniform(size=30)
    assert not np.allclose(x0, other)


def test_summary_columns_and_percentiles(basis):
    sc = p1.SCENARIO_BY_KEY["noise_n30"]
    rows, _ = p1.run_scenario(sc, 12, basis)
    s = {r["method"]: r for r in p1.summarize(rows, sc)}
    vc = np.array([r["risk"] for r in rows if r["method"] == "vc"])
    assert s["vc"]["risk_p50"] == pytest.approx(np.median(vc)) and s["vc"]["n_reps"] == 12
    assert s["fpe"]["max_dof"] == 15
