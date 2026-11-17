"""Adversarial checks for Problem 1 (added after the Codex primary audit, finding P1-1).

They show why double-precision fits at DoF close to n must not be trusted, why the QR-diagonal safeguard alone does not
detect the problem, that the production pipeline no longer evaluates such candidates, and that the hardest cases inside
the retained range DoF <= n/2 agree with exact raw-basis least squares (computed independently in mpmath).
"""
import json
import math

import numpy as np
import pytest

import problem1_model_selection as p1
import validate_problem1_highprecision as hp
from trig_basis import OrthonormalTrigBasis


@pytest.fixture(scope="module")
def basis_full():
    return OrthonormalTrigBasis(48)                       # DoF up to 97: the withdrawn extended range for n = 100


def _float_fit(key, rep, m, basis):
    x, y, xt, ft = hp.data(key, rep)
    fits = p1.fit_all_models(basis.design(x, m), y, basis.design(xt, m), m)
    fits["risk"] = [float(np.mean((pr - ft) ** 2)) for pr in fits["pred_test"]]
    return x, fits


@pytest.mark.parametrize("key, rep, dof_float, dof_exact", [("sinesq_n100", 224, 97, 11), ("noise_n100", 105, 95, 1)])
def test_withdrawn_extended_range_gives_wrong_fits_and_wrong_fpe_choice(basis_full, key, rep, dof_float, dof_exact):
    n = 100
    x, fits = _float_fit(key, rep, 48, basis_full)
    fpe_float = [p1.penalty_fpe((2 * m + 1) / n) * fits["train_mse"][m] if fits["ok"][m] else math.inf for m in range(49)]
    assert 2 * p1.select_min(fpe_float) + 1 == dof_float                      # what the withdrawn run reported

    exact = hp.oracle(key, rep, 48, 250)                                      # 250-digit raw sin/cos least squares
    sel, _ = hp.selections(exact, n)
    assert 2 * sel["fpe"] + 1 == dof_exact                                    # the correct FPE choice
    m = (dof_float - 1) // 2
    assert float(exact[m]["train_mse"]) > 2.5 * fits["train_mse"][m]          # float64 badly underestimates the fit error
    assert float(exact[m]["risk"]) > 1e25 * fits["risk"][m]                   # and the risk is wrong by > 25 orders

    # The unpivoted QR-diagonal safeguard accepted this candidate although the sampled design has lost numerical rank.
    assert fits["ok"][m]
    s = np.linalg.svd(basis_full.design(x, m), compute_uv=False)
    assert int((s > s[0] * np.finfo(float).eps * n).sum()) < 2 * m + 1


def test_production_pipeline_only_evaluates_dof_up_to_half_n():
    for sc in p1.SCENARIOS:
        assert 2 * sc.m_max + 1 <= sc.n / 2 < 2 * (sc.m_max + 1) + 1
    sc = p1.SCENARIO_BY_KEY["noise_n100"]
    rows, diag = p1.run_replication(sc, 105, OrthonormalTrigBasis(sc.m_max))
    assert diag["n_vc_infinite"] == 0 and max(r["dof"] for r in rows) <= 49
    assert {r["method"]: r["dof"] for r in rows}["fpe"] == 1                  # the audited counterexample is now correct


@pytest.mark.parametrize("key, rep", [("sinesq_n100", 211), ("sinesq_n100", 12), ("sinesq_n100", 178),
                                      ("noise_n30", 145), ("noise_n30", 82), ("noise_n100", 225)])
def test_hard_cases_in_retained_range_agree_with_exact_least_squares(key, rep):
    """Tail realizations (largest selected or candidate risks) inside DoF <= n/2."""
    sc = p1.SCENARIO_BY_KEY[key]
    basis = OrthonormalTrigBasis(sc.m_max)
    rows, _ = p1.run_replication(sc, rep, basis)
    exact = hp.oracle(key, rep, sc.m_max, hp.DPS[sc.n])
    sel, _ = hp.selections(exact, sc.n)
    for r in rows:
        assert r["m"] == sel[r["method"]], r["method"]                        # every selection is the exact one
        assert r["risk"] == pytest.approx(float(exact[r["m"]]["risk"]), rel=1e-3)
        assert r["train_mse"] == pytest.approx(float(exact[r["m"]]["train_mse"]), rel=1e-4)
    # candidates excluded from CV by the tolerance still have a finite exact LOO value: excluded, not undefined
    for e in exact:
        if e["min_1mh"] < p1.LOO_TOL:
            assert e["min_1mh"] > 0 and math.isfinite(float(e["loo"]))


def test_sklearn_style_singular_value_cutoff_is_what_breaks_loo_not_the_model():
    """A loose singular-value cutoff (like sklearn's default tol=1e-6) changes the LOO value at DoF 19 for n = 30;
    the full-rank solution (cutoff 1e-12) reproduces the exact value."""
    basis = OrthonormalTrigBasis(9)
    x, y, _, _ = hp.data("noise_n30", 0)
    phi = basis.design(x, 9)
    exact = float(hp.oracle("noise_n30", 0, 9, 80)[9]["loo"])

    def loo(cut):
        err = []
        for i in range(30):
            keep = np.arange(30) != i
            beta, *_ = np.linalg.lstsq(phi[keep], y[keep], rcond=cut)
            err.append(y[i] - phi[i] @ beta)
        return float(np.mean(np.square(err)))

    assert loo(1e-12) == pytest.approx(exact, rel=1e-5)
    assert abs(loo(1e-6) - exact) / exact > 0.5


def _validator_args(saved, outdir):
    return ["--scenarios", "noise_n30", "--reps", "2", "--workers", "1", "--dps-check", "1", "--no-counterexamples",
            "--saved", str(saved), "--outdir", str(outdir)]


def test_validator_passes_on_true_evidence_and_fails_on_corrupted_evidence(tmp_path):
    import csv
    import json
    src = hp.DEFAULT_SAVED
    clean, bad = tmp_path / "clean.csv", tmp_path / "corrupted.csv"
    rows = list(csv.DictReader(open(src, newline="")))
    fields = list(rows[0].keys())
    for path, corrupt in ((clean, False), (bad, True)):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                r = dict(r)
                if corrupt and r["scenario"] == "noise_n30" and r["rep"] == "0" and r["method"] == "fpe":
                    r["m"] = str(int(r["m"]) + 1)                                   # a wrong saved FPE selection
                w.writerow(r)
    hp.main(_validator_args(clean, tmp_path / "ok"))                               # returns normally (exit status 0)
    assert json.loads((tmp_path / "ok" / "highprecision_validation_summary.json").read_text())["invariant_failures"] == []

    with pytest.raises(SystemExit) as exc:
        hp.main(_validator_args(bad, tmp_path / "fail"))
    assert exc.value.code == 1
    summary = json.loads((tmp_path / "fail" / "highprecision_validation_summary.json").read_text())   # diagnostics kept
    assert summary["noise_n30"]["selection_mismatches"]["fpe"] == 1
    assert any("fpe" in f for f in summary["invariant_failures"])


def test_check_invariants_flags_each_failure_type():
    ok = {"noise_n30": {"selection_mismatches": {"fpe": 0, "gcv": 0, "vc": 0, "cv": 0, "oracle": 0},
                        "cv_selection_changes_if_tolerance_removed": 0,
                        "production_exclusions_match_exact_rule_in_all_reps": True},
          "precision_checks": [{"scenario": "noise_n30", "rep": 0, "max_relchange": 0.0}]}
    assert hp.check_invariants(ok, ["noise_n30"]) == []
    for path, value in ((("noise_n30", "cv_selection_changes_if_tolerance_removed"), 1),
                        (("noise_n30", "production_exclusions_match_exact_rule_in_all_reps"), False)):
        bad = json.loads(json.dumps(ok))
        bad[path[0]][path[1]] = value
        assert len(hp.check_invariants(bad, ["noise_n30"])) == 1
    bad = json.loads(json.dumps(ok))
    bad["precision_checks"][0]["max_relchange"] = 1e-6
    assert len(hp.check_invariants(bad, ["noise_n30"])) == 1
