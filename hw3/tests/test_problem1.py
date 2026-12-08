"""Problem 1: data handling, batch-SOM mechanics, and the saved map."""
import csv

import numpy as np
import pytest

import som_languages as som

# euro_lang.csv is course material from Moodle and is not redistributed with the repository.
pytestmark = pytest.mark.skipif(not som.DATA.exists(),
                                reason="place the Moodle file euro_lang.csv at hw3/data/euro_lang.csv")


def test_data_is_17_languages_by_270_binary_features():
    names, X = som.load_languages()
    assert X.shape == (17, 270) and len(set(names)) == 17
    assert set(np.unique(X)) <= {0.0, 1.0}
    ones = X.reshape(17, 10, 27).sum(axis=2)          # 10 words x 27 symbols, first 3 letters per word
    assert ones.min() >= 1 and ones.max() <= 3


def test_width_schedule_and_map_geometry():
    s = som.width_schedule()
    assert len(s) == 70 and s[0] == pytest.approx(1.0) and s[-1] == pytest.approx(0.15)
    assert np.all(np.diff(s) < 0)
    z = som.grid_coords()
    assert z.shape == (16, 2) and z.min() == 0 and z.max() == 1
    assert np.allclose(np.unique(z[:, 0]), [0, 1 / 3, 2 / 3, 1])
    h = som.neighborhood(z, 0.5)
    assert np.allclose(np.diag(h), 1) and np.allclose(h, h.T)


def test_one_batch_step_is_kernel_weighted_mean():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(17, 5))
    W, _, hist = som.batch_som(X, seed=3, n_iter=2, s0=0.7, s1=0.4)
    # redo both iterations by hand from the same random initialization
    rng0 = np.random.default_rng(3)
    W0 = X[rng0.choice(17, 16, replace=False)]
    bmu0 = som.best_matching_units(X, W0)
    h = som.neighborhood(som.grid_coords(), 0.7)[:, bmu0]
    Wa = h @ X / h.sum(1, keepdims=True)
    bmu1 = som.best_matching_units(X, Wa)
    h = som.neighborhood(som.grid_coords(), 0.4)[:, bmu1]
    assert np.allclose(W, h @ X / h.sum(1, keepdims=True))
    assert hist[0]["assignment_before_update"] == bmu0.tolist()


def test_deterministic_and_separates_clear_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.05, (8, 4)), rng.normal(5, 0.05, (9, 4))])
    W, bmu, _ = som.batch_som(X, seed=0)
    W2, bmu2, _ = som.batch_som(X, seed=0)
    assert np.array_equal(W, W2) and np.array_equal(bmu, bmu2)
    assert not set(bmu[:8]) & set(bmu[8:])


def test_saved_map_contains_all_17_languages_and_matches_prototypes():
    names, X = som.load_languages()
    W = np.loadtxt(som.OUT_DIR / "prototypes.csv", delimiter=",")
    with open(som.OUT_DIR / "assignments.csv") as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["language"] for r in rows) == sorted(names)
    bmu = som.best_matching_units(X, W)
    D = np.sqrt(som.sq_distances(X, X)) + np.diag(np.full(17, np.inf))
    for r in rows:
        i = names.index(r["language"])
        assert int(r["unit"]) == bmu[i]
        assert float(r["nearest_distance"]) == pytest.approx(D[i].min(), abs=1e-4)
        assert set(r["nearest_language"].split(";")) == {names[j] for j in np.flatnonzero(np.isclose(D[i], D[i].min()))}
    W_now, bmu_now, _ = som.batch_som(X)                 # rerun reproduces the saved map exactly
    assert np.allclose(W_now, W, atol=1e-6) and np.array_equal(bmu_now, bmu)
