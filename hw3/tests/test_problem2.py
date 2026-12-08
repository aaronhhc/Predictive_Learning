"""Problem 2: backpropagation gradients agree with finite differences."""
import json

import numpy as np
import pytest

import backprop as bp


@pytest.mark.parametrize("loss,hidden,k", [("bce", "logistic", 1), ("bce", "tanh", 1),
                                           ("softmax", "logistic", 3), ("softmax", "tanh", 4),
                                           ("mse", "tanh", 1), ("mse", "logistic", 1)])
def test_backprop_matches_finite_differences(loss, hidden, k):
    case = bp.check_case(loss, hidden, seed=11, k=k)
    assert case["max_relative_error"] < 1e-6


def test_output_delta_is_prediction_minus_target_over_n():
    rng = np.random.default_rng(0)
    Z, Y = rng.normal(size=(6, 1)), rng.integers(0, 2, (6, 1)).astype(float)
    _, D = bp.loss_and_output_delta(Z, Y, "bce")
    assert np.allclose(D, (1 / (1 + np.exp(-Z)) - Y) / 6)
    Zs, T = rng.normal(size=(5, 3)), np.eye(3)[[0, 2, 1, 1, 0]]
    _, Ds = bp.loss_and_output_delta(Zs, T, "softmax")
    P = np.exp(Zs) / np.exp(Zs).sum(1, keepdims=True)
    assert np.allclose(Ds, (P - T) / 5)


def test_bce_is_stable_for_extreme_logits():
    value, D = bp.loss_and_output_delta(np.array([[800.0], [-800.0]]), np.array([[0.0], [1.0]]), "bce")
    assert np.isfinite(value) and value == pytest.approx(800.0) and np.all(np.isfinite(D))


def test_gradient_descent_reduces_log_likelihood_loss():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 2))
    Y = (X[:, :1] * X[:, 1:] > 0).astype(float)           # XOR-like, needs the hidden layer
    p = bp.init_params(2, 6, 1, rng)
    start = bp.loss_and_grad(p, X, Y, "tanh", "bce")[0]
    for _ in range(2000):
        _, g = bp.loss_and_grad(p, X, Y, "tanh", "bce")
        p = bp.gradient_step(p, g, lr=0.5)
    assert bp.loss_and_grad(p, X, Y, "tanh", "bce")[0] < 0.5 * start


def test_saved_gradient_check():
    report = json.loads((bp.OUT_DIR / "gradient_check.json").read_text())
    assert len(report["cases"]) == 4
    assert all(c["max_relative_error"] < 1e-6 for c in report["cases"])
