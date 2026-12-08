"""Problem 2: backpropagation for a single-hidden-layer MLP, with a finite-difference check.

The same forward/backward code serves three output/loss pairs:

* ``bce``      sigmoid output + negative log-likelihood (binary cross-entropy)  -- Problem 2
* ``softmax``  softmax output + multiclass cross-entropy                       -- Problem 2 extension
* ``mse``      linear output + mean squared error                              -- Problem 3(b) regression

Conventions (they match the report): X is n x d with one sample per row, W1 is m x d, b1 has m
entries, W2 is K x m, b2 has K entries. The loss is the *mean* over the n samples, so every
gradient carries a 1/n factor. ``python backprop.py`` writes results/problem2/gradient_check.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "problem2"

# activation g and its derivative written in terms of the activation value h = g(a)
ACTIVATIONS = {
    "logistic": (expit, lambda h: h * (1.0 - h)),
    "tanh": (np.tanh, lambda h: 1.0 - h * h),
}
PARAM_NAMES = ("W1", "b1", "W2", "b2")


def init_params(d: int, m: int, k: int, rng: np.random.Generator, scale: float = 0.5) -> dict:
    return {"W1": rng.normal(0.0, scale, (m, d)), "b1": rng.normal(0.0, scale, m),
            "W2": rng.normal(0.0, scale, (k, m)), "b2": rng.normal(0.0, scale, k)}


def forward(params: dict, X: np.ndarray, hidden: str):
    """Return hidden pre-activations A (n x m), hidden outputs H (n x m) and output pre-activations Z (n x K)."""
    g, _ = ACTIVATIONS[hidden]
    A = X @ params["W1"].T + params["b1"]
    H = g(A)
    Z = H @ params["W2"].T + params["b2"]
    return A, H, Z


def predict(params: dict, X: np.ndarray, hidden: str, loss: str) -> np.ndarray:
    Z = forward(params, X, hidden)[2]
    if loss == "bce":
        return expit(Z)
    if loss == "softmax":
        return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))
    return Z


def loss_and_output_delta(Z: np.ndarray, Y: np.ndarray, loss: str):
    """Mean loss and dL/dZ (n x K). Per sample, dl/dz is (y_hat - y) for bce/softmax and 2(y_hat - y) for mse."""
    n = Z.shape[0]
    if loss == "bce":
        # -[y log s(z) + (1-y) log(1-s(z))] = log(1 + e^z) - y z, evaluated stably
        value = np.mean(np.logaddexp(0.0, Z) - Y * Z)
        delta = expit(Z) - Y
    elif loss == "softmax":
        log_p = Z - logsumexp(Z, axis=1, keepdims=True)
        value = -np.mean(np.sum(Y * log_p, axis=1))
        delta = np.exp(log_p) - Y
    elif loss == "mse":
        value = np.mean((Z - Y) ** 2)
        delta = 2.0 * (Z - Y)
    else:
        raise ValueError(f"unknown loss {loss!r}")
    return value, delta / n


def loss_and_grad(params: dict, X: np.ndarray, Y: np.ndarray, hidden: str, loss: str):
    """Mean loss and its gradient with respect to every parameter, by backpropagation."""
    _, dg = ACTIVATIONS[hidden]
    _, H, Z = forward(params, X, hidden)
    value, D_out = loss_and_output_delta(Z, Y, loss)      # output error terms, n x K
    D_hid = (D_out @ params["W2"]) * dg(H)                # hidden error terms, n x m
    grads = {"W2": D_out.T @ H, "b2": D_out.sum(axis=0),
             "W1": D_hid.T @ X, "b1": D_hid.sum(axis=0)}
    return value, grads


def gradient_step(params: dict, grads: dict, lr: float) -> dict:
    """One gradient-descent update w <- w - lr * dL/dw."""
    return {k: params[k] - lr * grads[k] for k in PARAM_NAMES}


def numerical_grad(params: dict, X, Y, hidden: str, loss: str, eps: float = 1e-6) -> dict:
    """Central finite differences of the mean loss, one parameter at a time."""
    out = {}
    for name in PARAM_NAMES:
        g = np.zeros_like(params[name])
        for idx in np.ndindex(params[name].shape):
            plus = {k: v.copy() for k, v in params.items()}
            minus = {k: v.copy() for k, v in params.items()}
            plus[name][idx] += eps
            minus[name][idx] -= eps
            g[idx] = (loss_and_grad(plus, X, Y, hidden, loss)[0]
                      - loss_and_grad(minus, X, Y, hidden, loss)[0]) / (2 * eps)
        out[name] = g
    return out


def max_relative_error(a: dict, b: dict) -> float:
    va = np.concatenate([a[k].ravel() for k in PARAM_NAMES])
    vb = np.concatenate([b[k].ravel() for k in PARAM_NAMES])
    return float(np.max(np.abs(va - vb) / np.maximum(1e-8, np.abs(va) + np.abs(vb))))


def check_case(loss: str, hidden: str, seed: int, n: int = 8, d: int = 3, m: int = 4, k: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if loss == "bce":
        Y = rng.integers(0, 2, size=(n, 1)).astype(float)
    elif loss == "softmax":
        Y = np.eye(k)[rng.integers(0, k, size=n)]
    else:
        Y = rng.normal(size=(n, 1))
    params = init_params(d, m, Y.shape[1], rng)
    value, analytic = loss_and_grad(params, X, Y, hidden, loss)
    numeric = numerical_grad(params, X, Y, hidden, loss)
    n_par = sum(params[p].size for p in PARAM_NAMES)
    return {"loss": loss, "hidden": hidden, "n": n, "d": d, "m": m, "K": Y.shape[1], "parameters": n_par,
            "loss_value": float(value), "max_relative_error": max_relative_error(analytic, numeric)}


def main():
    cases = [check_case("bce", "logistic", seed=0), check_case("bce", "tanh", seed=1),
             check_case("softmax", "logistic", seed=2, k=3), check_case("mse", "tanh", seed=3)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"method": "central differences, eps = 1e-6, float64",
              "relative_error": "|analytic - numeric| / max(1e-8, |analytic| + |numeric|), max over all parameters",
              "cases": cases}
    (OUT_DIR / "gradient_check.json").write_text(json.dumps(report, indent=2) + "\n")
    for c in cases:
        print(f"{c['loss']:8s} hidden={c['hidden']:8s} K={c['K']} params={c['parameters']:3d} "
              f"max rel. error = {c['max_relative_error']:.2e}")


if __name__ == "__main__":
    main()
