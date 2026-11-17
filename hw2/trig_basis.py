"""Trigonometric model of Homework 2, Problem 1.

    f_m(x) = b + sum_{i=1}^m [ w_i sin(i x) + v_i cos(i x) ],   DoF = 2m + 1.

On x in [0, 1] the raw columns 1, sin(x), cos(x), sin(2x), cos(2x), ... are almost linearly dependent
(the frequency spacing is 1 rad, but orthogonality on [0, 1] would need 2*pi), so the raw design matrix
is numerically rank deficient in double precision once DoF is around 15.  The model itself (the function
space V_m = span{1, sin(ix), cos(ix): i <= m}) is not changed.  What is changed is the *parameterisation*
used for the least-squares computation:

* Build the Gram matrix G_jk = int_0^1 b_j(x) b_k(x) dx of the raw basis in closed form, in extended
  precision (mpmath), with the order 1, sin x, cos x, sin 2x, cos 2x, ...
* Cholesky G = L L^T and phi = L^{-1} b.  The phi_j are orthonormal in L2[0, 1] and phi_0..phi_{2m} span
  exactly V_m for every m (Gram-Schmidt in the raw order), so least-squares fits, fitted values, hat matrices
  and DoF are mathematically identical to those of the raw basis.
* Each phi_j is tabulated at Chebyshev nodes in extended precision, rounded to float64, and evaluated as a
  Chebyshev series, which is cheap and accurate (about 1e-12).

The change of basis is exact, but the downstream least squares are done in double precision on the *sampled* matrix,
whose conditioning grows with DoF/n even for an L2-orthonormal basis.  The fits were validated against arbitrary-
precision raw-basis least squares only for the candidate range used in Problem 1 (DoF <= n/2); at larger DoF (about
DoF >= 0.9 n for n = 100) the double-precision fits are demonstrably wrong (see tests/test_problem1_adversarial.py).
"""
from __future__ import annotations

import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as cheb


def raw_design(x, m):
    """Prescribed basis: columns 1, sin(x), cos(x), ..., sin(m x), cos(m x)  (shape len(x) x (2m+1))."""
    x = np.asarray(x, dtype=float)
    cols = [np.ones_like(x)]
    for i in range(1, m + 1):
        cols.append(np.sin(i * x))
        cols.append(np.cos(i * x))
    return np.column_stack(cols)


def _term(j):
    """Raw basis function j as (kind, frequency): 0 -> const, odd -> sin, even -> cos."""
    if j == 0:
        return "1", 0
    return ("s", (j + 1) // 2) if j % 2 == 1 else ("c", j // 2)


def gram_matrix(m_max, dps):
    """Exact (high-precision) Gram matrix of the raw basis on [0, 1] with respect to dx."""
    mp.mp.dps = dps
    one = mp.mpf(1)

    def int_cos(c):  # int_0^1 cos(c x) dx
        return one if c == 0 else mp.sin(c) / c

    def int_sin(c):  # int_0^1 sin(c x) dx
        return mp.mpf(0) if c == 0 else (1 - mp.cos(c)) / c

    k = 2 * m_max + 1
    g = mp.zeros(k, k)
    for a in range(k):
        for b in range(k):
            ka, ia = _term(a)
            kb, ib = _term(b)
            if ka == "1" and kb == "1":
                v = one
            elif ka == "1":
                v = int_cos(ib) if kb == "c" else int_sin(ib)
            elif kb == "1":
                v = int_cos(ia) if ka == "c" else int_sin(ia)
            elif ka == "s" and kb == "s":
                v = (int_cos(ia - ib) - int_cos(ia + ib)) / 2
            elif ka == "c" and kb == "c":
                v = (int_cos(ia - ib) + int_cos(ia + ib)) / 2
            elif ka == "s" and kb == "c":  # int sin(ia x) cos(ib x)
                v = (int_sin(ia + ib) + int_sin(ia - ib)) / 2
            else:  # kb == "s", ka == "c"
                v = (int_sin(ia + ib) + int_sin(ib - ia)) / 2
            g[a, b] = v
    return g


class OrthonormalTrigBasis:
    """L2[0,1]-orthonormal basis phi_0..phi_{2 m_max} with span(phi_0..phi_{2m}) = V_m for every m <= m_max."""

    def __init__(self, m_max, dps=None, n_nodes=None):
        self.m_max = int(m_max)
        self.n_cols = 2 * self.m_max + 1
        self.dps = int(dps or 150 + 3 * self.n_cols)
        self.n_nodes = int(n_nodes or 64 + 2 * self.m_max)
        mp.mp.dps = self.dps
        gram = gram_matrix(self.m_max, self.dps)
        chol = mp.cholesky(gram)
        self._linv = chol ** -1
        t_nodes = [mp.cos(mp.pi * (k + mp.mpf(1) / 2) / self.n_nodes) for k in range(self.n_nodes)]
        vals = np.zeros((self.n_nodes, self.n_cols))
        for k, t in enumerate(t_nodes):
            vals[k] = [float(v) for v in self.phi_exact(mp.mpf((t + 1) / 2))]
        self._coef = cheb.chebfit(np.array([float(t) for t in t_nodes]), vals, self.n_nodes - 1)

    def phi_exact(self, x):
        """All phi_j(x) at one point in extended precision (used only for tabulation and for tests)."""
        mp.mp.dps = self.dps
        x = mp.mpf(x)
        b = [mp.mpf(1)]
        for i in range(1, self.m_max + 1):
            b += [mp.sin(i * x), mp.cos(i * x)]
        return [mp.fsum(self._linv[j, l] * b[l] for l in range(j + 1)) for j in range(self.n_cols)]

    def design(self, x, m=None):
        """phi_0..phi_{2m} evaluated at x, shape len(x) x (2m+1); m=None gives all columns."""
        x = np.asarray(x, dtype=float)
        k = self.n_cols if m is None else 2 * m + 1
        full = cheb.chebvander(2.0 * x - 1.0, self.n_nodes - 1) @ self._coef
        return full[:, :k]
