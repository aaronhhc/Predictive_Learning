"""Problem 1: batch SOM clustering of 17 European languages (Section 6.7 procedure).

Settings fixed by Section 6.7: batch SOM, 4 x 4 map, Euclidean distance in the 270-dimensional input
space, neighborhood width decreasing from 1 to 0.15, 70 iterations.

Implementation choices (not specified in the excerpt):
* map units on a rectangular, non-toroidal grid with coordinates scaled to the unit square,
  i.e. {0, 1/3, 2/3, 1}^2, so the neighborhood widths 1 and 0.15 are fractions of the map side
  (equivalently 3 and 0.45 lattice spacings between adjacent units);
* Gaussian neighborhood h_jk = exp(-|z_j - z_k|^2 / (2 s^2)) on those map coordinates;
* exponential width schedule s_t = 1 * (0.15 / 1)^(t / 69), t = 0..69 (first update s = 1, last s = 0.15);
* initial prototypes = 16 distinct training vectors drawn at random with a fixed seed (SEED = 0);
* BMU ties go to the lowest unit index (row-major order).

``python som_languages.py`` writes results/problem1/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "euro_lang.csv"
OUT_DIR = ROOT / "results" / "problem1"

ROWS, COLS = 4, 4
SIGMA_INIT, SIGMA_FINAL = 1.0, 0.15
N_ITER = 70
SEED = 0
SENSITIVITY_SEEDS = range(1, 51)   # supporting stability check only; never used to pick the reported map


def load_languages(path: Path = DATA):
    """Read the 270 x 17 feature table and return (names, X) with X = 17 samples x 270 features."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    names, table = rows[0], np.array(rows[1:], dtype=float)
    if table.shape != (270, 17) or len(names) != 17:
        raise ValueError(f"unexpected table shape {table.shape}")
    return names, table.T.copy()


def grid_coords(rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """Map coordinates of the units in row-major order, scaled to [0, 1] x [0, 1]."""
    r, c = np.divmod(np.arange(rows * cols), cols)
    return np.column_stack([c / (cols - 1), r / (rows - 1)])


def width_schedule(n_iter: int = N_ITER, s0: float = SIGMA_INIT, s1: float = SIGMA_FINAL) -> np.ndarray:
    return s0 * (s1 / s0) ** (np.arange(n_iter) / (n_iter - 1))


def neighborhood(coords: np.ndarray, sigma: float) -> np.ndarray:
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2.0 * sigma ** 2))


def sq_distances(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - W[None, :, :]) ** 2).sum(-1)


def best_matching_units(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.argmin(sq_distances(X, W), axis=1)   # argmin returns the first index on ties


def batch_som(X: np.ndarray, seed: int = SEED, rows: int = ROWS, cols: int = COLS,
              n_iter: int = N_ITER, s0: float = SIGMA_INIT, s1: float = SIGMA_FINAL):
    """Standard batch SOM. Returns prototypes W (units x features), final BMUs and an iteration history."""
    coords = grid_coords(rows, cols)
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), size=rows * cols, replace=len(X) < rows * cols)].copy()
    history = []
    for sigma in width_schedule(n_iter, s0, s1):
        bmu = best_matching_units(X, W)                      # 1. partition step
        h = neighborhood(coords, sigma)[:, bmu]              # units x samples kernel weights h(j, bmu(i))
        W = (h @ X) / h.sum(axis=1, keepdims=True)           # 2. kernel-weighted means (denominator > 0)
        history.append({"sigma": float(sigma), "assignment_before_update": bmu.tolist()})
    bmu = best_matching_units(X, W)
    return W, bmu, history


def quantization_error(X: np.ndarray, W: np.ndarray, bmu: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(X - W[bmu], axis=1)))


def u_matrix(W: np.ndarray, rows: int = ROWS, cols: int = COLS) -> np.ndarray:
    """Mean Euclidean distance from each prototype to its 4-connected map neighbours."""
    U = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            nb = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                  if 0 <= r + dr < rows and 0 <= c + dc < cols]
            U[r, c] = np.mean([np.linalg.norm(W[r * cols + c] - W[a * cols + b]) for a, b in nb])
    return U


def plot_map(names, bmu, W, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    U = u_matrix(W)
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    span = U.max() - U.min()
    # light-to-medium shading only, so the labels stay readable; darker = farther from map neighbours
    im = ax.imshow(U, cmap="Blues", vmin=U.min() - 0.3 * span, vmax=U.max() + 0.9 * span)
    for unit in range(ROWS * COLS):
        r, c = divmod(unit, COLS)
        members = [names[i] for i in np.flatnonzero(bmu == unit)]
        ax.text(c - 0.46, r - 0.42, f"({r},{c})", fontsize=7.5, color="#555", va="top")
        ax.text(c, r + 0.05, "\n".join(members), ha="center", va="center", fontsize=10.5,
                fontweight="bold" if members else "normal")
    ax.set_xticks(np.arange(COLS) + 0.5, minor=True)
    ax.set_yticks(np.arange(ROWS) + 0.5, minor=True)
    ax.grid(which="minor", color="k", linewidth=1.2)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("U-matrix: mean distance to neighbouring prototypes")
    cb.ax.set_ylim(U.min(), U.max())
    ax.set_title("4 x 4 batch SOM of 17 European languages (seed 0)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def sensitivity(X: np.ndarray, seeds) -> dict:
    """How often each language pair shares a unit across other random initializations."""
    same = np.zeros((len(X), len(X)))
    qe = []
    for s in seeds:
        W, bmu, _ = batch_som(X, seed=s)
        same += bmu[:, None] == bmu[None, :]
        qe.append(quantization_error(X, W, bmu))
    return {"seeds": list(seeds), "same_unit_fraction": same / len(seeds), "qe": np.array(qe)}


def main():
    names, X = load_languages()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W, bmu, history = batch_som(X)
    qe = quantization_error(X, W, bmu)
    D = np.sqrt(np.maximum(sq_distances(X, X), 0.0))
    np.fill_diagonal(D, np.inf)

    last_change = max((t for t in range(1, N_ITER)
                       if history[t]["assignment_before_update"] != history[t - 1]["assignment_before_update"]),
                      default=0)
    final_changed = bmu.tolist() != history[-1]["assignment_before_update"]

    with open(OUT_DIR / "assignments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "unit", "row", "col", "distance_to_prototype", "nearest_language", "nearest_distance"])
        for i in np.lexsort((np.arange(len(names)), bmu)):
            r, c = divmod(int(bmu[i]), COLS)
            near = np.flatnonzero(np.isclose(D[i], D[i].min()))      # keep ties (e.g. Hungarian)
            w.writerow([names[i], int(bmu[i]), r, c, f"{np.linalg.norm(X[i] - W[bmu[i]]):.4f}",
                        ";".join(names[j] for j in near), f"{D[i].min():.4f}"])

    sens = sensitivity(X, SENSITIVITY_SEEDS)
    groups = [[names[i] for i in np.flatnonzero(bmu == u)] for u in range(ROWS * COLS)]
    pair_stability = {}
    for g in groups:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                i, j = names.index(g[a]), names.index(g[b])
                pair_stability[f"{g[a]}-{g[b]}"] = float(sens["same_unit_fraction"][i, j])

    summary = {
        "data": {"file": "data/euro_lang.csv", "raw_shape": [270, 17], "samples": len(names), "features": X.shape[1],
                 "ones_per_27_dim_block_min_max": [int(X.reshape(17, 10, 27).sum(2).min()),
                                                   int(X.reshape(17, 10, 27).sum(2).max())]},
        "settings": {"map": f"{ROWS}x{COLS} rectangular, non-toroidal, coordinates in [0,1]^2",
                     "algorithm": "batch SOM", "distance": "Euclidean (input space)",
                     "neighborhood": "Gaussian exp(-d^2/(2 s^2)) on map coordinates",
                     "width_schedule": "s_t = 1.0 * 0.15^(t/69), t = 0..69", "iterations": N_ITER,
                     "initialization": "16 distinct training vectors drawn at random", "seed": SEED},
        "quantization_error": qe,
        "occupied_units": int(len(set(bmu.tolist()))),
        "last_iteration_with_assignment_change": int(last_change),
        "assignment_changed_by_last_update": bool(final_changed),
        "units": {f"({u // COLS},{u % COLS})": g for u, g in enumerate(groups)},
        "sensitivity": {"seeds": f"{min(SENSITIVITY_SEEDS)}..{max(SENSITIVITY_SEEDS)}",
                        "qe_min_median_max": [float(sens["qe"].min()), float(np.median(sens["qe"])),
                                              float(sens["qe"].max())],
                        "pairs_sharing_a_unit_in_seed0_map__fraction_of_other_seeds_also_sharing": pair_stability},
    }
    (OUT_DIR / "som_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    np.savetxt(OUT_DIR / "prototypes.csv", W, delimiter=",", fmt="%.6f")
    plot_map(names, bmu, W, OUT_DIR / "som_map.png")

    print(f"QE = {qe:.4f}; occupied units = {summary['occupied_units']}; last assignment change at t = {last_change}")
    for u, g in summary["units"].items():
        if g:
            print(f"  unit {u}: {', '.join(g)}")
    print("pair stability over other seeds:", {k: round(v, 2) for k, v in pair_stability.items()})
    print("QE over other seeds (min/median/max):", [round(v, 3) for v in summary["sensitivity"]["qe_min_median_max"]])


if __name__ == "__main__":
    main()
