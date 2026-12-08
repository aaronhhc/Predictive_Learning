"""Markdown tables for the report, generated from results/.

    python report/tables.py          # print the tables (pasted into final_homework3.md)
    python report/check_numbers.py   # verify the report still matches results/
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def g3(v):
    return f"{float(v):#.3g}"


def som_table():
    rows = list(csv.DictReader(open(RES / "problem1/assignments.csv")))
    out = ["| Unit (row, col) | Language | Distance to prototype | Nearest language in input space (distance) |",
           "| :-- | :-- | --: | :-- |"]
    for r in rows:
        near = r["nearest_language"].replace(";", ", ")
        out.append(f"| ({r['row']}, {r['col']}) | {r['language']} | {float(r['distance_to_prototype']):.2f} "
                   f"| {near} ({float(r['nearest_distance']):.2f}) |")
    return "\n".join(out)


def gradcheck_table():
    rep = json.load(open(RES / "problem2/gradient_check.json"))
    names = {"bce": "sigmoid + binary NLL", "softmax": "softmax + multiclass NLL", "mse": "linear + squared error"}
    out = ["| Output / loss | Hidden activation | Parameters | Max. relative error |", "| :-- | :-- | --: | --: |"]
    for c in rep["cases"]:
        mant, exp = f"{c['max_relative_error']:.1e}".split("e")
        out.append(f"| {names[c['loss']]} (K = {c['K']}) | {c['hidden']} | {c['parameters']} "
                   f"| ${mant}\\times10^{{{int(exp)}}}$ |")
    return "\n".join(out)


def regression_table():
    rows = list(csv.DictReader(open(RES / "problem3/summary.csv")))
    out = ["| $m$ | RBF train MSE | RBF grid MSE | MLP train MSE | MLP grid MSE | MLP restarts meeting a stop test |",
           "| --: | --: | --: | --: | --: | --: |"]
    for r in rows:
        out.append(f"| {r['m']} | {g3(r['rbf_train_mse'])} | {g3(r['rbf_grid_mse'])} | {g3(r['mlp_train_mse'])} "
                   f"| {g3(r['mlp_grid_mse'])} | {r['mlp_restarts_converged']}/10 |")
    return "\n".join(out)


def rbf_comparison_table():
    rows = list(csv.DictReader(open(RES / "problem3/summary.csv")))
    out = ["| $m$ | Ordinary: $s$ | rank | LOO MSE | grid MSE | Full-rank: $s$ | rank | LOO MSE | grid MSE |",
           "| --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for r in rows:
        cells = [r["m"]]
        for t in ("rbf", "rbf_fr"):
            cells += [g3(r[f"{t}_width"]), f"{r[f'{t}_rank']}/{int(r['m']) + 1}", g3(r[f"{t}_loo_mse"]),
                      g3(r[f"{t}_grid_mse"])]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    for t in (som_table(), gradcheck_table(), regression_table(), rbf_comparison_table()):
        print(t, end="\n\n")
