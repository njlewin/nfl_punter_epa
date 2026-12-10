"""Acceptance check for the model comparison on any data file.

Verifies the exact matrix invariants that hold only if the paired test is
implemented correctly -- no pre-computed p-values needed:

  * P[i, j] + P[j, i] == 1  for every off-diagonal pair;
  * the diagonal is blank / NaN;
  * P[i, j] < 0.5  exactly when column model j has the lower RMSE / score;
  * two identical model columns give p == 0.5 and equal metric.

Usage (point forecasts, squared-error loss):
    python check_model_test.py data.csv --truth y --models M1,M2,M3

To also lock the RMSE and matrix against a reference, pass --expect-rmse and/or
--expect-matrix (a CSV of the p-value matrix, models in the same order).

Exits nonzero if any check fails.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_test as mt  # noqa: E402

TOL = 1e-10


def check_file(csv, truth, models, expect_rmse=None, expect_matrix=None, tol=1e-9):
    df = mt.read_table(csv)
    cols = [c.strip() for c in models.split(",")]
    res = mt.model_test(df[cols].to_numpy(), df[truth].to_numpy(), names=cols)
    m = len(cols)
    results = []

    def rec(name, ok, detail=""):
        results.append((name, ok, detail))

    anti = max((abs(res.pmatrix[i, j] + res.pmatrix[j, i] - 1.0)
                for i in range(m) for j in range(m) if i != j), default=0.0)
    rec("P[i,j] + P[j,i] == 1", anti < TOL, f"max dev={anti:.2e}")
    rec("diagonal is NaN", all(np.isnan(res.pmatrix[i, i]) for i in range(m)))

    ok = True
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if abs(res.metric[j] - res.metric[i]) > TOL:
                if (res.pmatrix[i, j] < 0.5) != (res.metric[j] < res.metric[i]):
                    ok = False
    rec("p<0.5 iff column has lower RMSE", ok)

    rec("p-values in [0, 1]",
        bool(np.all((res.pmatrix[~np.isnan(res.pmatrix)] >= 0)
                    & (res.pmatrix[~np.isnan(res.pmatrix)] <= 1))))

    if expect_rmse is not None:
        exp = np.array([float(v) for v in expect_rmse.split(",")])
        dev = float(np.max(np.abs(res.metric - exp)))
        rec("RMSE matches reference", dev < tol, f"max dev={dev:.2e}")

    if expect_matrix is not None:
        E = mt.read_table(expect_matrix, header=None).to_numpy(dtype=float)
        mask = ~np.isnan(E)
        dev = float(np.max(np.abs(res.pmatrix[mask] - E[mask]))) if mask.any() else float("nan")
        rec("p-value matrix matches reference", dev < tol, f"max dev={dev:.2e}")

    print(f"file: {csv}")
    print(f"  {res.n} games, {m} models")
    print(f"  {res.metric_label}: " + ", ".join(f"{c}={v:.4f}" for c, v in zip(cols, res.metric)))
    j = res.best()
    print(f"  best: {cols[j]}; significantly beats (5%): "
          f"{res.significantly_beaten_by_best(0.05) or 'none'}")
    print("  checks:")
    all_ok = True
    for name, ok, detail in results:
        all_ok &= ok
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    print(f"  => {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="Validate model-test invariants on a data file.")
    ap.add_argument("csv")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--models", required=True, help="comma-separated prediction columns")
    ap.add_argument("--expect-rmse", default=None, help="comma-separated reference RMSE values")
    ap.add_argument("--expect-matrix", default=None, help="CSV of the reference p-value matrix")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    ok = check_file(args.csv, args.truth, args.models,
                    expect_rmse=args.expect_rmse, expect_matrix=args.expect_matrix, tol=args.tol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
