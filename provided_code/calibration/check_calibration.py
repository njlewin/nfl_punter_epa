"""Acceptance check for binned statistics / calibration on any data file.

Verifies the invariants that hold only if the binning and SE are correct -- no
pre-computed table needed:

  * counts sum to the number of (included, non-missing) rows;
  * the count-weighted mean of the per-bin means equals the overall mean;
  * for a 0/1 outcome, Stderr Actual == mult * sqrt(w(1-w)/n);
  * bin edges are strictly increasing.

Usage:
    python check_calibration.py data.csv --pred p --actual y [--include c]
                                 [--bins 10] [--method equal_width|equal_count]

To lock the table against a reference (e.g. the add-in), pass --expect ref.csv
with columns Bin, Count, Avg Predicted, Avg Actual, Stderr Actual.

Exits nonzero if any check fails.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibration as cal  # noqa: E402

TOL = 1e-9


def check_file(csv, pred, actual, include=None, bins=10, method="equal_width",
               stderr_mult=2.0, expect=None, tol=1e-9):
    df = cal.read_table(csv)
    p = df[pred].to_numpy(dtype=float)
    a = df[actual].to_numpy(dtype=float)
    inc = df[include].to_numpy() if include else None
    st = cal.binned_stats(p, a, bins=bins, method=method, include=inc, stderr_mult=stderr_mult)

    mask = ~(np.isnan(p) | np.isnan(a))
    if inc is not None:
        mask &= np.asarray(inc, float) > 0
    n_used = int(mask.sum())
    results = []

    def rec(name, ok, detail=""):
        results.append((name, ok, detail))

    rec("counts sum to rows used", int(st["Count"].sum()) == n_used,
        f"{int(st['Count'].sum())} vs {n_used}")

    nz = st["Count"] > 0
    wmean = float((st.loc[nz, "Count"] * st.loc[nz, "Avg Actual"]).sum() / st.loc[nz, "Count"].sum())
    overall = float(a[mask].mean())
    rec("count-weighted mean of bin means == overall mean", abs(wmean - overall) < TOL,
        f"{wmean:.6f} vs {overall:.6f}")

    is_binary = np.isin(a[mask], [0.0, 1.0]).all()
    if is_binary:
        w = st.loc[nz, "Avg Actual"].to_numpy()
        n = st.loc[nz, "Count"].to_numpy()
        exp_se = stderr_mult * np.sqrt(w * (1 - w) / n)
        dev = float(np.max(np.abs(st.loc[nz, "Stderr Actual"].to_numpy() - exp_se)))
        rec("Stderr Actual == mult*sqrt(w(1-w)/n) (binary)", dev < TOL, f"max dev={dev:.2e}")

    edges = cal.bin_edges(p[mask], bins=bins, method=method)
    rec("bin edges strictly increasing", bool(np.all(np.diff(edges) > 0)))

    if expect is not None:
        exp = cal.read_table(expect)
        m = min(len(exp), len(st))
        dc = float(np.max(np.abs(st["Count"].to_numpy()[:m] - exp["Count"].to_numpy()[:m])))
        dp = float(np.nanmax(np.abs(st["Avg Predicted"].to_numpy()[:m] - exp["Avg Predicted"].to_numpy()[:m])))
        da = float(np.nanmax(np.abs(st["Avg Actual"].to_numpy()[:m] - exp["Avg Actual"].to_numpy()[:m])))
        ds = float(np.nanmax(np.abs(st["Stderr Actual"].to_numpy()[:m] - exp["Stderr Actual"].to_numpy()[:m])))
        ok = dc == 0 and dp < tol and da < tol and ds < tol
        rec("matches expected table", ok,
            f"count dev={dc:.0f}, pred={dp:.2e}, act={da:.2e}, se={ds:.2e}")

    print(f"file: {csv}  ({method}, {bins} bins)")
    print(st.to_string(index=False))
    print("  checks:")
    all_ok = True
    for name, ok, detail in results:
        all_ok &= ok
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    print(f"  => {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="Validate binned-stats invariants on a data file.")
    ap.add_argument("csv")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--actual", required=True)
    ap.add_argument("--include", default=None)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--method", choices=["equal_width", "equal_count"], default="equal_width")
    ap.add_argument("--mult", type=float, default=2.0)
    ap.add_argument("--expect", default=None, help="reference table CSV")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    ok = check_file(args.csv, args.pred, args.actual, include=args.include, bins=args.bins,
                    method=args.method, stderr_mult=args.mult, expect=args.expect, tol=args.tol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
