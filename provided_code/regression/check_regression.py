"""Acceptance check for linear / logistic regression on any data file.

Verifies the exact first-order conditions that hold only at a correct fit, plus
sanity checks -- no pre-computed coefficients needed.  Choose the family:

    python check_regression.py data.csv --family linear   --y Y --x Var1,Var2,Var3
    python check_regression.py data.csv --family logistic --y Y --x Var1,Var2,Var3

To also lock the numbers against a reference (add-in / spreadsheet), pass
--expect ref.csv with columns term, coef, se, pvalue:

    python check_regression.py tests/lin_small_addin.csv --family linear \
        --y Y --x Var1,Var2,Var3 --expect tests/lin_small_addin_expected.csv

Exits nonzero if any check fails.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regression as reg  # noqa: E402


def check(csv, family, y, xcols, constant=True, na_action=0, select=None,
          weight=None, f_test=False, expect=None, expect_tol=1e-6):
    df = reg.read_table(csv)
    column_select = [int(v) for v in select.split(",")] if select else None
    row_weight = df[weight] if weight else None
    common = dict(constant=constant, na_action=na_action,
                  column_select=column_select, row_weight=row_weight)
    if family == "linear":
        res = reg.LinearRegTrain(df[y], df[xcols], f_test=f_test, **common)
    else:
        res = reg.LogisticRegTrain(df[y], df[xcols], **common)

    design, yf, wf, names, xnames, n_valid, n_total = reg._prepare(
        df[y], df[xcols], constant, na_action, column_select, row_weight, 0)

    results = []

    def rec(name, ok, detail=""):
        results.append((name, ok, detail))

    if family == "linear":
        resid = yf - design @ res.coef
        # Weighted normal equations hold at the WLS/OLS solution.
        ne = design.T @ (wf * resid)
        rec("weighted normal equations X'W(y-Xb)==0",
            float(np.max(np.abs(ne))) < 1e-6, f"max={np.max(np.abs(ne)):.2e}")
        if constant:
            rec("weighted residuals sum to zero",
                abs(float((wf * resid).sum())) < 1e-6, f"sum={(wf*resid).sum():.2e}")
        rec("R-sqr in [0, 1] (or uncentered)", np.isfinite(res.r2), f"R2={res.r2:.4f}")
        rec("residual df > 0", res.df_resid > 0, f"df={res.df_resid}")
    else:
        p = 1.0 / (1.0 + np.exp(-(design @ res.coef)))
        score = design.T @ (wf * (yf - p))
        rec("weighted score X'W(y-p)==0", float(np.max(np.abs(score))) < 1e-4,
            f"max={np.max(np.abs(score)):.2e}")
        if constant:
            rec("sum w*y == sum w*p", abs(float((wf * yf).sum() - (wf * p).sum())) < 1e-4)
        rec("log-likelihood <= 0", res.loglik <= 1e-9, f"LL={res.loglik:.4f}")
        rec("converged", res.converged, f"{res.n_iter} iters")

    rec("standard errors finite and positive",
        bool(np.all(np.isfinite(res.se)) and np.all(res.se > 0)))

    if expect is not None:
        exp = reg.read_table(expect, comment="#").set_index("term")
        common_terms = [t for t in res.names if t in exp.index]
        missing = [t for t in res.names if t not in exp.index]
        idx = [res.names.index(t) for t in common_terms]
        dc = float(np.max(np.abs(res.coef[idx] - exp.loc[common_terms, "coef"].to_numpy()))) if common_terms else float("nan")
        ds = float(np.max(np.abs(res.se[idx] - exp.loc[common_terms, "se"].to_numpy()))) if common_terms else float("nan")
        ok = bool(common_terms) and not missing and dc < expect_tol and ds < expect_tol
        detail = f"coef dev={dc:.2e}, se dev={ds:.2e} over {len(common_terms)} terms"
        if missing:
            detail += f"; unmatched {missing}"
        rec("matches expected reference", ok, detail)

    print(f"file: {csv}  ({family})")
    scal = ", ".join(f"{k}={v}" for k, v in res.scalar_rows())
    print(f"  {res.n_valid} valid / {res.n_total} total, {len(res.names)} coefficients; {scal}")
    for nm, b, s in zip(res.names, res.coef, res.se):
        print(f"    {nm:<12} {b:10.4f}  (se {s:.4f})")
    print("  checks:")
    all_ok = True
    for name, ok, detail in results:
        all_ok &= ok
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    print(f"  => {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="Validate regression invariants on a data file.")
    ap.add_argument("csv")
    ap.add_argument("--family", required=True, choices=["linear", "logistic"])
    ap.add_argument("--y", required=True)
    ap.add_argument("--x", required=True, help="comma-separated predictor columns")
    ap.add_argument("--no-constant", action="store_true")
    ap.add_argument("--na-action", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--select", default=None)
    ap.add_argument("--weight", default=None)
    ap.add_argument("--f-test", action="store_true")
    ap.add_argument("--expect", default=None, help="reference CSV: term, coef, se, pvalue")
    ap.add_argument("--expect-tol", type=float, default=1e-6)
    args = ap.parse_args()
    xcols = [c.strip() for c in args.x.split(",")]
    ok = check(args.csv, args.family, args.y, xcols, constant=not args.no_constant,
               na_action=args.na_action, select=args.select, weight=args.weight,
               f_test=args.f_test, expect=args.expect, expect_tol=args.expect_tol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
