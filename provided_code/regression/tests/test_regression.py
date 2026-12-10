"""Tests for the regression skill.  Run: python tests/test_regression.py  (exits nonzero on failure).

Golden cases take their expected numbers from the CBS add-in itself (the fixtures
in tests/), so they are correct independently of this code:

  linear   small  -- add-in LinearRegTrain screenshot (with constant, centered R-sqr)
           full   -- no constant, column select Var1/Var3, row weights, F-test
  logistic small  -- add-in LogisticRegTrain screenshot (17 valid / 18 total)
           full   -- no constant, column select Var1/Var3, row weights

Plus, for each family, a large sample from a known beta that checks recovery,
the exact first-order conditions that hold only at the fit, and (when
scikit-learn is present) agreement with an independent implementation.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import regression as reg  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def _cmp(res, exp_csv, name):
    exp = reg.read_table(os.path.join(HERE, exp_csv), comment="#")
    dc = float(np.max(np.abs(res.coef - exp["coef"].to_numpy())))
    ds = float(np.max(np.abs(res.se - exp["se"].to_numpy())))
    dp = float(np.max(np.abs(res.pvalue - exp["pvalue"].to_numpy())))
    check(f"{name}: coefficients match add-in", dc < 1e-6, f"max dev={dc:.2e}")
    check(f"{name}: std errors match add-in", ds < 1e-6, f"max dev={ds:.2e}")
    check(f"{name}: p-values match add-in", dp < 1e-6, f"max dev={dp:.2e}")


# ------------------------------------------------------------------
# Linear golden
# ------------------------------------------------------------------

def test_linear_small():
    print("linear small golden (add-in, with constant):")
    df = reg.read_table(os.path.join(HERE, "lin_small_addin.csv"))
    res = reg.LinearRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]])
    check("names (Constant first)", res.names == ["Constant", "Var1", "Var2", "Var3"])
    _cmp(res, "lin_small_addin_expected.csv", "linear-small")
    check("centered R-sqr matches add-in",
          abs(res.r2 - 0.19491517073893327) < 1e-9, f"R2={res.r2:.6f}")
    check("valid / total obs", (res.n_valid, res.n_total) == (9, 10),
          f"{res.n_valid}/{res.n_total}")

    pred = reg.read_table(os.path.join(HERE, "lin_small_addin_predict.csv"))
    yhat = res.predict(pred[["Var1", "Var2", "Var3"]])
    dp = float(np.max(np.abs(yhat - pred["yhat"].to_numpy())))
    check("in-sample predictions match add-in", dp < 1e-9, f"max dev={dp:.2e}")


def test_linear_full():
    print("linear full golden (no constant, select, weights, F-test):")
    df = reg.read_table(os.path.join(HERE, "lin_full_addin.csv"))
    res = reg.LinearRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]],
                             constant=False, column_select=[1, 0, 1],
                             row_weight=df["weight"], f_test=True)
    check("names (Var1, Var3; no Constant)", res.names == ["Var1", "Var3"])
    _cmp(res, "lin_full_addin_expected.csv", "linear-full")
    check("uncentered R-sqr matches add-in",
          abs(res.r2 - 0.875618611649974) < 1e-9, f"R2={res.r2:.6f}")
    check("F-stat matches add-in",
          abs(res.fstat - 21.119364157261177) < 1e-6, f"F={res.fstat:.6f}")
    check("F-test p-value matches add-in",
          abs(res.fpvalue - 0.0019242708473169445) < 1e-9, f"p={res.fpvalue:.7f}")
    check("valid / total obs (2 zero-weight rows dropped)",
          (res.n_valid, res.n_total) == (8, 10), f"{res.n_valid}/{res.n_total}")


# ------------------------------------------------------------------
# Logistic golden
# ------------------------------------------------------------------

def test_logistic_small():
    print("logistic small golden (add-in screenshot):")
    df = reg.read_table(os.path.join(HERE, "log_small_addin.csv"))
    res = reg.LogisticRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]])
    check("names (Constant first)", res.names == ["Constant", "Var1", "Var2", "Var3"])
    _cmp(res, "log_small_addin_expected.csv", "logistic-small")
    check("log-likelihood matches add-in",
          abs(res.loglik - (-6.159422277796408)) < 1e-6, f"LL={res.loglik:.6f}")
    check("valid / total obs", (res.n_valid, res.n_total) == (17, 18),
          f"{res.n_valid}/{res.n_total}")

    pred = reg.read_table(os.path.join(HERE, "log_small_addin_predict.csv"))
    prob = res.predict(pred[["Var1", "Var2", "Var3"]])
    dp = float(np.max(np.abs(prob - pred["prob"].to_numpy())))
    check("out-of-sample probabilities match add-in (3dp)", dp < 5e-4, f"max dev={dp:.2e}")


def test_logistic_full():
    print("logistic full golden (no constant, select, weights):")
    df = reg.read_table(os.path.join(HERE, "log_full_addin.csv"))
    res = reg.LogisticRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]],
                               constant=False, column_select=[1, 0, 1],
                               row_weight=df["weight"])
    check("names (Var1, Var3; no Constant)", res.names == ["Var1", "Var3"])
    _cmp(res, "log_full_addin_expected.csv", "logistic-full")
    check("log-likelihood matches add-in (unit weight)",
          abs(res.loglik - (-10.81751745636336)) < 1e-6, f"LL={res.loglik:.6f}")
    check("valid / total obs", (res.n_valid, res.n_total) == (16, 18),
          f"{res.n_valid}/{res.n_total}")


# ------------------------------------------------------------------
# Output block
# ------------------------------------------------------------------

def test_blocks():
    print("add-in output blocks:")
    dlin = reg.read_table(os.path.join(HERE, "lin_small_addin.csv"))
    lin = reg.LinearRegTrain(dlin["Y"], dlin[["Var1", "Var2", "Var3"]])
    b = reg.addin_block(lin)
    check("linear block rows",
          list(b.index) == ["Coefficients", "Std error", "p-value",
                            "R-sqr", "Number valid obs", "Total obs"])
    check("linear block R-sqr row present", b.loc["R-sqr", "Constant"] == round(lin.r2, 3))

    dlog = reg.read_table(os.path.join(HERE, "log_small_addin.csv"))
    log = reg.LogisticRegTrain(dlog["Y"], dlog[["Var1", "Var2", "Var3"]])
    b2 = reg.addin_block(log)
    check("logistic block rows",
          list(b2.index) == ["Coefficients", "Std error", "p-value",
                             "Log-likelihood", "Number valid obs", "Total obs"])
    check("logistic block coefficient rounded", b2.loc["Coefficients", "Constant"] == -2.047)
    check("logistic block p-value as percent", b2.loc["p-value", "Var2"] == "3.9%")

    # F-test block gains two rows.
    dl2 = reg.read_table(os.path.join(HERE, "lin_full_addin.csv"))
    linf = reg.LinearRegTrain(dl2["Y"], dl2[["Var1", "Var2", "Var3"]],
                              constant=False, column_select=[1, 0, 1],
                              row_weight=dl2["weight"], f_test=True)
    b3 = reg.addin_block(linf)
    check("linear F-test block adds F rows",
          list(b3.index)[-2:] == ["F-stat", "p-value (F-test)"])


# ------------------------------------------------------------------
# Large recovery + first-order conditions + cross-checks
# ------------------------------------------------------------------

def test_linear_recovery():
    print("linear recovery + normal equations:")
    rng = np.random.default_rng(20260714)
    n, k = 100_000, 4
    beta_true = np.array([2.0, -1.5, 0.7, 3.0, -0.4])
    X = rng.normal(size=(n, k))
    y = beta_true[0] + X @ beta_true[1:] + rng.normal(scale=2.0, size=n)
    Xdf = pd.DataFrame(X, columns=[f"Var{i+1}" for i in range(k)])
    res = reg.LinearRegTrain(pd.Series(y, name="Y"), Xdf)

    dev = float(np.max(np.abs(res.coef - beta_true)))
    check("recovers true beta within 4 std errors",
          bool(np.all(np.abs(res.coef - beta_true) < 4 * res.se)), f"max dev={dev:.4f}")

    design = np.column_stack([np.ones(n), X])
    resid = y - res.predict(Xdf)
    normal_eq = design.T @ resid          # X'(y - Xb) == 0 at the OLS solution
    check("normal equations X'(y-Xb)==0", float(np.max(np.abs(normal_eq))) < 1e-5,
          f"max={np.max(np.abs(normal_eq)):.2e}")
    check("residuals sum to zero (intercept)", abs(resid.sum()) < 1e-6,
          f"sum={resid.sum():.2e}")

    try:
        from numpy.linalg import lstsq
        b_ref, *_ = lstsq(design, y, rcond=None)
        check("agrees with numpy lstsq",
              float(np.max(np.abs(res.coef - b_ref))) < 1e-8)
    except Exception:  # pragma: no cover
        pass


def test_logistic_recovery():
    print("logistic recovery + score conditions:")
    rng = np.random.default_rng(20260714)
    n, k = 200_000, 4
    beta_true = np.array([-0.8, 1.3, -0.6, 0.9, -1.1])
    X = rng.normal(size=(n, k))
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(beta_true[0] + X @ beta_true[1:])))).astype(float)
    Xdf = pd.DataFrame(X, columns=[f"Var{i+1}" for i in range(k)])
    res = reg.LogisticRegTrain(pd.Series(y, name="Y"), Xdf)

    check("converged", res.converged, f"{res.n_iter} iters")
    check("recovers true beta within 4 std errors",
          bool(np.all(np.abs(res.coef - beta_true) < 4 * res.se)),
          f"max dev={float(np.max(np.abs(res.coef - beta_true))):.4f}")
    design = np.column_stack([np.ones(n), X])
    p = res.predict(Xdf)
    check("score X'(y-p)==0", float(np.max(np.abs(design.T @ (y - p)))) < 1e-5)
    check("sum(y)==sum(p)", abs(y.sum() - p.sum()) < 1e-5)

    try:
        from sklearn.linear_model import LogisticRegression
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                skl = LogisticRegression(C=np.inf, solver="newton-cg", max_iter=200)
            except TypeError:
                skl = LogisticRegression(penalty="none", solver="newton-cg", max_iter=200)
            skl.fit(X, y)
        skl_beta = np.concatenate([skl.intercept_, skl.coef_.ravel()])
        check("agrees with scikit-learn (unregularized)",
              float(np.max(np.abs(res.coef - skl_beta))) < 2e-3)
    except Exception as e:  # pragma: no cover
        print(f"  [SKIP] scikit-learn cross-check ({type(e).__name__})")


def test_cdf_fallback():
    print("scipy-optional CDF fallback:")
    # Force the fallback by importing a fresh module copy with scipy blocked.
    import importlib
    saved = {k: sys.modules.get(k) for k in ("scipy", "scipy.stats")}
    sys.modules["scipy"] = None
    sys.modules["scipy.stats"] = None
    try:
        import regression as reg_nsp
        importlib.reload(reg_nsp)
        df = reg.read_table(os.path.join(HERE, "lin_small_addin.csv"))
        res = reg_nsp.LinearRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]])
        exp = reg_nsp.read_table(os.path.join(HERE, "lin_small_addin_expected.csv"), comment="#")
        dp = float(np.max(np.abs(res.pvalue - exp["pvalue"].to_numpy())))
        check("t p-values match add-in without scipy", dp < 1e-6, f"max dev={dp:.2e}")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        importlib.reload(reg)


def main():
    for t in (test_linear_small, test_linear_full,
              test_logistic_small, test_logistic_full,
              test_blocks, test_linear_recovery, test_logistic_recovery,
              test_cdf_fallback):
        t()
    print()
    if FAILS:
        print(f"FAILURES: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
