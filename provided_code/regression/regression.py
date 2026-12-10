"""
Linear and logistic regression by least squares / maximum likelihood, matching
the CBS Business Analytics add-in functions LinearRegTrain / LinearRegPredict and
LogisticRegTrain / LogisticRegPredict.

Both families share one output block and one set of optional arguments; only the
fit and a couple of reported scalars differ.

  LINEAR    y = b0 + b1 x1 + ... + bk xk + e         (ordinary least squares)
            std errors : sqrt(diag( s^2 (X'X)^{-1} )),  s^2 = RSS / (n - p)
            p-values   : two-sided t with (n - p) degrees of freedom
            reports    : R-sqr  (centered 1 - RSS/TSS with a constant;
                                 uncentered 1 - RSS/sum(y^2) without one)
            optional   : F-stat and its p-value (f_test=True)

  LOGISTIC  P(y=1) = 1 / (1 + exp(-w)),  w = b0 + b1 x1 + ... + bk xk   (MLE, IRLS)
            std errors : sqrt(diag( (X'WX)^{-1} )),  W = diag(p_i (1-p_i))
            p-values   : two-sided Wald against the normal, 2 (1 - Phi(|z|))
            reports    : Log-likelihood

Both report Number valid obs and Total obs.

Shared optional arguments (mirror the add-in):
  constant       include (default) or exclude the intercept.
  na_action      0/omitted  discard rows with any missing value (default);
                 1          impute missing predictors by random resampling
                            (seeded; will not match the add-in RNG bit-for-bit);
                 2          impute missing predictors with the column mean.
  column_select  per-variable 1/0 flags to include/exclude X columns.
  row_weight     integer weight per row; 0 excludes the row.  Weights act as
                 FREQUENCY weights for the point estimate, while the reported
                 std errors, R-sqr / log-likelihood, and F-stat are computed on
                 the distinct valid rows with unit weight, and Number valid obs
                 counts distinct rows with weight > 0.  (Reverse-engineered from
                 the add-in's worked examples; the linear worked example only
                 exercises 0/1 weights, so linear frequency-weight MULTIPLICITY
                 follows the logistic convention by analogy, not by independent
                 verification.)

Usage (library):
    import regression as reg, pandas as pd
    df = pd.read_csv("data.csv")
    lin = reg.LinearRegTrain(df["Y"], df[["Var1","Var2","Var3"]])
    log = reg.LogisticRegTrain(df["Y"], df[["Var1","Var2","Var3"]])
    print(reg.format_block(lin))          # the add-in output block, as text
    block = reg.addin_block(lin)          # same block as a DataFrame (-> Excel)
    yhat = lin.predict(new_X)             # linear: fitted y;  logistic: P(y=1)

Usage (CLI):
    python regression.py data.csv --family linear   --y Y --x Var1,Var2,Var3
    python regression.py data.csv --family logistic --y Y --x Var1,Var2,Var3 --block
    python regression.py data.csv --family linear   --y Y --x Var1,Var2,Var3 --f-test
    python regression.py data.csv --family linear   --y Y --x V1,V2,V3 --no-constant --select 1,0,1

Input files may be comma-separated (.csv) or semicolon-separated (.txt); the
delimiter is auto-detected from the header, so no --sep flag is needed.

Requires: numpy, pandas.  scipy is used for the t / F / normal CDFs if present;
a self-contained incomplete-beta fallback is used otherwise, so scipy is optional.
"""

import argparse
import math

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Delimiter handling
# ------------------------------------------------------------------

def _count_outside_quotes(line, ch):
    """Count `ch` in `line`, ignoring occurrences inside double-quoted fields."""
    n = 0
    in_q = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == '"':
            if in_q and i + 1 < len(line) and line[i + 1] == '"':
                i += 2
                continue
            in_q = not in_q
        elif c == ch and not in_q:
            n += 1
        i += 1
    return n


def sniff_sep(path):
    """Delimiter of a data file, detected from its header line.

    Returns ';' or ',' -- whichever occurs more often in the first non-comment
    line, outside any quoted field.  Counting the header rather than the data is
    what makes this safe when a *field* contains the other character, and ignoring
    quoted regions handles quoted header labels.
    """
    with open(path, newline="") as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                header = line
                break
        else:
            return ","
    return ";" if _count_outside_quotes(header, ";") > _count_outside_quotes(header, ",") else ","


def read_table(path, **kwargs):
    """pandas.read_csv with the delimiter auto-detected (comma or semicolon)."""
    kwargs.setdefault("sep", sniff_sep(path))
    return pd.read_csv(path, **kwargs)

# ------------------------------------------------------------------
# Distribution CDFs: scipy if available, else self-contained fallbacks
# ------------------------------------------------------------------
try:
    from scipy.stats import norm as _sp_norm, t as _sp_t, f as _sp_f

    def _norm_cdf(x):
        return _sp_norm.cdf(x)

    def _t_sf_abs(x, df):          # two-sided tail: P(|T| > |x|)
        return 2.0 * _sp_t.sf(np.abs(x), df)

    def _f_sf(x, d1, d2):          # upper tail P(F > x)
        return _sp_f.sf(x, d1, d2)

except Exception:  # pragma: no cover - scipy optional
    def _betacf(a, b, x, itmax=300, eps=3e-16):
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        d = 1e-300 if abs(d) < 1e-300 else d
        d = 1.0 / d
        h = d
        for m in range(1, itmax + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d; d = 1e-300 if abs(d) < 1e-300 else d
            c = 1.0 + aa / c; c = 1e-300 if abs(c) < 1e-300 else c
            d = 1.0 / d; h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d; d = 1e-300 if abs(d) < 1e-300 else d
            c = 1.0 + aa / c; c = 1e-300 if abs(c) < 1e-300 else c
            d = 1.0 / d; de = d * c; h *= de
            if abs(de - 1.0) < eps:
                break
        return h

    def _betainc(a, b, x):
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        front = math.exp(math.log(x) * a + math.log1p(-x) * b - lbeta)
        if x < (a + 1.0) / (a + b + 2.0):
            return front * _betacf(a, b, x) / a
        return 1.0 - front * _betacf(b, a, 1.0 - x) / b

    def _norm_cdf(x):
        x = np.asarray(x, dtype=float)
        return 0.5 * (1.0 + np.vectorize(lambda t: math.erf(t / math.sqrt(2.0)))(x))

    def _t_cdf_scalar(x, df):
        xb = df / (df + x * x)
        ib = _betainc(df / 2.0, 0.5, xb)
        return 1.0 - 0.5 * ib if x > 0 else 0.5 * ib

    def _t_sf_abs(x, df):
        x = np.asarray(x, dtype=float)
        return 2.0 * (1.0 - np.vectorize(lambda v: _t_cdf_scalar(abs(v), df))(x))

    def _f_sf(x, d1, d2):
        if x <= 0:
            return 1.0
        return 1.0 - _betainc(d1 / 2.0, d2 / 2.0, d1 * x / (d1 * x + d2))


# ------------------------------------------------------------------
# Result container (shared by both families)
# ------------------------------------------------------------------

class RegressionResult:
    """A fitted regression, in the add-in's reporting convention.

    Attributes
    ----------
    family : "linear" or "logistic"
    names  : coefficient labels, "Constant" first if an intercept was fit.
    coef, se, pvalue : per-coefficient arrays.
    n_valid, n_total : rows used / rows supplied.
    constant : whether an intercept was fit.
    cov      : coefficient covariance matrix.
    Family-specific: loglik (logistic); r2, df_resid, fstat, fpvalue (linear).
    """

    def __init__(self, family, names, coef, se, pvalue, n_valid, n_total,
                 constant, cov, x_names, loglik=None, r2=None, df_resid=None,
                 fstat=None, fpvalue=None, converged=True, n_iter=0):
        self.family = family
        self.names = names
        self.coef = coef
        self.se = se
        self.pvalue = pvalue
        self.n_valid = n_valid
        self.n_total = n_total
        self.constant = constant
        self.cov = cov
        self.x_names = x_names
        self.loglik = loglik
        self.r2 = r2
        self.df_resid = df_resid
        self.fstat = fstat
        self.fpvalue = fpvalue
        self.converged = converged
        self.n_iter = n_iter

    # -- ordered scalar rows for the output block ------------------
    def scalar_rows(self):
        rows = []
        if self.family == "linear":
            rows.append(("R-sqr", self.r2))
        else:
            rows.append(("Log-likelihood", self.loglik))
        rows.append(("Number valid obs", self.n_valid))
        rows.append(("Total obs", self.n_total))
        if self.family == "linear" and self.fstat is not None:
            rows.append(("F-stat", self.fstat))
            rows.append(("p-value (F-test)", self.fpvalue))
        return rows

    # -- prediction ------------------------------------------------
    def predict(self, X):
        """Linear: fitted y.  Logistic: P(y = 1)."""
        M = _as_matrix_for_predict(X, self.x_names)
        b = self.coef
        eta = (b[0] + M @ b[1:]) if self.constant else (M @ b)
        if self.family == "logistic":
            return 1.0 / (1.0 + np.exp(-eta))
        return eta


# ------------------------------------------------------------------
# Data preparation: NA handling, column select, weights, design matrix
# ------------------------------------------------------------------

def _coerce_X(X):
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float), list(X.columns.astype(str))
    if isinstance(X, pd.Series):
        nm = str(X.name) if X.name is not None else "Var 1"
        return X.to_numpy(dtype=float).reshape(-1, 1), [nm]
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr, [f"Var {i + 1}" for i in range(arr.shape[1])]


def _prepare(y, X, constant, na_action, column_select, row_weight, seed):
    """Apply column select, NA handling, and weights; build the design matrix.

    Returns (design, y, w, names, x_names, n_valid, n_total).
    """
    Xv, xnames = _coerce_X(X)
    yv = np.asarray(pd.Series(y).to_numpy(), dtype=float)
    n_total = Xv.shape[0]
    if yv.shape[0] != n_total:
        raise ValueError("y and X have different numbers of rows")

    if column_select is not None:
        sel = np.asarray(column_select).astype(bool)
        if sel.shape[0] != Xv.shape[1]:
            raise ValueError("column_select length must equal number of X columns")
        Xv = Xv[:, sel]
        xnames = [nm for nm, s in zip(xnames, sel) if s]

    if row_weight is None:
        w_all = np.ones(n_total)
    else:
        w_all = np.asarray(pd.Series(row_weight).to_numpy(), dtype=float)
        if w_all.shape[0] != n_total:
            raise ValueError("row_weight length must equal number of rows")

    y_missing = np.isnan(yv)
    x_missing_any = np.isnan(Xv).any(axis=1)
    if na_action in (0, None):
        keep = ~(y_missing | x_missing_any)
        Xf, yf, wf = Xv[keep], yv[keep], w_all[keep]
    else:
        keep = ~y_missing            # missing outcome can never be used
        Xf, yf, wf = Xv[keep].copy(), yv[keep], w_all[keep]
        col_missing = np.isnan(Xf)
        if col_missing.any():
            rng = np.random.default_rng(seed)
            for j in range(Xf.shape[1]):
                miss = col_missing[:, j]
                if not miss.any():
                    continue
                observed = Xf[~miss, j]
                if observed.size == 0:
                    raise ValueError(f"column '{xnames[j]}' is entirely missing")
                if na_action == 2:
                    Xf[miss, j] = observed.mean()
                elif na_action == 1:
                    Xf[miss, j] = rng.choice(observed, size=int(miss.sum()), replace=True)
                else:
                    raise ValueError(f"unknown na_action {na_action!r}")

    pos = wf > 0                     # weight 0 excludes the row entirely
    Xf, yf, wf = Xf[pos], yf[pos], wf[pos]
    n_valid = Xf.shape[0]
    if n_valid == 0:
        raise ValueError("no valid observations after NA / weight filtering")

    if constant:
        design = np.column_stack([np.ones(n_valid), Xf])
        names = ["Constant"] + xnames
    else:
        design = Xf
        names = list(xnames)
    return design, yf, wf, names, xnames, n_valid, n_total


# ------------------------------------------------------------------
# Linear regression
# ------------------------------------------------------------------

def LinearRegTrain(y, X, constant=True, na_action=0, column_select=None,
                   row_weight=None, f_test=False, seed=0):
    """Fit linear regression, matching the add-in's LinearRegTrain.

    With f_test=True the result also carries F-stat and its p-value.
    Row weights are frequency weights for the coefficients; std errors, R-sqr,
    and the F-stat use unit weight on the distinct valid rows.
    """
    design, yf, wf, names, xnames, n_valid, n_total = _prepare(
        y, X, constant, na_action, column_select, row_weight, seed)
    n, p = design.shape

    # Weighted point estimate (frequency weights).
    sw = np.sqrt(wf)
    beta, *_ = np.linalg.lstsq(design * sw[:, None], yf * sw, rcond=None)

    # Inference on distinct valid rows, unit weight.
    resid = yf - design @ beta
    rss = float(resid @ resid)
    df_resid = n - p
    if df_resid <= 0:
        raise ValueError("not enough observations for the number of coefficients")
    sigma2 = rss / df_resid
    XtX = design.T @ design
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    cov = sigma2 * XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = np.where(se > 0, beta / se, np.inf)
    pvalue = _t_sf_abs(tstat, df_resid)

    if constant:
        tss = float(((yf - yf.mean()) ** 2).sum())
        k = p - 1
    else:
        tss = float((yf ** 2).sum())     # uncentered R-sqr when no intercept
        k = p
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")

    fstat = fpvalue = None
    if f_test:
        if k > 0 and rss > 0:
            fstat = ((tss - rss) / k) / (rss / df_resid)
            fpvalue = float(_f_sf(fstat, k, df_resid))
        else:
            fstat, fpvalue = float("inf"), 0.0

    return RegressionResult(
        "linear", names, beta, se, pvalue, n_valid, n_total, constant, cov,
        xnames, r2=r2, df_resid=df_resid, fstat=fstat, fpvalue=fpvalue)


def LinearRegPredict(coef, X, constant=True):
    """Fitted y from a coefficient vector and new predictors (constant first)."""
    b = np.asarray(coef, dtype=float)
    M = _as_matrix_for_predict(X, [])
    return (b[0] + M @ b[1:]) if constant else (M @ b)


# ------------------------------------------------------------------
# Logistic regression
# ------------------------------------------------------------------

def _fit_irls(X, y, w, tol=1e-12, maxit=100):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    beta = np.zeros(p)
    converged, it = False, 0
    for it in range(1, maxit + 1):
        prob = 1.0 / (1.0 + np.exp(-(X @ beta)))
        Wd = w * prob * (1.0 - prob)
        grad = X.T @ (w * (y - prob))
        H = (X * Wd[:, None]).T @ X
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    prob = 1.0 / (1.0 + np.exp(-(X @ beta)))
    return beta, prob, converged, it


def LogisticRegTrain(y, X, constant=True, na_action=0, column_select=None,
                     row_weight=None, seed=0, tol=1e-12, maxit=100):
    """Fit logistic regression, matching the add-in's LogisticRegTrain.

    Row weights are frequency weights for the coefficients; the log-likelihood
    and std errors use unit weight on the distinct valid rows.
    """
    design, yf, wf, names, xnames, n_valid, n_total = _prepare(
        y, X, constant, na_action, column_select, row_weight, seed)

    beta, prob, converged, n_iter = _fit_irls(design, yf, wf, tol=tol, maxit=maxit)

    eps = 1e-15
    pc = np.clip(prob, eps, 1 - eps)
    loglik = float(np.sum(yf * np.log(pc) + (1 - yf) * np.log(1 - pc)))

    Wd = prob * (1 - prob)
    H = (design * Wd[:, None]).T @ design
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, beta / se, np.inf)
    pvalue = 2.0 * (1.0 - _norm_cdf(np.abs(z)))

    return RegressionResult(
        "logistic", names, beta, se, pvalue, n_valid, n_total, constant, cov,
        xnames, loglik=loglik, converged=converged, n_iter=n_iter)


def LogisticRegPredict(coef, X, constant=True):
    """Predicted P(y=1) from a coefficient vector and new predictors."""
    b = np.asarray(coef, dtype=float)
    M = _as_matrix_for_predict(X, [])
    eta = (b[0] + M @ b[1:]) if constant else (M @ b)
    return 1.0 / (1.0 + np.exp(-eta))


# ------------------------------------------------------------------
# Prediction helper
# ------------------------------------------------------------------

def _as_matrix_for_predict(X, x_names):
    if isinstance(X, pd.DataFrame):
        if x_names and all(nm in X.columns for nm in x_names):
            return X[x_names].to_numpy(dtype=float)
        return X.to_numpy(dtype=float)
    if isinstance(X, pd.Series):
        return X.to_numpy(dtype=float).reshape(-1, 1)
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if x_names and len(x_names) > 1 else arr.reshape(-1, 1)
    return arr


# ------------------------------------------------------------------
# Add-in output block
# ------------------------------------------------------------------

def addin_block(res, decimals=3, as_percent=True):
    """Return the add-in output block as a DataFrame.

    Rows: Coefficients, Std error, p-value, then the family's scalar rows
    (R-sqr / Log-likelihood, Number valid obs, Total obs, and F rows if present).
    Scalars occupy the first column only, as in the add-in.  Values stay numeric
    (p-values become percent strings when as_percent) so the frame writes cleanly
    to Excel.
    """
    cols = list(res.names)
    rows = ["Coefficients", "Std error", "p-value"] + [r[0] for r in res.scalar_rows()]
    block = pd.DataFrame(index=rows, columns=cols, dtype=object)
    block.loc["Coefficients"] = np.round(res.coef, decimals)
    block.loc["Std error"] = np.round(res.se, decimals)
    if as_percent:
        block.loc["p-value"] = [f"{v * 100:.1f}%" for v in res.pvalue]
    else:
        block.loc["p-value"] = np.round(res.pvalue, decimals + 1)
    first = cols[0]
    for label, value in res.scalar_rows():
        if label in ("Number valid obs", "Total obs"):
            block.loc[label, first] = int(value)
        elif label == "p-value (F-test)":
            block.loc[label, first] = f"{value * 100:.1f}%" if as_percent else round(value, decimals + 1)
        else:
            block.loc[label, first] = round(value, decimals)
    return block


def format_block(res, decimals=3):
    """Pretty text version of the add-in block (for console / notes)."""
    cols = list(res.names)
    n_rows = 1 + 3 + len(res.scalar_rows())          # header + coef/se/pval + scalars
    header = f"Y ({n_rows},{len(cols) + 1})".ljust(20) + "".join(f"{c:>12}" for c in cols)
    lines = [header]
    lines.append("Coefficients".ljust(20) + "".join(f"{v:12.{decimals}f}" for v in res.coef))
    lines.append("Std error".ljust(20) + "".join(f"{v:12.{decimals}f}" for v in res.se))
    lines.append("p-value".ljust(20) + "".join(f"{v * 100:11.1f}%" for v in res.pvalue))
    for label, value in res.scalar_rows():
        if label in ("Number valid obs", "Total obs"):
            lines.append(label.ljust(20) + f"{int(value):12d}")
        elif label == "p-value (F-test)":
            lines.append(label.ljust(20) + f"{value * 100:11.1f}%")
        else:
            lines.append(label.ljust(20) + f"{value:12.{decimals}f}")
    return "\n".join(lines)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Linear / logistic regression (add-in compatible).")
    ap.add_argument("csv", help="input CSV")
    ap.add_argument("--family", required=True, choices=["linear", "logistic"])
    ap.add_argument("--y", required=True, help="name of the outcome column")
    ap.add_argument("--x", required=True, help="comma-separated predictor column names")
    ap.add_argument("--no-constant", action="store_true", help="exclude the intercept")
    ap.add_argument("--na-action", type=int, default=0, choices=[0, 1, 2],
                    help="0 drop missing (default); 1 resample-impute; 2 mean-impute")
    ap.add_argument("--weight", default=None, help="optional integer weight column name")
    ap.add_argument("--select", default=None,
                    help="comma-separated 1/0 flags to include/exclude the --x columns")
    ap.add_argument("--f-test", action="store_true", help="(linear) report F-stat and its p-value")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for na-action 1")
    ap.add_argument("--block", action="store_true", help="also print the DataFrame block")
    ap.add_argument("--out", default=None, help="write the block to this CSV")
    args = ap.parse_args()

    df = read_table(args.csv)
    xcols = [c.strip() for c in args.x.split(",")]
    column_select = [int(v) for v in args.select.split(",")] if args.select else None
    row_weight = df[args.weight] if args.weight else None
    common = dict(constant=not args.no_constant, na_action=args.na_action,
                  column_select=column_select, row_weight=row_weight, seed=args.seed)

    if args.family == "linear":
        res = LinearRegTrain(df[args.y], df[xcols], f_test=args.f_test, **common)
    else:
        res = LogisticRegTrain(df[args.y], df[xcols], **common)

    print(format_block(res))
    if res.family == "logistic" and not res.converged:
        print("WARNING: IRLS did not converge to tolerance.")

    if args.block or args.out:
        block = addin_block(res)
        if args.out:
            block.to_csv(args.out)
            print(f"\nwrote {args.out}")
        else:
            print("\n" + block.to_string())


if __name__ == "__main__":
    main()
