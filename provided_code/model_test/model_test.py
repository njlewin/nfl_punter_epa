"""
Model comparison for probability / point forecasts, matching the CBS Business
Analytics add-in functions BA.RMSE, BA.Model_test, BA.Model_score, and
BA.Model_score_test.

The question these answer: given two or more forecasting models scored on the
same games, which is better, and is the difference statistically significant?
Comparing RMSE (or accuracy, or R^2) alone does not settle significance; the
right tool is a PAIRED test on the game-level differences in loss between two
models (Diebold & Mariano 1995).

Paired test (the engine behind every matrix here).  For each game i, form the
loss difference d_i = loss_i(model A) - loss_i(model B) and test whether its mean
is zero:

    dbar = mean(d),   s_d = sample sd of d (ddof=1),   SE = s_d / sqrt(N)
    z    = dbar / SE = dbar * sqrt(N) / s_d
    p    = 1 - F_{t, N-1}(z)          (one-sided, alternative E[d] > 0)

Under the null the d_i have mean zero; if model B has the smaller loss the d_i
have positive mean, so a small p is evidence that B is better.  The reference
distribution is Student-t with N-1 df (indistinguishable from the normal for a
few hundred games or more).

For point forecasts the per-game loss is the squared error (this is the Brier
score for a 0/1 outcome); BA.RMSE / BA.Model_test use it.  For categorical
probability forecasts the per-game loss is a proper scoring rule -- the Brier
(quadratic) score or the log loss; BA.Model_score / BA.Model_score_test use those.

The comparison matrix.  For M models the result is an M x M matrix whose (i, j)
cell is the one-sided p-value for the claim "model j is significantly better than
model i" (better = smaller loss = lower RMSE).  Reading rule: find the model with
the lowest RMSE / average score, read DOWN its column, and any cell below your
significance threshold marks a model it significantly beats.  By construction
P[i, j] + P[j, i] = 1, and P[i, j] < 0.5 exactly when model j has the lower RMSE.

Usage:
    import model_test as mt, numpy as np

    # point forecasts (squared-error loss)
    res = mt.model_test(predictions, truth)       # predictions (N, M), truth (N,)
    print(mt.addin_matrix(res))                   # the "Model test" block
    res.rmse, res.pmatrix, res.best()

    # categorical probability forecasts (proper scoring rules)
    res = mt.model_score_test(truth_idx, [probs_A, probs_B], rule="brier")

Requires: numpy (pandas only for the block DataFrame).  scipy is used for the
Student-t CDF if present; a self-contained fallback is used otherwise.
"""

import math

import numpy as np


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

    Returns ';' or ',' -- whichever occurs more often in the header, outside any
    quoted field.  Counting the header rather than the data is what makes this
    safe when a *field* contains the other character (e.g. a date written
    "Tuesday, March 18, 2025" inside a semicolon-separated file), and ignoring
    quoted regions handles quoted header labels such as "Avg, adj".
    """
    with open(path, newline="") as f:
        header = f.readline()
    return ";" if _count_outside_quotes(header, ";") > _count_outside_quotes(header, ",") else ","


def read_table(path, **kwargs):
    """pandas.read_csv with the delimiter auto-detected (comma or semicolon).

    pandas is imported lazily so that this module's hard dependency stays numpy
    only; sniff_sep() above is pure standard library.
    """
    import pandas as pd

    return pd.read_csv(path, sep=sniff_sep(path), **kwargs)

# ------------------------------------------------------------------
# Student-t survival function: scipy if available, else a fallback
# ------------------------------------------------------------------
try:
    from scipy.stats import t as _sp_t

    def _t_sf(z, df):                 # P(T > z)
        return float(_sp_t.sf(z, df))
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

    def _t_cdf(z, df):
        xb = df / (df + z * z)
        ib = _betainc(df / 2.0, 0.5, xb)
        return 1.0 - 0.5 * ib if z > 0 else 0.5 * ib

    def _t_sf(z, df):
        return 1.0 - _t_cdf(z, df)


# ------------------------------------------------------------------
# Core paired test
# ------------------------------------------------------------------

def paired_loss_test(loss_a, loss_b):
    """One-sided paired t-test on per-game loss differences d = loss_a - loss_b.

    Returns (z, p, dbar, sd) where p = P(T_{N-1} > z) is the one-sided p-value
    for the claim that model B (loss_b) is better (smaller loss) than model A.
    """
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = d.size
    if n < 2:
        raise ValueError("need at least 2 paired observations")
    dbar = float(d.mean())
    sd = float(d.std(ddof=1))
    if sd == 0.0:
        # Identical losses game by game: no evidence either way.
        return 0.0, 0.5, dbar, 0.0
    z = dbar * math.sqrt(n) / sd
    return z, float(_t_sf(z, n - 1)), dbar, sd


def _pmatrix_from_losses(loss_cols):
    """Build the M x M p-value matrix from a list of per-game loss vectors.

    P[i, j] = one-sided p that model j is better (smaller mean loss) than model i.
    Diagonal is NaN.  P[i, j] + P[j, i] == 1 by construction.
    """
    m = len(loss_cols)
    P = np.full((m, m), np.nan)
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            # d = loss_i - loss_j; p that j better than i is P(T > z).
            _, p, _, _ = paired_loss_test(loss_cols[i], loss_cols[j])
            P[i, j] = p
    return P


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

class ModelTestResult:
    """Comparison of M models: top-row metric plus the p-value matrix."""

    def __init__(self, names, metric, metric_label, pmatrix, n, method):
        self.names = list(names)
        self.metric = np.asarray(metric, dtype=float)   # RMSE or average score
        self.metric_label = metric_label                # "RMSE" or "Avg score"
        self.pmatrix = pmatrix                          # (M, M), NaN diagonal
        self.n = int(n)
        self.method = method                            # squared_error / brier / log

    def best(self):
        """Index of the model with the smallest metric (best model)."""
        return int(np.argmin(self.metric))

    def significantly_beaten_by_best(self, alpha=0.05):
        """Names of models the best model beats at level alpha (its column < alpha)."""
        j = self.best()
        return [self.names[i] for i in range(len(self.names))
                if i != j and self.pmatrix[i, j] < alpha]

    def pvalue(self, better, worse):
        """One-sided p that `better` model beats `worse` model (by name or index)."""
        i = worse if isinstance(worse, int) else self.names.index(worse)
        j = better if isinstance(better, int) else self.names.index(better)
        return float(self.pmatrix[i, j])


# ------------------------------------------------------------------
# RMSE and the point-forecast model test (squared-error loss)
# ------------------------------------------------------------------

def rmse(data, truth=None):
    """Root mean squared error per column.

    If `truth` is given, `data` holds predictions and errors are data - truth;
    otherwise `data` already holds errors.  Accepts a 1-D vector or 2-D (N, M).
    Returns a scalar for 1-D input, else an array of length M.
    """
    d = np.asarray(data, dtype=float)
    if truth is not None:
        t = np.asarray(truth, dtype=float)
        d = d - (t if d.ndim == 1 else t[:, None])
    if d.ndim == 1:
        return float(np.sqrt(np.mean(d ** 2)))
    return np.sqrt(np.mean(d ** 2, axis=0))


def model_test(predictions=None, truth=None, errors=None, names=None):
    """Point-forecast model comparison (BA.Model_test): squared-error loss.

    Provide either `predictions` (N, M) with a `truth` column (N,), or `errors`
    (N, M) directly.  Returns a ModelTestResult whose top row is per-model RMSE
    and whose matrix cell [i, j] is the one-sided p that model j beats model i.
    """
    if errors is None:
        if predictions is None or truth is None:
            raise ValueError("give predictions and truth, or errors")
        P = np.asarray(predictions, dtype=float)
        if P.ndim == 1:
            P = P[:, None]
        err = P - np.asarray(truth, dtype=float)[:, None]
    else:
        err = np.asarray(errors, dtype=float)
        if err.ndim == 1:
            err = err[:, None]
    n, m = err.shape
    sq = err ** 2
    loss_cols = [sq[:, j] for j in range(m)]
    rmse_vec = np.sqrt(sq.mean(axis=0))
    pmat = _pmatrix_from_losses(loss_cols)
    if names is None:
        names = [f"Model {j + 1}" for j in range(m)]
    return ModelTestResult(names, rmse_vec, "RMSE", pmat, n, "squared_error")


# ------------------------------------------------------------------
# Proper scoring rules and the categorical model test
# ------------------------------------------------------------------

def _rule_id(rule):
    if rule in (0, "brier", "quadratic"):
        return "brier"
    if rule in (1, "log", "logloss", "log_loss"):
        return "log"
    raise ValueError(f"unknown scoring rule {rule!r} (use 0/'brier' or 1/'log')")


def _resolve_truth_index(truth, categories, zero_indexed):
    """Return 0-based category indices from truth labels / integers."""
    t = list(truth)
    if categories is not None:
        cats = list(categories)
        lut = {c: k for k, c in enumerate(cats)}
        return np.array([lut[v] for v in t], dtype=int)
    idx = np.asarray(t)
    if idx.dtype.kind in "iu" or np.issubdtype(idx.dtype, np.floating):
        idx = idx.astype(int)
        return idx if zero_indexed else idx - 1     # add-in truth is 1-based
    raise ValueError("truth is non-integer; pass `categories` to map labels")


def score_per_game(truth, probs, rule="brier", categories=None, zero_indexed=False):
    """Per-game proper-scoring-rule loss for one model.

    probs : (N, K) predicted category probabilities (rows need not sum to 1 for
            the Brier score; they should for log loss).
    truth : observed category per game (integer index or label + `categories`).
    rule  : 0/"brier" (quadratic) or 1/"log".
    Returns an (N,) vector of per-game scores (lower is better).
    """
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        p = p[None, :]
    k = _resolve_truth_index(truth, categories, zero_indexed)
    rid = _rule_id(rule)
    n = p.shape[0]
    out = np.empty(n)
    for i in range(n):
        pk = p[i, k[i]]
        if rid == "brier":
            e = np.zeros(p.shape[1]); e[k[i]] = 1.0
            out[i] = float(np.sum((p[i] - e) ** 2))
        else:
            out[i] = float(-math.log(pk))
    return out


def model_score(truth, model_probs, rule="brier", categories=None, zero_indexed=False):
    """Average proper-scoring-rule loss per model (BA.Model_score).

    model_probs : a single (N, K) array or a list of them, one per model.
    Returns a scalar (single model) or an array of average scores (M models).
    """
    single = not isinstance(model_probs, (list, tuple))
    mats = [model_probs] if single else list(model_probs)
    avgs = [float(score_per_game(truth, m, rule, categories, zero_indexed).mean())
            for m in mats]
    return avgs[0] if single else np.array(avgs)


def model_score_test(truth, model_probs, rule="brier", categories=None,
                     zero_indexed=False, names=None):
    """Categorical probability-forecast comparison (BA.Model_score_test).

    Like model_test, but the per-game loss is the proper scoring rule.  Top row
    is the per-model average score; matrix cell [i, j] is the one-sided p that
    model j beats model i.
    """
    mats = list(model_probs)
    loss_cols = [score_per_game(truth, m, rule, categories, zero_indexed) for m in mats]
    n = loss_cols[0].size
    avg = np.array([c.mean() for c in loss_cols])
    pmat = _pmatrix_from_losses(loss_cols)
    if names is None:
        names = [f"Model {j + 1}" for j in range(len(mats))]
    return ModelTestResult(names, avg, "Avg score", pmat, n, _rule_id(rule))


# ------------------------------------------------------------------
# Add-in matrix output
# ------------------------------------------------------------------

def addin_matrix(res, decimals=4, as_percent=True):
    """Return the add-in comparison block as a DataFrame.

    Top row is the metric (RMSE / Avg score); the remaining rows and the columns
    are the models.  Cell (row i, col j) is the p-value that column model j beats
    row model i; the diagonal is blank.  The index label reproduces the add-in's
    "Model test (rows, cols)" tag.
    """
    import pandas as pd
    m = len(res.names)
    tag = f"Model test ({m + 2},{m + 1})"
    cols = list(res.names)
    rows = [res.metric_label] + list(res.names)
    block = pd.DataFrame(index=rows, columns=cols, dtype=object)
    block.index.name = tag
    block.loc[res.metric_label] = np.round(res.metric, decimals)
    for i in range(m):
        for j in range(m):
            if i == j:
                block.iloc[i + 1, j] = ""            # blank diagonal
            elif as_percent:
                block.iloc[i + 1, j] = f"{res.pmatrix[i, j] * 100:.1f}%"
            else:
                block.iloc[i + 1, j] = round(float(res.pmatrix[i, j]), decimals)
    return block


def format_matrix(res, decimals=4):
    """Pretty text version of the add-in comparison block."""
    m = len(res.names)
    tag = f"Model test ({m + 2},{m + 1})"
    w = max(12, max(len(s) for s in res.names) + 2)
    head = tag.ljust(18) + "".join(f"{s:>{w}}" for s in res.names)
    lines = [head]
    lines.append(res.metric_label.ljust(18)
                 + "".join(f"{v:>{w}.{decimals}f}" for v in res.metric))
    for i in range(m):
        cells = []
        for j in range(m):
            cells.append("---".rjust(w) if i == j
                         else f"{res.pmatrix[i, j] * 100:.1f}%".rjust(w))
        lines.append(f"Row: {res.names[i]}".ljust(18) + "".join(cells))
    return "\n".join(lines)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def _main():
    import argparse
    import pandas as pd

    ap = argparse.ArgumentParser(
        description="Compare forecasting models (BA.RMSE / BA.Model_test / BA.Model_score_test).")
    ap.add_argument("csv", help="input CSV")
    ap.add_argument("--truth", required=True, help="name of the truth / outcome column")
    ap.add_argument("--models", required=True,
                    help="point forecasts: comma-separated prediction columns, one per model")
    ap.add_argument("--score", choices=["brier", "log"], default=None,
                    help="categorical scoring rule; --models then lists K columns per model, "
                         "grouped left-to-right (needs --k)")
    ap.add_argument("--k", type=int, default=None,
                    help="number of categories per model when --score is used")
    ap.add_argument("--categories", default=None,
                    help="comma-separated category labels (maps a non-integer truth column)")
    args = ap.parse_args()

    df = read_table(args.csv)
    cols = [c.strip() for c in args.models.split(",")]
    truth = df[args.truth].to_numpy()

    if args.score is None:
        res = model_test(df[cols].to_numpy(), truth, names=cols)
    else:
        if not args.k:
            ap.error("--score requires --k (categories per model)")
        mats = [df[cols[i:i + args.k]].to_numpy() for i in range(0, len(cols), args.k)]
        names = [f"Model {i + 1}" for i in range(len(mats))]
        cats = args.categories.split(",") if args.categories else None
        res = model_score_test(truth, mats, rule=args.score, categories=cats, names=names)

    print(format_matrix(res))
    j = res.best()
    beaten = res.significantly_beaten_by_best(0.05)
    print(f"\nbest: {res.names[j]} ({res.metric_label} {res.metric[j]:.4f}) over {res.n} games")
    print(f"significantly beats (5%): {beaten if beaten else 'none'}")


if __name__ == "__main__":
    _main()
