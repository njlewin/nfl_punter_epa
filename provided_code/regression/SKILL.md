---
name: regression
description: >
  Fit linear or logistic regression by least squares / maximum likelihood and
  report coefficients, standard errors, p-values, and fit statistics -- matching
  the CBS Business Analytics add-in functions LinearRegTrain / LinearRegPredict
  and LogisticRegTrain / LogisticRegPredict, with an option to print the results
  as the add-in's output block. Both families share the add-in's optional
  arguments: include/exclude the constant, missing-value action (drop /
  resample-impute / mean-impute), per-variable column selection, and integer row
  weights; linear adds an optional F-test. Use whenever the input is a table with
  an outcome column and one or more numeric predictors and the goal is a fitted
  model, its coefficient table, or fitted/predicted values -- a continuous
  outcome calls for linear, a 0/1 outcome for logistic.
---

# Linear and logistic regression (add-in compatible)

One module, two families that share the same output block and options. Pick the
family by the outcome: continuous -> `LinearRegTrain`, 0/1 -> `LogisticRegTrain`.

## What each family reports

    LINEAR    y = b0 + b1 x1 + ... + bk xk + e            (ordinary least squares)
      std error : sqrt(diag( s^2 (X'X)^{-1} )),  s^2 = RSS / (n - p)
      p-value   : two-sided t with (n - p) degrees of freedom
      R-sqr     : centered 1 - RSS/TSS with a constant; uncentered 1 - RSS/sum(y^2)
                  without one
      F-stat    : optional (f_test=True) -- overall-fit F and its p-value

    LOGISTIC  P(y=1) = 1/(1+exp(-w)),  w = b0 + b1 x1 + ... + bk xk   (MLE, IRLS)
      std error : sqrt(diag( (X'WX)^{-1} )),  W = diag(p_i (1-p_i))
      p-value   : two-sided Wald against the normal, 2 (1 - Phi(|z|))
      log-lik   : model log-likelihood

Both report Number valid obs and Total obs. The two families differ only in the
fit and these scalars; the preprocessing, the output block, and the prediction
path are shared.

## Matches the add-in exactly

Golden tests take their expected numbers from the add-in itself:

- **linear small** (with constant): coefficients `7.854, 0.114, 0.023, 0.034`,
  R-sqr `0.195`, 9 valid / 10 total -- matched to ~1e-15.
- **linear full** (no constant, column select, weights, F-test): matches
  coefficients, std errors, uncentered R-sqr `0.876`, F-stat `21.119`, and its
  p-value `0.19%` -- to ~1e-15.
- **logistic small** (the screenshot example): coefficients `-2.047, 0.301,
  -1.432, -0.207`, log-likelihood `-6.2`, 17 valid / 18 total -- to ~1e-10.
- **logistic full** (no constant, column select, weights) -- to ~1e-8.

## Shared optional arguments (mirror the add-in)

- `constant` --- include (default) or exclude the intercept.
- `na_action` --- `0`/omitted: drop rows with any missing value (default);
  `2`: mean-impute missing predictors; `1`: resample-impute (seeded).
- `column_select` --- per-variable `1/0` flags to include/exclude X columns.
- `row_weight` --- integer weight per row; `0` excludes the row.
- `f_test` (linear only) --- add the F-stat and its p-value to the block.

**Row-weight convention** (reverse-engineered from the add-in's examples):
weights act as *frequency* weights for the coefficients, but the reported std
errors, R-sqr / log-likelihood, and F-stat use unit weight on the distinct valid
rows, and Number valid obs counts distinct rows with weight `> 0`. The logistic
example exercises weights `> 1`, pinning this down; the linear example only uses
`0/1` weights, so linear frequency-weight multiplicity follows the same rule by
analogy, not by independent verification.

**Note on `na_action == 1`:** resampling is seeded and reproducible, but will not
match the add-in's own RNG bit-for-bit. Use `na_action == 2` for a deterministic
imputation both sides agree on.

## Checkable properties (what the harness verifies)

Hold only at a correct fit, so they need no reference numbers:

- **Linear:** weighted normal equations `X' W (y - Xb) = 0`; with a constant,
  weighted residuals sum to zero; residual df `> 0`.
- **Logistic:** weighted score `X' W (y - p) = 0`; with a constant,
  `sum(w y) = sum(w p)`; log-likelihood `<= 0`; IRLS converged.
- **Both:** on a large sample from a known `beta`, the fit recovers it within
  sampling error and (when installed) agrees with an independent implementation
  (numpy `lstsq` for linear, scikit-learn for logistic).

## Input / outputs

Input: a CSV / DataFrame with an outcome column and numeric predictors; predictor
column names become the coefficient labels (intercept labeled `Constant`). Rows
with a missing outcome are always dropped.

Output: a `RegressionResult` with `family`, `names`, `coef`, `se`, `pvalue`,
`n_valid`, `n_total`, `cov`, family scalars (`loglik`; or `r2`, `df_resid`,
`fstat`, `fpvalue`), and a `.predict(new_X)` method (fitted `y` for linear,
`P(y=1)` for logistic). `addin_block(res)` returns the block as a DataFrame
(writable to Excel); `format_block(res)` returns the text version, whose header
`Y (rows,cols)` reproduces the add-in's array-dimension label.

## How to run

```python
import regression as reg, pandas as pd
df  = pd.read_csv("data.csv")
lin = reg.LinearRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]], f_test=True)
log = reg.LogisticRegTrain(df["Y"], df[["Y01_predictors"]])   # 0/1 outcome
print(reg.format_block(lin))                 # add-in block, as text
block = reg.addin_block(log)                 # add-in block, as a DataFrame
yhat  = lin.predict(new_X)                   # linear: fitted y
prob  = log.predict(new_X)                   # logistic: P(y=1)

# add-in optional arguments, either family:
res = reg.LinearRegTrain(df["Y"], df[["Var1", "Var2", "Var3"]],
                         constant=False, column_select=[1, 0, 1],
                         row_weight=df["w"], na_action=2, f_test=True)
```

```
python regression.py data.csv --family linear   --y Y --x Var1,Var2,Var3 --f-test
python regression.py data.csv --family logistic --y Y --x Var1,Var2,Var3 --block
python regression.py data.csv --family linear   --y Y --x V1,V2,V3 --no-constant --select 1,0,1 --weight w
```

## Tests

- **Golden + recovery** (`tests/test_regression.py`, fixtures in `tests/`): the
  four add-in golden cases above (with expected numbers from the add-in, so they
  are correct independently of this code), the output blocks, per-family
  large-sample recovery with exact first-order-condition checks, and a
  scipy-absent run confirming the fallback CDFs still match. Run:
  `python tests/test_regression.py` (exits nonzero on failure).

- **Acceptance harness** (`check_regression.py`): validates the first-order and
  sanity invariants on any data file for either family; `--expect ref.csv`
  (columns `term, coef, se, pvalue`) also locks the numbers to a reference.

  ```
  python check_regression.py data.csv --family logistic --y Y --x V1,V2,V3
  python check_regression.py tests/lin_small_addin.csv --family linear \
      --y Y --x Var1,Var2,Var3 --expect tests/lin_small_addin_expected.csv
  ```

## TypeScript

A TypeScript port lives in `ts/`, with the same functions and the same golden
tests, reading the **same fixture CSVs** from `tests/` so both languages are
checked against one source of truth. Zero runtime dependencies and no build step —
Node 22.18+ strips types natively.

```
cd ts
node tests/test_regression.ts    # golden + recovery + invariant tests
node check_regression.ts ../tests/lin_small_addin.csv --family linear \
    --y Y --x Var1,Var2,Var3 --expect ../tests/lin_small_addin_expected.csv
npx tsc --noEmit                 # optional typecheck; offline, no install needed
```

Names are camelCase (`LinearRegTrain` → `linearRegTrain`, `addin_block` →
`addinBlock`). `y` is `number[]`, `X` is `number[][]`, and the shared options are
an object (`{ constant, naAction, columnSelect, rowWeight, xNames, seed }`); the
`RegressionResult` fields are `nValid`, `nTotal`, `dfResid`, `nIter`.

Because JavaScript has neither scipy nor numpy, `ts/linalg.ts` supplies both the
distribution CDFs and the matrix routines: `lgamma`, `gammainc`, `erf` (via
`P(1/2, x²)`), `betainc`, `normCdf`, `tSfAbs`, `fSf`, plus `solve`, `inverse`, and
`lstsq`. All are validated against scipy/numpy to ~1e-14 relative or better. The
two ports agree to **1.2e-14** across every golden fixture (the logistic IRLS
coefficients to ~1e-16).

Two deliberate differences from the Python module, both surfaced rather than
hidden:

- **`lstsq` uses the normal equations**, not an SVD. That is adequate for the
  well-posed designs the add-in fits and matches numpy on the fixtures, but a
  rank-deficient design raises instead of returning numpy's minimum-norm solution.
- **`naAction: 1` (resample-impute) will not match the Python port.** It draws from
  a seeded mulberry32 RNG where Python draws from numpy's Generator; neither
  matches the add-in's RNG either. `naAction` 0 and 2 are fully deterministic and
  agree across both languages to machine precision.

## Notes

- Linear needs `n > p` (residual df `> 0`) and non-collinear predictors; logistic
  additionally fails under perfect separation (a coefficient runs off to infinity
  and its std error blows up).
- Excluding the constant drops the intercept row and switches R-sqr to the
  uncentered form, matching the add-in.
- Display precision in the block is set by `addin_block(..., decimals=...)`; the
  exact unrounded values are always on the `RegressionResult`.
- **Delimiter is auto-detected.** Any data file this skill reads may be
  comma-separated (`.csv`) or semicolon-separated (`.txt`, as the scrapers emit);
  both Python and TypeScript sniff the header and parse accordingly, so no `--sep`
  flag is needed. Detection counts separators in the header only and ignores
  quoted fields, which keeps it safe when a *field* contains the other character.
  `sniff_sep(path)` / `read_table(path)` in Python and `sniffSep(header)` /
  `parseCsv(text, {sep, comment})` in TypeScript are exported if you need them
  directly. Both honor `#` comment lines, which the `*_expected.csv` fixtures use
  to carry their scalar values.
- `pip install numpy pandas`. `scipy` (normal / t / F CDFs) is optional -- a
  self-contained incomplete-beta fallback is used if it is absent, matching scipy
  to machine precision. `scikit-learn` is used only by the test's logistic
  cross-check and is skipped if missing.

## Extending to the rest of the add-in family

The same block, options, and preprocessing cover the other `*RegTrain` functions
in the add-in workbook (polynomial, fixed-effect, 2SLS, multinomial logistic).
Each adds one fit function and, at most, a couple of scalar rows via
`RegressionResult.scalar_rows`; the shared core is meant to absorb them without
duplicating the plumbing.
