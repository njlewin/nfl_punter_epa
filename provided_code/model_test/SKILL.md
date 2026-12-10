---
name: model-test
description: >
  Compare two or more forecasting models and decide whether one is significantly
  better, using a paired Diebold-Mariano test on game-level differences in loss --
  matching the CBS Business Analytics add-in functions BA.RMSE, BA.Model_test,
  BA.Model_score, and BA.Model_score_test. Reports per-model RMSE (point
  forecasts) or average proper-scoring-rule loss (Brier / log for categorical
  probability forecasts), plus a matrix of one-sided p-values for "model j beats
  model i", in the add-in's block layout. Use whenever there are competing model
  predictions on the same set of games/outcomes and the goal is to rank them and
  test the difference -- not just eyeball RMSE, accuracy, or R-squared.
---

# Model comparison test (add-in compatible)

## The problem

A lower RMSE, a higher accuracy, or a better R-squared does not, on its own,
establish that one forecasting model is genuinely better than another. The tool
that settles it is a **paired test on the game-level differences in loss** between
two models (Diebold & Mariano 1995): pairing removes the shared game-to-game
difficulty, so the standard error of the mean difference is small and the test is
powerful.

## The test

For each game i, form the loss difference `d_i = loss_i(A) - loss_i(B)` and test
whether its mean is zero:

    dbar = mean(d),   s_d = sample sd (ddof=1),   SE = s_d / sqrt(N)
    z    = dbar * sqrt(N) / s_d
    p    = 1 - F_{t, N-1}(z)          (one-sided; small p => B better)

The reference distribution is Student-t with N-1 df (indistinguishable from the
normal beyond a few hundred games). For point forecasts the per-game loss is the
squared error (the Brier score of a 0/1 outcome); for categorical probability
forecasts it is a proper scoring rule -- the Brier (quadratic) score
`sum_j (p_j - 1[j=k])^2` or the log loss `-ln(p_k)`.

## The comparison matrix

For M models the result is an M x M matrix; cell **(i, j) is the one-sided
p-value for "model j is significantly better than model i"** (better = smaller
loss = lower RMSE). Reading rule: find the lowest-RMSE model, read DOWN its
column, and any cell below your threshold marks a model it significantly beats.
By construction `P[i,j] + P[j,i] = 1`, and `P[i,j] < 0.5` exactly when model j has
the lower RMSE, so the reverse-direction cells are only a sanity check.

## Matches the add-in / notes exactly

Golden cases, expected numbers from the add-in sheets and the Session 4 notes:

- **13 games, 3 models** (`BA_rmse_model_test`): RMSE `1.1486 / 0.5250 / 0.6396`
  and the full 3x3 p-value matrix -- matched to ~1e-12.
- **ten-game illustration** (notes Table): RMSE `0.4682 / 0.4050`, `z = 1.91`,
  `p = 4.4%` on t9, reverse cell `95.6%` -- the hand-computable check.
- **9 games, Brier & log loss** (`scoring_rule`): per-game scores, average scores
  `0.3721 / 0.6420`, and the score-test matrix -- matched to ~1e-12.

## Functions

- `rmse(data, truth=None)` --- per-column RMSE; `data` are errors, or predictions
  with a `truth` column.
- `model_test(predictions, truth[, names])` / `model_test(errors=...)` --- point
  forecasts; RMSE row + p-value matrix.
- `score_per_game(truth, probs, rule)` --- per-game Brier or log loss.
- `model_score(truth, model_probs, rule)` --- average score per model.
- `model_score_test(truth, model_probs, rule[, categories, names])` --- categorical
  forecasts; average-score row + p-value matrix.
- `paired_loss_test(loss_a, loss_b)` --- the underlying `(z, p, dbar, sd)`.
- `addin_matrix(res)` / `format_matrix(res)` --- the "Model test (rows, cols)"
  block as a DataFrame or text. `res.best()`, `res.pvalue(better, worse)`,
  `res.significantly_beaten_by_best(alpha)` read it programmatically.

`truth` for scoring may be 1-based integer categories (the add-in convention) or
labels with a `categories=[...]` mapping; pass `zero_indexed=True` for 0-based.

## Checkable properties (what the harness verifies)

Hold only if the test is right, so they need no reference numbers: the matrix is
anti-symmetric (`P[i,j] + P[j,i] = 1`); the diagonal is blank; `P[i,j] < 0.5`
exactly when column model j has the lower RMSE; identical model columns give
`p = 0.5` and equal RMSE. The large test additionally simulates games where one
model is genuinely better and confirms the test recovers that at high
significance.

## How to run

```python
import model_test as mt
res = mt.model_test(predictions, truth, names=["A", "B", "C"])   # predictions (N, M)
print(mt.format_matrix(res))                 # the add-in block
res.best(), res.pvalue("B", "A"), res.significantly_beaten_by_best(0.05)

# categorical probability forecasts, Brier or log loss:
res = mt.model_score_test(truth_idx, [probs_A, probs_B], rule="brier")
```

```
python model_test.py data.csv --truth y --models M1,M2,M3
python model_test.py data.csv --truth y --models M1a,M1b,M1c,M2a,M2b,M2c \
    --score brier --k 3 --categories A,B,C
python check_model_test.py data.csv --truth y --models M1,M2,M3 \
    --expect-rmse 1.1486,0.5250,0.6396
```

## Tests

- **Golden + large** (`tests/test_model_test.py`, fixtures in `tests/`): the three
  add-in / notes golden cases above, the output block, and a large simulated
  comparison checking the exact matrix invariants and recovery of a genuinely
  better model, plus a scipy-absent run confirming the t-CDF fallback. Run:
  `python tests/test_model_test.py` (exits nonzero on failure).
- **Acceptance harness** (`check_model_test.py`): validates the matrix invariants
  on any data file; `--expect-rmse` / `--expect-matrix` also lock the numbers.

## TypeScript

A TypeScript port lives in `ts/`, with the same functions and the same golden
tests, reading the **same fixture CSVs** from `tests/` so both languages are
checked against one source of truth. Zero runtime dependencies and no build step —
Node 22.18+ strips types natively.

```
cd ts
node tests/test_model_test.ts   # golden + invariant tests (reads ../tests/*.csv)
node check_model_test.ts data.csv --truth y --models M1,M2,M3
npx tsc --noEmit                # optional typecheck; offline, no install needed
```

Names are camelCase (`model_test` → `modelTest`, `score_per_game` →
`scorePerGame`). Since JavaScript has no scipy, the Student-t CDF is computed from
a self-contained incomplete-beta / Lanczos log-gamma implementation, verified
against scipy to ~1e-14 (relative ~1e-16); the p-value matrix reproduces the
add-in to ~6e-16, same as Python.

## Notes

- **Delimiter is auto-detected.** Any data file this skill reads may be
  comma-separated (`.csv`) or semicolon-separated (`.txt`, as the scrapers emit);
  both Python and TypeScript sniff the header and parse accordingly, so no `--sep`
  flag is needed. Detection counts separators in the header only and ignores
  quoted fields, which is what makes it safe when a *field* contains the other
  character (e.g. `"[0,0.1)"` bin labels, or dates like `Tuesday, March 18, 2025`).
  `sniff_sep(path)` / `read_table(path)` in Python and `sniffSep(header)` /
  `parseCsv(text, sep?)` in TypeScript are exported if you need them directly; pass
  an explicit separator to override detection.

- The paired test assumes the two models are scored on the **same** games in the
  same order; misaligned rows silently invalidate the pairing.
- Small samples: with a few games the Student-t tails matter (the ten-game case
  gives 4.4% under t9 versus 2.8% under the normal); the add-in and this skill use
  t.
- `pip install numpy` (and `pandas` for the DataFrame block / CLI). `scipy`
  (Student-t CDF) is optional -- a self-contained incomplete-beta fallback is used
  if it is absent, matching scipy to machine precision.
