---
name: calibration
description: >
  Draw calibration (reliability) plots and compute the binned-statistics table
  behind them, matching the CBS Business Analytics add-in function BA.Binned_stats
  and the calibration figures in the Session 4 notes. Bins predictions, plots mean
  prediction vs mean realized outcome per bin with +/- (mult x SE) error bars, a
  45-degree reference line, and square axes. Supports probability calibration
  (0/1 outcomes, binomial SE) and margin calibration (continuous outcomes), two
  binning schemes (equal-width and equal-count/quantile) plus explicit edges, a
  side-by-side bucketing comparison, and multi-model panels. Use whenever there
  are predicted probabilities or margins and realized outcomes and the goal is to
  see whether the predictions mean what they say -- or to produce the binned table.
---

# Calibration plots and binned statistics

A calibration plot bins the predictions, then plots the mean prediction in each
bin (horizontal) against the mean realized outcome (vertical). A well-calibrated
model sits on the 45-degree line; systematic drift off it is miscalibration. Each
marker carries a +/- (mult x SE) error bar with

    SE = std(actual in bin, ddof=0) / sqrt(n)

which for a 0/1 outcome is the binomial SE `sqrt(w(1-w)/n)` (w = empirical rate in
the bin) -- the notes' `2*sqrt(w(1-w)/n)` interval at mult = 2. The reported
"Stderr Actual" already includes the multiplier, so it is the error-bar
half-length directly.

## Matches the add-in / notes

`binned_stats` reproduces the `BA_binned_stats` sheet exactly -- bin labels,
counts, Avg Predicted, Avg Actual, and the 2xSE "Stderr Actual" column, to ~1e-12
(golden test). The two plot styles reproduce the notes' figures: `default`
(sans-serif, solid red 45-degree line, blue diamonds) matches
`calibration_a_vs_b.pdf`; `course` (serif, dashed black 45-degree line, red
circles / blue squares) matches `fig_s5_*` / `fig_s6_*`.

## Binning -- the one real choice

    equal_width   equal-width bins across the range ([0, 1] for probabilities).
                  Round, interpretable x-positions; but a sparse tail bin holds
                  few games and gets a large error bar.  The notes' default: ten
                  equal-width bins.
    equal_count   quantile bins holding ~equal numbers of games.  Uniform error
                  bars and no empty bins, at the cost of uneven, data-dependent
                  x-positions.  Better for skewed / concentrated predictions.
                  (Heavy ties -- e.g. predictions capped at 0.01 / 0.99 -- cannot
                  be split, so tied edges collapse into fewer, uneven bins; every
                  row is still covered.)

`compare_bucketings` draws several schemes side by side so the choice is made by
eye.

**Recommendation.** For win-probability calibration, start with **10 equal-width
bins** when predictions span most of [0, 1] (the notes' default; clean round
x-positions, and the error bars honestly flag the sparse tails). Switch to
**equal-count deciles** when predictions concentrate in a narrow band (the tail
equal-width bins would otherwise be near-empty and jumpy). For a teaching figure,
**5 equal-width bins** reads cleanest. For **margin** calibration, prefer
**equal-count** (~8-10 bins): predicted margins are roughly bell-shaped, so
equal-width bins pile most games in the middle and leave the informative tails
with huge error bars.

## Functions

- `binned_stats(predicted, actual, bins, method, edges, include, stderr,
  stderr_mult, stdev, ddof)` --- the BA.Binned_stats table as a DataFrame.
- `bin_edges(predicted, bins, method, lo, hi)` --- edges for a scheme.
- `calibration_plot(predicted, actual, ..., style, kind, ...)` --- one series with
  error bars, diagonal, square axes; returns (ax, stats).
- `calibration_panels(pred_dict, actual, ...)` --- one panel per model (A | B ...).
- `compare_bucketings(predicted, actual, options, ...)` --- schemes side by side.
- `save(fig, path)` --- write PDF/PNG.

`kind="probability"` forces [0, 1] axes and binomial error bars; `kind="margin"`
takes axes from the data (symmetric about 0). `style` is `"course"` (default) or
`"default"`. `ddof=0` matches the add-in / notes; pass `ddof=1` for a sample SE.

## Checkable properties (what the harness verifies)

Counts sum to the rows used; the count-weighted mean of the per-bin means equals
the overall mean; for a 0/1 outcome `Stderr Actual == mult*sqrt(w(1-w)/n)`; bin
edges strictly increase. On a large simulated sample a well-calibrated model sits
within 2 SE of the diagonal in most bins while a miscalibrated one does not.

## How to run

```python
import calibration as cal
stats = cal.binned_stats(pred, actual, bins=10, method="equal_width")   # the table
ax, stats = cal.calibration_plot(pred, actual, bins=10, style="course")
cal.compare_bucketings(pred, actual,
    options=[("equal_width", 10), ("equal_count", 10), ("equal_count", 15)])
fig, axes, per_model = cal.calibration_panels({"Model A": pA, "Model B": pB}, y)
cal.save(fig, "calibration.pdf")
```

The `--out` extension chooses the format: `.pdf` for the notes, `.png` for slides
or a quick look.

```
python calibration.py data.csv --pred p --actual y --bins 10 --out cal.pdf
python calibration.py data.csv --pred p --actual y --bins 10 --out cal.png
python calibration.py data.csv --pred p --actual y --compare --out compare.pdf
python calibration.py data.csv --pred margin_hat --actual margin --kind margin \
    --method equal_count --bins 8 --out margin.pdf
python check_calibration.py data.csv --pred p --actual y --include c \
    --expect reference_table.csv
```

## Sample figures

`samples/` holds rendered examples of both styles, as PDF and PNG, so the output
can be eyeballed without running anything:

| file | what it shows |
|---|---|
| `demo_a_vs_b.pdf` | Two-model panels, `default` style — the `calibration_a_vs_b.pdf` look (sans-serif, solid red 45° line, blue diamonds). Model A miscalibrated, Model B well calibrated. |
| `demo_course.pdf` | Single series, `course` style — the `fig_s5_*` look (serif, dashed black 45° line, red circles). |
| `demo_compare.pdf` | The same data under four bucketing schemes side by side — the choice `compare_bucketings` exists to inform. |
| `demo_margin.pdf` | Margin calibration (continuous outcome), equal-count bins. |

They are generated, not hand-made. Rerun after touching the plotting code:

```
python make_samples.py       # rewrites samples/*.pdf and samples/*.png
```

Each uses a fixed seed, so re-running reproduces the same picture and a change that
quietly alters the plots shows up in a diff. The test suite regenerates them and
checks the PDFs are real PDFs, so this path cannot rot unnoticed.

## Tests

- **Golden + invariants + plots** (`tests/test_calibration.py`, fixtures in
  `tests/`): exact reproduction of the `BA_binned_stats` table, the SE formula and
  binning invariants, a large simulated calibrated-vs-miscalibrated check, and
  smoke tests that the figures render and save in both styles and both kinds. Run:
  `python tests/test_calibration.py` (exits nonzero on failure).
- **Acceptance harness** (`check_calibration.py`): validates the binned-stats
  invariants on any file; `--expect` locks the table to a reference.

## TypeScript

A TypeScript port lives in `ts/`, with the same binning and statistics and the
same golden test, reading the **same fixture CSVs** from `tests/` so both
languages are checked against one source of truth. Zero runtime dependencies and
no build step — Node 22.18+ strips types natively.

```
cd ts
node tests/test_calibration.ts  # golden + invariant + SVG tests
node check_calibration.ts data.csv --pred p --actual y --out cal.svg
node check_calibration.ts data.csv --pred p --actual y --compare --out compare.svg
npx tsc --noEmit                # optional typecheck; offline, no install needed
```

`binnedStats` reproduces the `BA_binned_stats` table bit-for-bit, identical to the
Python module. Names are camelCase (`binned_stats` → `binnedStats`, `bin_edges` →
`binEdges`).

**Graphical output differs by design.** Python draws with matplotlib (PDF/PNG, as
used for the figures in the notes). JavaScript has no matplotlib, so the port
emits standalone **SVG** instead — zero dependencies, renders in any browser, and
converts to PDF with any SVG tool. The plotting entry points are `calibrationSvg`,
`calibrationPanelsSvg`, and `compareBucketingsSvg`, each returning `{ svg, stats }`
and honoring the same `style` (`course` / `default`), `kind` (`probability` /
`margin`), bucketing, and ±2 SE options. For figures destined for the notes, use
the Python/matplotlib path.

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

- Probability vs margin only changes the axes and the SE interpretation; the
  binning and the table are the same.
- Multi-model comparison: overlay series on one `ax` (as in `fig_s6_*`) by calling
  `calibration_plot` repeatedly with the same `ax` and different colors/markers, or
  use `calibration_panels` for one panel each (as in `calibration_a_vs_b.pdf`).
- `pip install numpy pandas`; `matplotlib` is required only for the plotting
  functions, not for `binned_stats`. Fonts use bundled DejaVu / Liberation Serif
  -- no font or LaTeX install needed.
