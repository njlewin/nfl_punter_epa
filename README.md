# NFL punter EPA

How good is an NFL punter, measured in points rather than yards? This project scores every NFL punt from 2021 through
week 12 of 2026 by its **expected points added (punt EPA)**. It then uses that score to answer three questions about
punters, and exports the results as data for a website.

**Website:** https://punt-nfl-sa-2026-76393.lovable.app/

This is a project for **B8131 Sports Analytics** at **Columbia Business School**, taught by **Mark Broadie**.

> **Authorship:** Claude (Anthropic's AI assistant, via Claude Code) wrote all of the code in this repository under
> human guidance. The human set the questions, made the modelling and data-cleaning decisions, and reviewed the results.

## The metric

```
punt EPA = ep_end − b(yfog)
```

- `ep_end` is the expected points of the next possession after the punt, from the play-by-play data. It already
  reflects the return, touchback, penalty and any fumble.
- `yfog` is the line of scrimmage in yards from the punting team's own goal line (`100 − yardline_100`).
- `b(yfog)` is the baseline: the average `ep_end` of a 2021–25 regular-season punt from that spot on the field. It is
  a quadratic regression, `b = −2.642 + 0.07310·yfog − 0.000531·yfog²` (R² = 0.386, n = 10,250).

A positive punt EPA means the punt left the opponent in a worse spot than an average punt from the same place.
Multiplying the average by 65 (about one season's punts) converts it to points per season.

## Method

1. **Load and clean.**
   - Regular-season punts are analysed. Playoff punts are scored and exported but used nowhere else.
   - Three touchbacks that were reversed on review are corrected.
   - Some punts count toward punts and gross and net averages, matching ESPN, but get no punt EPA:
     - end-of-half punts and the one replayed punt;
     - punts the punting team kept (`retained`) or that ended in its own touchdown (`pos_td`);
     - punts where `ep_end` is exactly 0: either the next play is a kneel-down, or the value is missing.
   - All of these decisions are in the first code cell of the notebook.
2. **ESPN check.** Punts, gross average and net average are rebuilt from the play-by-play data and compared with
   ESPN's punting table. 207 of 235 punter-seasons match exactly. The remaining differences are:
   - 27 in 2026, where ESPN's return yards stop at week 10 but its other columns run through week 12;
   - one rounding tie.
3. **Model test.** Three candidate baselines are compared on 2021–22 punts: quadratic, cubic, and quadratic plus a
   dome indicator.
   - The data are split 50/50 at random 200 times.
   - On each split, a richer model replaces quadratic only if it predicts the held-out half significantly better
     (Diebold–Mariano test, p < 0.05).
   - Quadratic is kept in 64% of splits, so it is the model used.
4. **Final fit and calibration.** The chosen model is refit on 2021–25. A calibration plot with 10 equal-count bins
   checks that predicted and actual `ep_end` agree across the field.
5. **Punt EPA and leaderboard.** Every punt is scored, then aggregated to a punter-season leaderboard. The thresholds
   are ≥ 30 punts, or ≥ 20 for the partial 2026 season.
6. **Three questions:**
   - **6a. The Stonehouse question.** In 2024 Ryan Stonehouse ranked 3rd of 30 in gross average but 30th in net average
     and 29th in punt EPA. The section breaks his punts down by outcome (returns, touchbacks, fair catches and so on)
     and tests whether his EPA is significantly below average. It is not: p = 0.17 against 0, and p = 0.11 against
     the 2024 league mean.
   - **6b. The trade question.** Does punting skill persist from one season to the next? About a third of a punter's
     above-average season carries over (year-to-year slope 0.34). Variance components give the spread in true skill
     (σ0 = 0.067 points per punt). One 65-punt season gets 41% weight against the league average. Career punt EPA is
     shrunk toward the league mean (Bayesian normal model). The best current punters to trade for are **Cooke,
     Dickson and McNamara**.
   - **6c. The value question.** What is a good punter worth? A punter at the 75th percentile of true skill is worth
     about +3 points per season over an average punter, and one at the 90th percentile about +6. Single-season numbers
     look larger because they include luck. In 2026 only 6 of 32 punters are clearly above the baseline.
7. **Export.** CSV and JSON files for the website go to `outputs/site/`, listed in `site_manifest.json`.

All the numbers above come from the current notebook run. Re-running the notebook regenerates them.

## Repository layout

```
assignment/          Assignment brief (PDF) and chart guidelines (good_practices.html)
data/                nfl_punt_2021_2026.txt (play-by-play punts), espn_punting_2021_2026.txt (ESPN reference); ';'-separated
provided_code/       Course code used by the notebook (not reimplemented):
  regression/          LinearRegTrain: the b(yfog) fits and persistence regressions
  model_test/          model_test: paired Diebold–Mariano comparison of candidate models
  calibration/         calibration_plot: equal-count calibration bins
  bayes/               bayes_normal_array: normal–normal shrinkage of punter means
notebooks/
  analysis.ipynb       The whole analysis, sections 1–7
outputs/
  site/                Data for the website (see site_manifest.json for every file)
  figures/             Charts saved from the notebook (Stonehouse scatter, value dot plot)
  site_backup/         Earlier copy of outputs/site
  tables/              Earlier intermediate tables
```

### Key files in `outputs/site/`

| File | Contents |
|---|---|
| `punts_scored.csv` | Every punt (regular season and playoffs) with flags, `ep_end`, `b(yfog)` and punt EPA |
| `leaderboard.csv` | Punter-season punts, gross and net average, inside-20, touchbacks, blocks, punt EPA |
| `byfog_curve.csv` | The baseline curve over the observed range (yfog 1–72) |
| `final_model.json`, `model_test.json`, `calibration_bins.csv` | Baseline model, model choice, calibration |
| `espn_reference.csv` | Comparison with ESPN |
| `q1_stonehouse.json` | 6a results |
| `q2_*.csv`, `q2_*.json` | 6b persistence, variance components and trade ranking |
| `q3_value_2026.csv`, `q3_value_2026.json` | 6c value per punter, with chart labels |
| `site_manifest.json` | List of exported files with descriptions and a run timestamp |

## Running it

Developed and tested on Python 3.14.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install numpy pandas scipy scikit-learn matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb   # or open it and choose "Run All"
```

The notebook finds the project root whether it runs from the repo root or from `notebooks/`. A full run takes a
few minutes, mostly the 200 repeated model-test splits. It overwrites everything in `outputs/site/` and the two
charts in `outputs/figures/`.

## Data notes

- The 2026 data run through week 12 only. 2026 results are labelled as partial-season, and 2026 is scored but never
  used to fit the baseline.
- League-average punt EPA drifts upward by season, from −0.03 in 2021 to +0.06 in 2026. Single-season comparisons
  should be read against that season's league average; the notebook reports both.
