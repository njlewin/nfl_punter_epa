"""Tests for the model_test skill.  Run: python tests/test_model_test.py  (exits nonzero on failure).

GOLDEN cases take their expected numbers from the CBS add-in sheets and the
Session 4 notes, so they are correct independently of this code:

  ba_rmse_13game.csv  -- BA.RMSE + BA.Model_test on 13 games, 3 models
  tengame.csv         -- the hand-computable ten-game illustration (z=1.91, p=4.4%)
  scoring_9game.csv   -- BA.Model_score + BA.Model_score_test, Brier & log loss

LARGE case: many games simulated from a known truth where model B is genuinely
better than model A, checking the exact matrix invariants (anti-symmetry, the
RMSE-ordering / p<0.5 equivalence, diagonal), that the test recovers B's
superiority at high significance, and that two identical models give p=0.5 with
equal RMSE.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import model_test as mt  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------
# 1. 13-game RMSE + model-test golden
# ------------------------------------------------------------------

def test_rmse_13game():
    print("13-game RMSE + model test (add-in sheet):")
    df = pd.read_csv(os.path.join(HERE, "ba_rmse_13game.csv"))
    truth = df["truth"].to_numpy()
    preds = df[["Model1", "Model2", "Model3"]].to_numpy()

    exp_rmse = np.array([1.148608063894804, 0.5249805367556967, 0.6395554590818106])
    r = mt.rmse(preds, truth)
    check("RMSE (predictions + truth)", float(np.max(np.abs(r - exp_rmse))) < 1e-12,
          f"max dev={np.max(np.abs(r - exp_rmse)):.2e}")
    # Same result from errors directly.
    r2 = mt.rmse(preds - truth[:, None])
    check("RMSE (errors directly)", float(np.max(np.abs(r2 - exp_rmse))) < 1e-12)

    res = mt.model_test(preds, truth)
    check("metric == RMSE", float(np.max(np.abs(res.metric - exp_rmse))) < 1e-12)

    exp_P = np.array([
        [np.nan, 0.0029068761865103762, 0.0005757845183623969],
        [0.9970931238134897, np.nan, 0.7746446192057872],
        [0.9994242154816376, 0.22535538079421286, np.nan],
    ])
    dev = np.nanmax(np.abs(res.pmatrix - exp_P))
    check("p-value matrix matches add-in", dev < 1e-12, f"max dev={dev:.2e}")
    check("best model is Model 2 (index 1)", res.best() == 1, res.names[res.best()])


# ------------------------------------------------------------------
# 2. Ten-game hand-computable golden
# ------------------------------------------------------------------

def test_tengame():
    print("ten-game illustration (notes, t9):")
    df = pd.read_csv(os.path.join(HERE, "tengame.csv"))
    y = df["y"].to_numpy()
    preds = df[["pA", "pB"]].to_numpy()
    res = mt.model_test(preds, y, names=["Model A", "Model B"])

    check("RMSE_A == 0.4682", abs(res.metric[0] - 0.4682) < 5e-5, f"{res.metric[0]:.4f}")
    check("RMSE_B == 0.4050", abs(res.metric[1] - 0.4050) < 5e-5, f"{res.metric[1]:.4f}")

    z, p, dbar, sd = mt.paired_loss_test((preds[:, 0] - y) ** 2, (preds[:, 1] - y) ** 2)
    check("z == 1.91", abs(z - 1.91) < 5e-3, f"z={z:.3f}")
    check("dbar == 0.0552", abs(dbar - 0.0552) < 5e-5, f"dbar={dbar:.4f}")
    check("sd == 0.0916", abs(sd - 0.0916) < 5e-5, f"sd={sd:.4f}")
    check("p(B beats A) == 4.4%", abs(res.pmatrix[0, 1] - 0.044) < 5e-4,
          f"{res.pmatrix[0, 1] * 100:.2f}%")
    check("reverse cell == 95.6%", abs(res.pmatrix[1, 0] - 0.956) < 5e-4,
          f"{res.pmatrix[1, 0] * 100:.2f}%")


# ------------------------------------------------------------------
# 3. Scoring rules + score-test golden
# ------------------------------------------------------------------

def test_scoring():
    print("scoring rules + score test (add-in sheet):")
    df = pd.read_csv(os.path.join(HERE, "scoring_9game.csv"))
    truth = df["truth"].to_numpy()                       # 1-indexed categories
    m1 = df[["M1_A", "M1_B", "M1_C"]].to_numpy()
    m2 = df[["M2_A", "M2_B", "M2_C"]].to_numpy()

    # Per-game Brier and log loss for model 1 (a couple of add-in reference values).
    brier1 = mt.score_per_game(truth, m1, rule="brier")
    check("per-game Brier row 1", abs(brier1[0] - 0.3049999999999999) < 1e-12,
          f"{brier1[0]:.6f}")
    log1 = mt.score_per_game(truth, m1, rule="log")
    check("per-game log loss row 1", abs(log1[0] - 0.5978370007556204) < 1e-12,
          f"{log1[0]:.6f}")

    avg = mt.model_score(truth, [m1, m2], rule="brier")
    check("avg Brier scores match add-in",
          abs(avg[0] - 0.3720927536033113) < 1e-12
          and abs(avg[1] - 0.6419753086419754) < 1e-12,
          f"{avg[0]:.6f}, {avg[1]:.6f}")

    res = mt.model_score_test(truth, [m1, m2], rule="brier", names=["Model 1", "Model 2"])
    check("score-test p(M2 beats M1) == add-in",
          abs(res.pmatrix[0, 1] - 0.9945357361481411) < 1e-12, f"{res.pmatrix[0, 1]:.6f}")
    check("score-test p(M1 beats M2) == add-in",
          abs(res.pmatrix[1, 0] - 0.005464263851858905) < 1e-12, f"{res.pmatrix[1, 0]:.6f}")

    # Categorical labels + categories mapping should match the 1-indexed path.
    lab = np.array(["A", "B", "B", "C", "A", "A", "C", "B", "A"])
    avg_lab = mt.model_score(lab, [m1, m2], rule="brier", categories=["A", "B", "C"])
    check("label + categories mapping matches integer path",
          float(np.max(np.abs(avg_lab - avg))) < 1e-12)


# ------------------------------------------------------------------
# 4. Output block
# ------------------------------------------------------------------

def test_block():
    print("add-in matrix block:")
    df = pd.read_csv(os.path.join(HERE, "ba_rmse_13game.csv"))
    res = mt.model_test(df[["Model1", "Model2", "Model3"]].to_numpy(), df["truth"].to_numpy())
    block = mt.addin_matrix(res)
    check("block top row is RMSE", list(block.index)[0] == "RMSE")
    check("block tag shows dims", block.index.name == "Model test (5,4)", block.index.name)
    check("block diagonal blank", block.iloc[1, 0] == "" and block.iloc[2, 1] == "")
    check("block off-diagonal is percent", block.iloc[1, 0 + 1] == "0.3%",
          block.iloc[1, 1])


# ------------------------------------------------------------------
# 5. Large: invariants + recovery of a genuinely better model
# ------------------------------------------------------------------

def test_large():
    print("large simulated comparison + invariants:")
    rng = np.random.default_rng(20260714)
    N = 4000
    q = rng.uniform(0.15, 0.85, size=N)          # true home-win probability
    y = (rng.uniform(size=N) < q).astype(float)
    # Model B = truth; Model A = truth pushed toward 0.5 (worse but correlated).
    pB = q
    pA = 0.5 + 0.6 * (q - 0.5)
    pC = q.copy()                                 # identical to B
    preds = np.column_stack([pA, pB, pC])
    res = mt.model_test(preds, y, names=["A", "B", "C"])

    # Exact matrix invariants.
    m = 3
    anti = max(abs(res.pmatrix[i, j] + res.pmatrix[j, i] - 1.0)
               for i in range(m) for j in range(m) if i != j)
    check("P[i,j] + P[j,i] == 1", anti < 1e-12, f"max dev={anti:.2e}")
    check("diagonal is NaN", all(np.isnan(res.pmatrix[i, i]) for i in range(m)))

    # P[i,j] < 0.5  <=>  model j has the lower RMSE than model i.
    ok = True
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            lower_rmse_j = res.metric[j] < res.metric[i]
            below_half = res.pmatrix[i, j] < 0.5
            if abs(res.metric[j] - res.metric[i]) > 1e-12 and lower_rmse_j != below_half:
                ok = False
    check("p<0.5 iff column model has lower RMSE", ok)

    # Recovery: B genuinely better than A, at high significance.
    check("B has lower RMSE than A", res.metric[1] < res.metric[0],
          f"{res.metric[1]:.4f} < {res.metric[0]:.4f}")
    check("B beats A significantly (p<0.001)", res.pvalue("B", "A") < 1e-3,
          f"p={res.pvalue('B', 'A'):.2e}")

    # Identical models: exactly p=0.5 and equal RMSE.
    check("identical models -> equal RMSE", abs(res.metric[1] - res.metric[2]) < 1e-12)
    check("identical models -> p == 0.5", abs(res.pmatrix[1, 2] - 0.5) < 1e-12,
          f"p={res.pmatrix[1, 2]:.4f}")


# ------------------------------------------------------------------
# 6. scipy-optional t survival fallback
# ------------------------------------------------------------------

def test_t_fallback():
    print("scipy-optional Student-t fallback:")
    import importlib
    saved = {k: sys.modules.get(k) for k in ("scipy", "scipy.stats")}
    sys.modules["scipy"] = None
    sys.modules["scipy.stats"] = None
    try:
        import model_test as mt_nsp
        importlib.reload(mt_nsp)
        df = pd.read_csv(os.path.join(HERE, "ba_rmse_13game.csv"))
        res = mt_nsp.model_test(df[["Model1", "Model2", "Model3"]].to_numpy(),
                                df["truth"].to_numpy())
        exp = 0.0029068761865103762
        check("p-value matches add-in without scipy",
              abs(res.pmatrix[0, 1] - exp) < 1e-10, f"dev={abs(res.pmatrix[0,1]-exp):.2e}")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        importlib.reload(mt)



# ------------------------------------------------------------------
# Delimiter detection
# ------------------------------------------------------------------

def test_delimiter_detection():
    """Comma .csv and semicolon .txt must parse identically (the scrapers emit ';')."""
    print("delimiter detection:")
    import tempfile
    src = os.path.join(HERE, "ba_rmse_13game.csv")
    check("comma file detected as ','", mt.sniff_sep(src) == ",")
    df_comma = mt.read_table(src)

    # Compare as strings: writing floats to text and reading them back can shift the
    # last bit (~4e-16), which would mask what is actually under test here -- the
    # delimiter handling, not float serialization.
    df_str = mt.read_table(src, dtype=str)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, newline="")
    df_str.to_csv(tmp.name, sep=";", index=False)
    tmp.close()
    try:
        check("semicolon file detected as ';'", mt.sniff_sep(tmp.name) == ";")
        df_semi = mt.read_table(tmp.name, dtype=str)
        check("semicolon parse identical to comma", df_str.equals(df_semi),
              f"{df_semi.shape} vs {df_str.shape}")
        # And the numeric parse agrees to floating-point tolerance.
        num = mt.read_table(tmp.name)
        dev = float((num[df_comma.columns] - df_comma).abs().to_numpy().max())
        check("semicolon numeric parse matches comma", dev < 1e-12, f"max dev={dev:.2e}")
    finally:
        os.unlink(tmp.name)

    # A quoted header label containing the other delimiter must not fool detection.
    tmp2 = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, newline="")
    tmp2.write('a;"b,c";d\n1;2;3\n')
    tmp2.close()
    try:
        check("quoted header field does not fool detection", mt.sniff_sep(tmp2.name) == ";")
        t = mt.read_table(tmp2.name)
        check("quoted header parsed as one column", list(t.columns) == ["a", "b,c", "d"],
              str(list(t.columns)))
    finally:
        os.unlink(tmp2.name)

def main():
    for t in (test_rmse_13game, test_tengame, test_scoring, test_block,
              test_large, test_t_fallback,
              test_delimiter_detection):
        t()
    print()
    if FAILS:
        print(f"FAILURES: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
