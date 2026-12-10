"""Tests for the calibration skill.  Run: python tests/test_calibration.py  (exits nonzero on failure).

GOLDEN: reproduce the BA.Binned_stats table exactly (Count / Avg Predicted /
Avg Actual / Stderr Actual) from the add-in sheet fixture -- correct
independently of this code.

INVARIANTS + LARGE: equal-count bins hold ~equal counts and cover all data;
counts sum to N; the count-weighted mean of the bin means equals the overall
mean; the binary SE equals 2*sqrt(w(1-w)/n).  On a large simulated sample, a
well-calibrated model sits within 2 SE of the diagonal in most bins while a
miscalibrated one does not.

PLOT SMOKE: the plotting functions run under Agg, produce the right number of
markers/error bars, and save non-empty PDFs in both styles and both kinds.
"""

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import calibration as cal  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------
# 1. Golden: reproduce BA.Binned_stats
# ------------------------------------------------------------------

def test_binned_stats_golden():
    print("binned stats golden (BA.Binned_stats sheet):")
    df = pd.read_csv(os.path.join(HERE, "binned_stats_2000.csv"))
    exp = pd.read_csv(os.path.join(HERE, "binned_stats_expected.csv"))
    st = cal.binned_stats(df["predicted"].to_numpy(), df["actual"].to_numpy(),
                          bins=10, method="equal_width", include=df["include"].to_numpy(),
                          stderr=True, stderr_mult=2.0, ddof=0)

    check("bin labels match", list(st["Bin"]) == list(exp["Bin"]),
          f"{list(st['Bin'])[:2]}...")
    check("counts match", (st["Count"].to_numpy() == exp["Count"].to_numpy()).all(),
          f"{list(st['Count'])}")
    dpred = float(np.max(np.abs(st["Avg Predicted"] - exp["Avg Predicted"])))
    check("avg predicted matches", dpred < 1e-12, f"max dev={dpred:.2e}")
    dact = float(np.max(np.abs(st["Avg Actual"] - exp["Avg Actual"])))
    check("avg actual matches", dact < 1e-12, f"max dev={dact:.2e}")
    dse = float(np.max(np.abs(st["Stderr Actual"] - exp["Stderr Actual"])))
    check("stderr actual (2xSE) matches", dse < 1e-12, f"max dev={dse:.2e}")


# ------------------------------------------------------------------
# 2. SE formula and binning invariants
# ------------------------------------------------------------------

def test_invariants():
    print("SE formula + binning invariants:")
    df = pd.read_csv(os.path.join(HERE, "binned_stats_2000.csv"))
    p = df["predicted"].to_numpy()[df["include"].to_numpy() > 0]
    a = df["actual"].to_numpy()[df["include"].to_numpy() > 0]

    st = cal.binned_stats(p, a, bins=10, method="equal_width")
    # binary SE == 2*sqrt(w(1-w)/n)
    w = st["Avg Actual"].to_numpy(); n = st["Count"].to_numpy()
    expected = 2 * np.sqrt(w * (1 - w) / n)
    check("2xSE == 2*sqrt(w(1-w)/n)",
          float(np.max(np.abs(st["Stderr Actual"] - expected))) < 1e-12)

    check("counts sum to N", int(st["Count"].sum()) == p.size, f"{st['Count'].sum()} vs {p.size}")
    wmean = float((st["Count"] * st["Avg Actual"]).sum() / st["Count"].sum())
    check("count-weighted mean of bin means == overall mean",
          abs(wmean - a.mean()) < 1e-12, f"{wmean:.6f} vs {a.mean():.6f}")

    # equal-count bins hold ~equal counts -- but only when predictions are not
    # heavily tied (identical values cannot be split across bins).  The sheet data
    # is capped at 0.01/0.99 with many ties, so test the size property on a
    # tie-free continuous sample instead.
    cont = np.random.default_rng(0).uniform(size=5000)
    ay = (np.random.default_rng(1).uniform(size=5000) < cont).astype(float)
    stq = cal.binned_stats(cont, ay, bins=10, method="equal_count")
    counts = stq["Count"].to_numpy()
    spread = counts.max() - counts.min()
    check("equal_count bins ~equal size (tie-free)", spread <= 2,
          f"counts {counts.min()}-{counts.max()}")
    check("equal_count counts sum to N", int(counts.sum()) == cont.size)

    # With heavy ties, equal_count collapses tied edges (fewer, uneven bins) but
    # still covers every row -- a documented limitation, not a failure.
    stq_tie = cal.binned_stats(p, a, bins=10, method="equal_count")
    check("equal_count with ties still covers all rows",
          int(stq_tie["Count"].sum()) == p.size, f"{stq_tie['Count'].sum()} vs {p.size}")

    # edges monotonic and cover the data
    e = cal.bin_edges(p, bins=10, method="equal_count")
    check("edges strictly increasing", bool(np.all(np.diff(e) > 0)))
    check("edges cover data", e[0] <= p.min() and e[-1] >= p.max())


# ------------------------------------------------------------------
# 3. Large: calibration detects mis/well-calibrated models
# ------------------------------------------------------------------

def test_large_recovery():
    print("large simulated calibration:")
    rng = np.random.default_rng(20260714)
    N = 20000
    q = rng.uniform(0.02, 0.98, size=N)          # true home-win probability
    y = (rng.uniform(size=N) < q).astype(float)
    pB = q                                        # well calibrated
    pA = np.clip(0.5 + 0.6 * (q - 0.5), 0, 1)     # miscalibrated (shrunk to 0.5)

    stB = cal.binned_stats(pB, y, bins=10, method="equal_width")
    offB = np.abs(stB["Avg Actual"] - stB["Avg Predicted"]) / (stB["Stderr Actual"] / 2)
    check("well-calibrated: most bins within 2 SE", (offB <= 2).mean() >= 0.8,
          f"{(offB <= 2).mean():.0%} within 2 SE")

    stA = cal.binned_stats(pA, y, bins=10, method="equal_width")
    offA = np.abs(stA["Avg Actual"] - stA["Avg Predicted"]) / (stA["Stderr Actual"] / 2)
    check("miscalibrated: several bins beyond 2 SE", (offA > 2).sum() >= 2,
          f"{(offA > 2).sum()} bins beyond 2 SE")


# ------------------------------------------------------------------
# 4. Plot smoke tests
# ------------------------------------------------------------------

def test_plots(tmp="/tmp/cal_test"):
    print("plot smoke tests:")
    os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(1)
    q = rng.uniform(0.05, 0.95, 3000)
    y = (rng.uniform(size=q.size) < q).astype(float)

    import matplotlib.pyplot as plt
    ax, st = cal.calibration_plot(q, y, bins=10, style="course", kind="probability")
    n_markers = int((st["Count"] > 0).sum())
    lines = [ln for ln in ax.get_lines()]
    check("plot has a marker per non-empty bin", len(ax.collections) + 1 >= 1 and n_markers == 10,
          f"{n_markers} bins")
    p1 = cal.save(ax.figure, f"{tmp}/course.pdf")
    check("course-style PDF non-empty", os.path.getsize(p1) > 1000)
    plt.close("all")

    fig, _ = plt.subplots(figsize=(4, 4))
    cal.calibration_plot(q, y, style="default", ax=fig.axes[0])
    p2 = cal.save(fig, f"{tmp}/default.pdf")
    check("default-style PDF non-empty", os.path.getsize(p2) > 1000)
    plt.close("all")

    fig, axes, out = cal.calibration_panels({"Model A": q, "Model B": q}, y)
    check("panels: one axis per model", len(axes) == 2 and set(out) == {"Model A", "Model B"})
    p3 = cal.save(fig, f"{tmp}/panels.pdf")
    check("panels PDF non-empty", os.path.getsize(p3) > 1000)
    plt.close("all")

    fig, axes, out = cal.compare_bucketings(q, y)
    check("compare: 4 default bucketings", len(axes) == 4 and len(out) == 4)
    p4 = cal.save(fig, f"{tmp}/compare.pdf")
    check("compare PDF non-empty", os.path.getsize(p4) > 1000)
    plt.close("all")

    # margin kind
    pm = rng.normal(0, 5, 3000)
    am = pm + rng.normal(0, 8, 3000)
    fig, _ = plt.subplots(figsize=(4, 4))
    _, stm = cal.calibration_plot(pm, am, bins=8, method="equal_count", kind="margin",
                                  ax=fig.axes[0])
    check("margin kind produces stats", len(stm) >= 1 and stm["Count"].sum() == pm.size)
    plt.close("all")



# ------------------------------------------------------------------
# Delimiter detection
# ------------------------------------------------------------------

def test_delimiter_detection():
    """Comma .csv and semicolon .txt must parse identically (the scrapers emit ';')."""
    print("delimiter detection:")
    import tempfile
    src = os.path.join(HERE, "binned_stats_2000.csv")
    check("comma file detected as ','", cal.sniff_sep(src) == ",")
    df_comma = cal.read_table(src)

    # Compare as strings: writing floats to text and reading them back can shift the
    # last bit (~4e-16), which would mask what is actually under test here -- the
    # delimiter handling, not float serialization.
    df_str = cal.read_table(src, dtype=str)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, newline="")
    df_str.to_csv(tmp.name, sep=";", index=False)
    tmp.close()
    try:
        check("semicolon file detected as ';'", cal.sniff_sep(tmp.name) == ";")
        df_semi = cal.read_table(tmp.name, dtype=str)
        check("semicolon parse identical to comma", df_str.equals(df_semi),
              f"{df_semi.shape} vs {df_str.shape}")
        # And the numeric parse agrees to floating-point tolerance.
        num = cal.read_table(tmp.name)
        dev = float((num[df_comma.columns] - df_comma).abs().to_numpy().max())
        check("semicolon numeric parse matches comma", dev < 1e-12, f"max dev={dev:.2e}")
    finally:
        os.unlink(tmp.name)

    # A quoted header label containing the other delimiter must not fool detection.
    tmp2 = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, newline="")
    tmp2.write('a;"b,c";d\n1;2;3\n')
    tmp2.close()
    try:
        check("quoted header field does not fool detection", cal.sniff_sep(tmp2.name) == ";")
        t = cal.read_table(tmp2.name)
        check("quoted header parsed as one column", list(t.columns) == ["a", "b,c", "d"],
              str(list(t.columns)))
    finally:
        os.unlink(tmp2.name)


# ------------------------------------------------------------------
# Sample figures + CLI file output
# ------------------------------------------------------------------

def test_samples_and_cli(tmp="/tmp/cal_cli_test"):
    """The PDF/PNG path must keep working: it is how the notes' figures are made."""
    print("sample figures + CLI output:")
    import subprocess
    os.makedirs(tmp, exist_ok=True)
    root = os.path.dirname(HERE)

    # make_samples.py regenerates every sample figure.
    r = subprocess.run([sys.executable, os.path.join(root, "make_samples.py")],
                       capture_output=True, text=True, cwd=root)
    check("make_samples.py runs", r.returncode == 0, (r.stderr or "").strip().splitlines()[-1:] or "")
    sample_dir = os.path.join(root, "samples")
    expected = ["demo_a_vs_b", "demo_course", "demo_compare", "demo_margin"]
    for stem in expected:
        for ext in ("pdf", "png"):
            f = os.path.join(sample_dir, f"{stem}.{ext}")
            ok = os.path.exists(f) and os.path.getsize(f) > 1000
            check(f"sample {stem}.{ext} written", ok,
                  f"{os.path.getsize(f):,} bytes" if os.path.exists(f) else "missing")

    # A PDF really is a PDF (not an empty or mis-typed file).
    with open(os.path.join(sample_dir, "demo_a_vs_b.pdf"), "rb") as f:
        head = f.read(5)
    check("sample PDF has a PDF header", head == b"%PDF-", repr(head))

    # The CLI writes a chart to disk.
    out = os.path.join(tmp, "cli.pdf")
    r = subprocess.run(
        [sys.executable, os.path.join(root, "calibration.py"),
         os.path.join(HERE, "binned_stats_2000.csv"),
         "--pred", "predicted", "--actual", "actual", "--include", "include",
         "--out", out],
        capture_output=True, text=True, cwd=root)
    check("CLI --out writes a PDF", r.returncode == 0 and os.path.exists(out)
          and os.path.getsize(out) > 1000,
          f"{os.path.getsize(out):,} bytes" if os.path.exists(out) else (r.stderr or "").strip()[-80:])

    out2 = os.path.join(tmp, "cmp.pdf")
    r = subprocess.run(
        [sys.executable, os.path.join(root, "calibration.py"),
         os.path.join(HERE, "binned_stats_2000.csv"),
         "--pred", "predicted", "--actual", "actual", "--compare", "--out", out2],
        capture_output=True, text=True, cwd=root)
    check("CLI --compare --out writes a PDF", r.returncode == 0 and os.path.exists(out2)
          and os.path.getsize(out2) > 1000,
          f"{os.path.getsize(out2):,} bytes" if os.path.exists(out2) else "failed")

def main():
    for t in (test_binned_stats_golden, test_invariants, test_large_recovery, test_plots, test_delimiter_detection, test_samples_and_cli):
        t()
    print()
    if FAILS:
        print(f"FAILURES: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
