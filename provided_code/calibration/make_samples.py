"""Regenerate the sample calibration figures in samples/.

The samples exist so the two figure styles and the bucketing comparison can be
eyeballed without running anything, and so a change that quietly alters the plots
is visible in a diff.  They are generated, not hand-made -- rerun this script
after touching the plotting code:

    python make_samples.py            # writes samples/*.pdf and samples/*.png

Each figure uses a fixed seed, so re-running reproduces the same picture.

  demo_a_vs_b.pdf/.png   Two-model panels in the "default" style -- the look of
                         calibration_a_vs_b.pdf in the Session 4 notes: sans-serif,
                         solid red 45-degree line, blue diamonds, +/- 2 SE bars.
                         Model A is miscalibrated (shrunk toward 0.5), Model B is
                         well calibrated.
  demo_course.pdf/.png   Single series in the "course" style -- the look of
                         fig_s5_*: serif, dashed black 45-degree line, red circles.
  demo_compare.pdf/.png  The same data under four bucketing schemes side by side,
                         which is the choice `compare_bucketings` exists to inform.
  demo_margin.pdf/.png   Margin calibration (continuous outcome), equal-count bins.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calibration as cal  # noqa: E402

OUT = os.path.join(HERE, "samples")


def _save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{stem}.{ext}")
        cal.save(fig, p)
        paths.append(p)
    plt.close(fig)
    return paths


def main():
    rng = np.random.default_rng(7)
    n = 2000
    q = rng.uniform(0.02, 0.98, n)                       # true win probability
    y = (rng.uniform(size=n) < q).astype(float)
    p_good = q                                           # well calibrated
    p_bad = np.clip(0.5 + 0.6 * (q - 0.5), 0, 1)         # shrunk toward 0.5

    # 1. Two-model panels, "default" style (calibration_a_vs_b.pdf look).
    fig, axes, _ = cal.calibration_panels(
        {"Model A": p_bad, "Model B": p_good}, y,
        bins=10, method="equal_width", style="default", kind="probability")
    for ax in axes:
        ax.set_xlabel("Predicted win probability")
        ax.set_ylabel("Empirical home-win rate")
    _save(fig, "demo_a_vs_b")

    # 2. Single series, "course" style (fig_s5 look).
    cal._apply_style("course")
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    cal.calibration_plot(p_good, y, bins=5, method="equal_width", ax=ax,
                         style="course", label="SRS",
                         title="SRS win-probability calibration in NFL")
    _save(fig, "demo_course")

    # 3. Bucketing comparison on the miscalibrated model.
    fig, _, _ = cal.compare_bucketings(p_bad, y, style="course", kind="probability")
    _save(fig, "demo_compare")

    # 4. Margin calibration (continuous outcome), equal-count bins.
    pm = rng.normal(0, 5, n)
    am = pm + rng.normal(0, 8, n)
    cal._apply_style("course")
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    cal.calibration_plot(pm, am, bins=8, method="equal_count", ax=ax,
                         style="course", kind="margin", label="Model",
                         title="Margin calibration (equal-count bins)")
    _save(fig, "demo_margin")

    print(f"wrote {len(os.listdir(OUT))} files to {OUT}:")
    for f in sorted(os.listdir(OUT)):
        print(f"  {f}  ({os.path.getsize(os.path.join(OUT, f)):,} bytes)")


if __name__ == "__main__":
    main()
