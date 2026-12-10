"""
Calibration plots and binned statistics for forecast evaluation, matching the CBS
Business Analytics add-in function BA.Binned_stats and the calibration figures in
the Session 4 notes.

A calibration plot bins the predictions, then plots the mean prediction in each
bin (horizontal) against the mean realized outcome in each bin (vertical).  A
well-calibrated model sits on the 45-degree line; systematic drift off it is
miscalibration.  Each marker carries a +/- (mult x SE) error bar:

    SE = std(actual in bin, ddof=0) / sqrt(n)

which for a 0/1 outcome is the binomial SE sqrt(w(1-w)/n) with w the empirical
rate in the bin (the notes' 2*sqrt(w(1-w)/n) interval, mult = 2).  This is exactly
the "Stderr Actual" column of BA.Binned_stats, whose reported value already
includes the multiplier.

The one real choice is the binning.  Two schemes are offered, plus explicit edges:

  equal_width  bins of equal width across the prediction range ([0, 1] for
               probabilities).  Round, interpretable x-positions; but bins in a
               sparse tail hold few games and get large error bars.  The notes'
               default: ten equal-width bins.
  equal_count  quantile bins holding (as near as ties allow) equal numbers of
               games.  Uniform error-bar lengths and no empty bins; better when
               the prediction distribution is skewed or concentrated, at the cost
               of uneven, data-dependent x-positions.

`compare_bucketings` draws several schemes side by side so the choice can be made
by eye.

Usage:
    import calibration as cal

    stats = cal.binned_stats(pred, actual, bins=10, method="equal_width")
    fig, ax, stats = cal.calibration_plot(pred, actual, bins=10)
    cal.compare_bucketings(pred, actual,
        options=[("equal_width", 10), ("equal_count", 10), ("equal_count", 15)])
    cal.calibration_panels({"Model A": predA, "Model B": predB}, actual)  # A|B panels

Requires: numpy, pandas.  matplotlib is needed only for the plotting functions,
not for binned_stats.
"""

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
    """pandas.read_csv with the delimiter auto-detected (comma or semicolon)."""
    return pd.read_csv(path, sep=sniff_sep(path), **kwargs)

# ------------------------------------------------------------------
# Binning
# ------------------------------------------------------------------

def bin_edges(predicted, bins=10, method="equal_width", lo=None, hi=None):
    """Return bin edges (length bins+1) for one of the supported schemes.

    equal_width : evenly spaced from lo to hi (defaults: data min/max, or [0, 1]
                  if the data lie within it and look like probabilities).
    equal_count : quantile edges so each bin holds ~equal counts; duplicate edges
                  from ties are collapsed (which can yield fewer than `bins` bins).
    """
    p = np.asarray(predicted, dtype=float)
    p = p[~np.isnan(p)]
    if method == "equal_width":
        if lo is None:
            lo = 0.0 if p.min() >= 0.0 and p.max() <= 1.0 else float(p.min())
        if hi is None:
            hi = 1.0 if p.min() >= 0.0 and p.max() <= 1.0 else float(p.max())
        return np.linspace(lo, hi, bins + 1)
    if method == "equal_count":
        qs = np.linspace(0.0, 1.0, bins + 1)
        edges = np.quantile(p, qs)
        edges[0] = np.nextafter(edges[0], -np.inf)   # include the minimum
        edges = np.unique(edges)                      # collapse tied quantiles
        if edges.size < 2:
            raise ValueError("equal_count produced <2 distinct edges (too many ties)")
        return edges
    raise ValueError(f"unknown method {method!r} (use 'equal_width' or 'equal_count')")


def _assign_bins(p, edges):
    """0-based bin index per value; [lo, hi) bins with the top bin closed."""
    idx = np.digitize(p, edges[1:-1], right=False)
    return np.clip(idx, 0, len(edges) - 2)


def _bin_label(lo, hi, last):
    def fmt(x):
        return f"{x:g}"
    return f"[{fmt(lo)},{fmt(hi)}]" if last else f"[{fmt(lo)},{fmt(hi)})"


# ------------------------------------------------------------------
# Binned statistics (BA.Binned_stats)
# ------------------------------------------------------------------

def binned_stats(predicted, actual, bins=10, method="equal_width", edges=None,
                 include=None, stderr=True, stderr_mult=2.0, stdev=False, ddof=0):
    """Binned statistics table, matching BA.Binned_stats.

    Columns: Bin, Count, Avg Predicted, Avg Actual, [Stderr Actual], [Stdev Actual].
    The Stderr Actual value already includes `stderr_mult` (=2 gives the +/- 2 SE
    half-width plotted as the error bar), with SE = std(actual, ddof) / sqrt(n).

    Parameters
    ----------
    predicted, actual : equal-length arrays.
    bins, method      : passed to bin_edges when `edges` is not given.
    edges             : explicit bin edges (length B+1); overrides bins/method.
    include           : optional 0/1 mask; rows with 0 are dropped (as in the add-in).
    stderr, stdev     : include the Stderr Actual / Stdev Actual columns.
    stderr_mult       : multiplier folded into the Stderr Actual column.
    ddof              : 0 (add-in / notes default) or 1 for a sample SE.
    """
    p = np.asarray(predicted, dtype=float)
    a = np.asarray(actual, dtype=float)
    if p.shape != a.shape:
        raise ValueError("predicted and actual must have the same length")
    mask = ~(np.isnan(p) | np.isnan(a))
    if include is not None:
        mask &= np.asarray(include, dtype=float) > 0
    p, a = p[mask], a[mask]
    if p.size == 0:
        raise ValueError("no rows to bin after masking")

    if edges is None:
        edges = bin_edges(p, bins=bins, method=method)
    edges = np.asarray(edges, dtype=float)
    b = _assign_bins(p, edges)
    nb = len(edges) - 1

    recs = []
    for k in range(nb):
        sel = b == k
        n = int(sel.sum())
        last = k == nb - 1
        lab = _bin_label(edges[k], edges[k + 1], last)
        if n == 0:
            rec = {"Bin": lab, "Count": 0, "Avg Predicted": np.nan, "Avg Actual": np.nan}
            if stderr:
                rec["Stderr Actual"] = np.nan
            if stdev:
                rec["Stdev Actual"] = np.nan
        else:
            av_p = float(p[sel].mean())
            av_a = float(a[sel].mean())
            sd = float(a[sel].std(ddof=ddof)) if n > ddof else 0.0
            rec = {"Bin": lab, "Count": n, "Avg Predicted": av_p, "Avg Actual": av_a}
            if stderr:
                rec["Stderr Actual"] = stderr_mult * sd / np.sqrt(n)
            if stdev:
                rec["Stdev Actual"] = sd
        recs.append(rec)
    return pd.DataFrame.from_records(recs)


# ------------------------------------------------------------------
# Plotting
# ------------------------------------------------------------------

_STYLES = {
    # matches calibration_a_vs_b.pdf
    "default": dict(family="sans-serif", diag_style="-", diag_color="red",
                    diag_label="Perfect calibration", grid=True,
                    color="#1f77b4", marker="D"),
    # matches fig_s5_* / fig_s6_*
    "course": dict(family="serif", diag_style="--", diag_color="black",
                   diag_label="45\u00b0 (perfect calibration)", grid=True,
                   color="#c44e52", marker="o"),
}


def _apply_style(style):
    import matplotlib.pyplot as plt
    s = _STYLES[style]
    plt.rcParams["font.family"] = s["family"]
    return s


def calibration_plot(predicted, actual, bins=10, method="equal_width", edges=None,
                     include=None, ax=None, style="course", kind="probability",
                     label="Model", color=None, marker=None, stderr_mult=2.0,
                     ddof=0, diagonal=True, square=True, grid=True,
                     title=None, xlabel=None, ylabel=None, legend=True):
    """Draw one calibration series with +/- (mult x SE) error bars.

    kind : "probability" (axes forced to [0, 1]) or "margin" (axes from the data,
           symmetric about 0).  Returns (ax, stats DataFrame).
    """
    import matplotlib.pyplot as plt
    s = _apply_style(style)
    color = color or s["color"]
    marker = marker or s["marker"]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))

    stats = binned_stats(predicted, actual, bins=bins, method=method, edges=edges,
                         include=include, stderr=True, stderr_mult=stderr_mult, ddof=ddof)
    ok = stats["Count"] > 0
    x = stats.loc[ok, "Avg Predicted"].to_numpy()
    y = stats.loc[ok, "Avg Actual"].to_numpy()
    yerr = stats.loc[ok, "Stderr Actual"].to_numpy()

    # Diagonal reference over the plotted range.
    if kind == "probability":
        lo, hi = 0.0, 1.0
    else:
        allv = np.concatenate([x, y])
        m = float(np.nanmax(np.abs(allv))) * 1.1
        lo, hi = -m, m
    if diagonal:
        ax.plot([lo, hi], [lo, hi], linestyle=s["diag_style"], color=s["diag_color"],
                linewidth=1.2, label=s["diag_label"], zorder=1)

    ax.errorbar(x, y, yerr=yerr, fmt=marker, color=color, ecolor=color,
                elinewidth=1.2, capsize=3, markersize=6, label=label, zorder=3,
                linestyle="none")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if square:
        ax.set_aspect("equal", adjustable="box")
    if grid and s["grid"]:
        ax.grid(True, color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)
    ax.set_xlabel(xlabel if xlabel is not None else
                  ("Predicted P(home wins) in bin" if kind == "probability"
                   else "Predicted margin in bin"))
    ax.set_ylabel(ylabel if ylabel is not None else
                  ("Mean realized outcome in bin" if kind == "probability"
                   else "Mean actual margin in bin"))
    if title:
        ax.set_title(title)
    if legend:
        ax.legend(loc="upper left", frameon=True, fontsize=9)
    return ax, stats


def calibration_panels(pred_dict, actual, bins=10, method="equal_width",
                       style="course", kind="probability", stderr_mult=2.0,
                       ddof=0, titles=None, suptitle=None, figsize=None):
    """One panel per model (like calibration_a_vs_b.pdf).

    pred_dict : {name: predicted_array}.  `actual` may be one array (shared) or a
    dict keyed the same way.  Returns (fig, axes, {name: stats}).
    """
    import matplotlib.pyplot as plt
    _apply_style(style)
    names = list(pred_dict)
    n = len(names)
    figsize = figsize or (4.2 * n, 4.4)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
    axes = axes[0]
    out = {}
    for ax, name in zip(axes, names):
        a = actual[name] if isinstance(actual, dict) else actual
        _, st = calibration_plot(pred_dict[name], a, bins=bins, method=method, ax=ax,
                                 style=style, kind=kind, label=name,
                                 stderr_mult=stderr_mult, ddof=ddof,
                                 title=(titles or {}).get(name, name))
        out[name] = st
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes, out


def compare_bucketings(predicted, actual, options=None, style="course",
                       kind="probability", stderr_mult=2.0, ddof=0, figsize=None):
    """Draw the same data under several bucketing schemes for side-by-side choice.

    options : list of (method, bins) or (method, bins, label).  Default samples a
    few equal-width and equal-count choices.  Returns (fig, axes, {label: stats}).
    """
    import matplotlib.pyplot as plt
    _apply_style(style)
    if options is None:
        options = [("equal_width", 5), ("equal_width", 10),
                   ("equal_count", 10), ("equal_count", 15)]
    n = len(options)
    figsize = figsize or (3.8 * n, 4.2)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
    axes = axes[0]
    out = {}
    for ax, opt in zip(axes, options):
        method, bins = opt[0], opt[1]
        lab = opt[2] if len(opt) > 2 else f"{method}, {bins} bins"
        _, st = calibration_plot(predicted, actual, bins=bins, method=method, ax=ax,
                                 style=style, kind=kind, label="", legend=False,
                                 stderr_mult=stderr_mult, ddof=ddof, title=lab)
        out[lab] = st
    fig.tight_layout()
    return fig, axes, out


def save(fig, path):
    """Save a figure (PDF/PNG inferred from the extension)."""
    fig.savefig(path, bbox_inches="tight")
    return path


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def _main():
    import argparse
    ap = argparse.ArgumentParser(description="Calibration plot + binned stats (BA.Binned_stats).")
    ap.add_argument("csv", help="input CSV")
    ap.add_argument("--pred", required=True, help="predicted column")
    ap.add_argument("--actual", required=True, help="actual/outcome column")
    ap.add_argument("--include", default=None, help="optional 0/1 include column")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--method", choices=["equal_width", "equal_count"], default="equal_width")
    ap.add_argument("--kind", choices=["probability", "margin"], default="probability")
    ap.add_argument("--style", choices=["course", "default"], default="course")
    ap.add_argument("--mult", type=float, default=2.0, help="std-error multiplier")
    ap.add_argument("--compare", action="store_true", help="draw several bucketings side by side")
    ap.add_argument("--out", default=None, help="save figure to this path (PDF/PNG)")
    ap.add_argument("--stats-out", default=None, help="write the binned-stats table to CSV")
    args = ap.parse_args()

    df = read_table(args.csv)
    pred = df[args.pred].to_numpy()
    actual = df[args.actual].to_numpy()
    include = df[args.include].to_numpy() if args.include else None

    stats = binned_stats(pred, actual, bins=args.bins, method=args.method,
                         include=include, stderr_mult=args.mult)
    print(stats.to_string(index=False))
    if args.stats_out:
        stats.to_csv(args.stats_out, index=False)
        print(f"\nwrote {args.stats_out}")

    if args.out:
        if args.compare:
            fig, _, _ = compare_bucketings(pred, actual, style=args.style, kind=args.kind,
                                           stderr_mult=args.mult)
        else:
            import matplotlib.pyplot as plt
            _apply_style(args.style)
            fig, _ = plt.subplots(figsize=(4.4, 4.4))
            calibration_plot(pred, actual, bins=args.bins, method=args.method, ax=fig.axes[0],
                             style=args.style, kind=args.kind, stderr_mult=args.mult)
        save(fig, args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    _main()
