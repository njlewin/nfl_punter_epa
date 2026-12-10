/**
 * Calibration plots and binned statistics for forecast evaluation, matching the
 * CBS Business Analytics add-in function BA.Binned_stats and the calibration
 * figures in the Session 4 notes.  TypeScript port of calibration.py.
 *
 * A calibration plot bins the predictions, then plots the mean prediction in each
 * bin (horizontal) against the mean realized outcome in each bin (vertical).  A
 * well-calibrated model sits on the 45-degree line; systematic drift off it is
 * miscalibration.  Each marker carries a +/- (mult x SE) error bar:
 *
 *     SE = std(actual in bin, ddof=0) / sqrt(n)
 *
 * which for a 0/1 outcome is the binomial SE sqrt(w(1-w)/n) with w the empirical
 * rate in the bin (the notes' 2*sqrt(w(1-w)/n) interval, mult = 2).  This is
 * exactly the "Stderr Actual" column of BA.Binned_stats, whose reported value
 * already includes the multiplier.
 *
 * The one real choice is the binning:
 *
 *   equal_width  bins of equal width across the prediction range ([0, 1] for
 *                probabilities).  Round, interpretable x-positions; but bins in a
 *                sparse tail hold few games and get large error bars.  The notes'
 *                default: ten equal-width bins.
 *   equal_count  quantile bins holding (as near as ties allow) equal numbers of
 *                games.  Uniform error-bar lengths and no empty bins; better when
 *                the prediction distribution is skewed or concentrated, at the
 *                cost of uneven, data-dependent x-positions.
 *
 * GRAPHICAL OUTPUT.  The Python module draws with matplotlib (PDF/PNG, as used for
 * the figures in the notes).  JavaScript has no matplotlib, so this port emits
 * standalone SVG instead -- zero dependencies, renders in any browser, and
 * converts to PDF with any SVG tool.  The numbers behind the plot (binnedStats)
 * are identical across both languages, verified against the same add-in fixture.
 *
 * Run directly with `node calibration.ts` (Node 22.18+ strips types natively).
 */

// ------------------------------------------------------------------
// Small numeric helpers
// ------------------------------------------------------------------

const mean = (a: number[]): number => a.reduce((s, v) => s + v, 0) / a.length;

/** Population (ddof=0) or sample (ddof=1) standard deviation. */
function stddev(a: number[], ddof = 0): number {
  const n = a.length;
  if (n <= ddof) return 0;
  const m = mean(a);
  let ss = 0;
  for (const v of a) ss += (v - m) * (v - m);
  return Math.sqrt(ss / (n - ddof));
}

/** Next representable double below x (numpy's nextafter(x, -inf)). */
const NA_BUF = new ArrayBuffer(8);
const NA_F64 = new Float64Array(NA_BUF);
const NA_I64 = new BigInt64Array(NA_BUF);
function nextafterDown(x: number): number {
  if (Number.isNaN(x) || x === -Infinity) return x;
  if (x === 0) return -Number.MIN_VALUE;
  NA_F64[0] = x;
  NA_I64[0] += x > 0 ? -1n : 1n;
  return NA_F64[0];
}

/**
 * Linear-interpolated quantile, matching numpy.quantile's default method so the
 * equal-count edges agree with the Python module.
 */
function quantileSorted(sorted: number[], q: number): number {
  const n = sorted.length;
  if (n === 1) return sorted[0];
  const h = (n - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, n - 1);
  return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
}

/** Python's "%g" formatting (6 significant digits, trailing zeros stripped). */
function fmtG(x: number): string {
  if (x === 0) return "0";
  if (!Number.isFinite(x)) return String(x);
  const a = Math.abs(x);
  if (a >= 1e-4 && a < 1e6) return String(Number(x.toPrecision(6)));
  const s = Number(x.toPrecision(6)).toExponential();
  // Match C/Python exponent style: at least two digits (e.g. 1e-05).
  return s.replace(/e([+-])(\d)$/, "e$10$2");
}

// ------------------------------------------------------------------
// Binning
// ------------------------------------------------------------------

export type BinMethod = "equal_width" | "equal_count";

export interface BinEdgeOptions {
  bins?: number;
  method?: BinMethod;
  lo?: number;
  hi?: number;
}

/**
 * Bin edges (length bins+1) for one of the supported schemes.
 *
 * equal_width : evenly spaced from lo to hi (defaults: [0, 1] when the data lie
 *               within it and look like probabilities, else the data min/max).
 * equal_count : quantile edges so each bin holds ~equal counts; duplicate edges
 *               from ties are collapsed (which can yield fewer than `bins` bins).
 */
export function binEdges(predicted: number[], opts: BinEdgeOptions = {}): number[] {
  const bins = opts.bins ?? 10;
  const method = opts.method ?? "equal_width";
  const p = predicted.filter((v) => !Number.isNaN(v));
  if (p.length === 0) throw new RangeError("no data to bin");
  const pmin = Math.min(...p);
  const pmax = Math.max(...p);

  if (method === "equal_width") {
    const looksLikeProb = pmin >= 0 && pmax <= 1;
    const lo = opts.lo ?? (looksLikeProb ? 0 : pmin);
    const hi = opts.hi ?? (looksLikeProb ? 1 : pmax);
    const edges: number[] = new Array(bins + 1);
    // Match numpy.linspace: endpoints exact, interior by step multiples.
    const step = (hi - lo) / bins;
    for (let i = 0; i <= bins; i++) edges[i] = lo + i * step;
    edges[bins] = hi;
    return edges;
  }

  if (method === "equal_count") {
    const sorted = [...p].sort((a, b) => a - b);
    const raw: number[] = [];
    for (let i = 0; i <= bins; i++) raw.push(quantileSorted(sorted, i / bins));
    raw[0] = nextafterDown(raw[0]); // include the minimum
    const uniq: number[] = [];
    for (const v of raw) if (uniq.length === 0 || v !== uniq[uniq.length - 1]) uniq.push(v);
    if (uniq.length < 2) {
      throw new RangeError("equal_count produced <2 distinct edges (too many ties)");
    }
    return uniq;
  }

  throw new RangeError(`unknown method ${JSON.stringify(method)} (use 'equal_width' or 'equal_count')`);
}

/** 0-based bin index; [lo, hi) bins with the top bin closed (numpy.digitize). */
function assignBin(x: number, edges: number[]): number {
  let k = 0;
  for (let i = 1; i < edges.length - 1; i++) if (edges[i] <= x) k++;
  return Math.min(Math.max(k, 0), edges.length - 2);
}

function binLabel(lo: number, hi: number, last: boolean): string {
  return last ? `[${fmtG(lo)},${fmtG(hi)}]` : `[${fmtG(lo)},${fmtG(hi)})`;
}

// ------------------------------------------------------------------
// Binned statistics (BA.Binned_stats)
// ------------------------------------------------------------------

export interface BinnedRow {
  Bin: string;
  Count: number;
  "Avg Predicted": number;
  "Avg Actual": number;
  /** Present when `stderr` is true; already multiplied by stderrMult. */
  "Stderr Actual"?: number;
  /** Present when `stdev` is true. */
  "Stdev Actual"?: number;
}

export interface BinnedStatsOptions {
  bins?: number;
  method?: BinMethod;
  /** Explicit bin edges (length B+1); overrides bins/method. */
  edges?: number[];
  /** Optional 0/1 mask; rows with 0 are dropped (as in the add-in). */
  include?: number[];
  stderr?: boolean;
  /** Multiplier folded into the Stderr Actual column (2 -> the +/- 2 SE bar). */
  stderrMult?: number;
  stdev?: boolean;
  /** 0 (add-in / notes default) or 1 for a sample SE. */
  ddof?: number;
}

/**
 * Binned statistics table, matching BA.Binned_stats.
 *
 * Columns: Bin, Count, Avg Predicted, Avg Actual, [Stderr Actual], [Stdev Actual].
 * The Stderr Actual value already includes `stderrMult` (=2 gives the +/- 2 SE
 * half-width plotted as the error bar), with SE = std(actual, ddof) / sqrt(n).
 */
export function binnedStats(
  predicted: number[],
  actual: number[],
  opts: BinnedStatsOptions = {},
): BinnedRow[] {
  const stderr = opts.stderr ?? true;
  const stderrMult = opts.stderrMult ?? 2;
  const stdev = opts.stdev ?? false;
  const ddof = opts.ddof ?? 0;

  if (predicted.length !== actual.length) {
    throw new RangeError("predicted and actual must have the same length");
  }
  const p: number[] = [];
  const a: number[] = [];
  for (let i = 0; i < predicted.length; i++) {
    if (Number.isNaN(predicted[i]) || Number.isNaN(actual[i])) continue;
    if (opts.include && !(opts.include[i] > 0)) continue;
    p.push(predicted[i]);
    a.push(actual[i]);
  }
  if (p.length === 0) throw new RangeError("no rows to bin after masking");

  const edges = opts.edges ?? binEdges(p, { bins: opts.bins ?? 10, method: opts.method ?? "equal_width" });
  const nb = edges.length - 1;
  const buckets: { p: number[]; a: number[] }[] = Array.from({ length: nb }, () => ({ p: [], a: [] }));
  for (let i = 0; i < p.length; i++) {
    const k = assignBin(p[i], edges);
    buckets[k].p.push(p[i]);
    buckets[k].a.push(a[i]);
  }

  const out: BinnedRow[] = [];
  for (let k = 0; k < nb; k++) {
    const last = k === nb - 1;
    const label = binLabel(edges[k], edges[k + 1], last);
    const n = buckets[k].p.length;
    if (n === 0) {
      const row: BinnedRow = { Bin: label, Count: 0, "Avg Predicted": NaN, "Avg Actual": NaN };
      if (stderr) row["Stderr Actual"] = NaN;
      if (stdev) row["Stdev Actual"] = NaN;
      out.push(row);
      continue;
    }
    const sd = n > ddof ? stddev(buckets[k].a, ddof) : 0;
    const row: BinnedRow = {
      Bin: label,
      Count: n,
      "Avg Predicted": mean(buckets[k].p),
      "Avg Actual": mean(buckets[k].a),
    };
    if (stderr) row["Stderr Actual"] = (stderrMult * sd) / Math.sqrt(n);
    if (stdev) row["Stdev Actual"] = sd;
    out.push(row);
  }
  return out;
}

/** Render a binned-stats table as aligned text (the console analogue of to_string). */
export function formatStats(rows: BinnedRow[], decimals = 6): string {
  const cols = ["Bin", "Count", "Avg Predicted", "Avg Actual"];
  if (rows.some((r) => r["Stderr Actual"] !== undefined)) cols.push("Stderr Actual");
  if (rows.some((r) => r["Stdev Actual"] !== undefined)) cols.push("Stdev Actual");
  const cell = (r: BinnedRow, c: string): string => {
    const v = (r as unknown as Record<string, number | string | undefined>)[c];
    if (v === undefined) return "";
    if (typeof v === "number") {
      return c === "Count" ? String(v) : Number.isNaN(v) ? "NaN" : v.toFixed(decimals);
    }
    return v;
  };
  const widths = cols.map((c) => Math.max(c.length, ...rows.map((r) => cell(r, c).length)));
  const line = (vals: string[]): string => vals.map((v, i) => v.padStart(widths[i])).join("  ");
  return [line(cols), ...rows.map((r) => line(cols.map((c) => cell(r, c))))].join("\n");
}

// ------------------------------------------------------------------
// SVG plotting
// ------------------------------------------------------------------

export type Style = "course" | "default";
export type Kind = "probability" | "margin";

interface StyleSpec {
  fontFamily: string;
  diagDash: string;
  diagColor: string;
  diagLabel: string;
  color: string;
  marker: "circle" | "diamond";
}

const STYLES: Record<Style, StyleSpec> = {
  // matches calibration_a_vs_b.pdf
  default: {
    fontFamily: "DejaVu Sans, Helvetica, Arial, sans-serif",
    diagDash: "none",
    diagColor: "red",
    diagLabel: "Perfect calibration",
    color: "#1f77b4",
    marker: "diamond",
  },
  // matches fig_s5_* / fig_s6_*
  course: {
    fontFamily: "DejaVu Serif, Liberation Serif, Times New Roman, serif",
    diagDash: "5,4",
    diagColor: "black",
    diagLabel: "45\u00b0 (perfect calibration)",
    color: "#c44e52",
    marker: "circle",
  },
};

export interface PlotOptions extends BinnedStatsOptions {
  style?: Style;
  kind?: Kind;
  label?: string;
  title?: string;
  xlabel?: string;
  ylabel?: string;
  /** Square plot area side, in px. */
  size?: number;
  legend?: boolean;
  color?: string;
}

interface Panel {
  rows: BinnedRow[];
  label: string;
  color: string;
  marker: "circle" | "diamond";
}

const esc = (s: string): string =>
  s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** Nice round tick positions covering [lo, hi]. */
function ticks(lo: number, hi: number, target = 6): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / target;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(12)));
  }
  return out;
}

function panelSvg(
  panels: Panel[],
  spec: StyleSpec,
  kind: Kind,
  size: number,
  title: string | undefined,
  xlabel: string,
  ylabel: string,
  legend: boolean,
  originX: number,
  originY: number,
): { body: string; width: number; height: number } {
  // Axis range: [0,1] for probabilities, symmetric about 0 for margins.
  let lo = 0;
  let hi = 1;
  if (kind === "margin") {
    let m = 0;
    for (const pn of panels) {
      for (const r of pn.rows) {
        if (r.Count === 0) continue;
        m = Math.max(m, Math.abs(r["Avg Predicted"]), Math.abs(r["Avg Actual"]));
      }
    }
    m = (m || 1) * 1.1;
    lo = -m;
    hi = m;
  }
  const sx = (v: number): number => originX + ((v - lo) / (hi - lo)) * size;
  const sy = (v: number): number => originY + size - ((v - lo) / (hi - lo)) * size;

  const parts: string[] = [];
  // Grid + ticks.
  const tk = ticks(lo, hi);
  for (const t of tk) {
    parts.push(
      `<line x1="${sx(t).toFixed(2)}" y1="${originY}" x2="${sx(t).toFixed(2)}" y2="${originY + size}" stroke="#d9d9d9" stroke-width="0.6"/>`,
      `<line x1="${originX}" y1="${sy(t).toFixed(2)}" x2="${originX + size}" y2="${sy(t).toFixed(2)}" stroke="#d9d9d9" stroke-width="0.6"/>`,
      `<text x="${sx(t).toFixed(2)}" y="${originY + size + 16}" text-anchor="middle" font-size="10">${esc(fmtG(t))}</text>`,
      `<text x="${originX - 6}" y="${(sy(t) + 3.5).toFixed(2)}" text-anchor="end" font-size="10">${esc(fmtG(t))}</text>`,
    );
  }
  // Frame.
  parts.push(
    `<rect x="${originX}" y="${originY}" width="${size}" height="${size}" fill="none" stroke="#333" stroke-width="1"/>`,
  );
  // 45-degree reference line.
  parts.push(
    `<line x1="${sx(lo).toFixed(2)}" y1="${sy(lo).toFixed(2)}" x2="${sx(hi).toFixed(2)}" y2="${sy(hi).toFixed(2)}" stroke="${spec.diagColor}" stroke-width="1.2"${spec.diagDash === "none" ? "" : ` stroke-dasharray="${spec.diagDash}"`}/>`,
  );
  // Series.
  for (const pn of panels) {
    for (const r of pn.rows) {
      if (r.Count === 0) continue;
      const x = sx(r["Avg Predicted"]);
      const y = sy(r["Avg Actual"]);
      const e = r["Stderr Actual"] ?? 0;
      if (e > 0) {
        const y1 = sy(r["Avg Actual"] - e);
        const y2 = sy(r["Avg Actual"] + e);
        parts.push(
          `<line x1="${x.toFixed(2)}" y1="${y1.toFixed(2)}" x2="${x.toFixed(2)}" y2="${y2.toFixed(2)}" stroke="${pn.color}" stroke-width="1.2"/>`,
          `<line x1="${(x - 3).toFixed(2)}" y1="${y1.toFixed(2)}" x2="${(x + 3).toFixed(2)}" y2="${y1.toFixed(2)}" stroke="${pn.color}" stroke-width="1.2"/>`,
          `<line x1="${(x - 3).toFixed(2)}" y1="${y2.toFixed(2)}" x2="${(x + 3).toFixed(2)}" y2="${y2.toFixed(2)}" stroke="${pn.color}" stroke-width="1.2"/>`,
        );
      }
      parts.push(
        pn.marker === "diamond"
          ? `<polygon points="${x.toFixed(2)},${(y - 4).toFixed(2)} ${(x + 4).toFixed(2)},${y.toFixed(2)} ${x.toFixed(2)},${(y + 4).toFixed(2)} ${(x - 4).toFixed(2)},${y.toFixed(2)}" fill="${pn.color}"/>`
          : `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="3.4" fill="${pn.color}"/>`,
      );
    }
  }
  // Labels.
  parts.push(
    `<text x="${originX + size / 2}" y="${originY + size + 34}" text-anchor="middle" font-size="11">${esc(xlabel)}</text>`,
    `<text x="${originX - 40}" y="${originY + size / 2}" text-anchor="middle" font-size="11" transform="rotate(-90 ${originX - 40} ${originY + size / 2})">${esc(ylabel)}</text>`,
  );
  if (title) {
    parts.push(
      `<text x="${originX + size / 2}" y="${originY - 10}" text-anchor="middle" font-size="12">${esc(title)}</text>`,
    );
  }
  // Legend.
  if (legend) {
    const entries = [{ label: spec.diagLabel, color: spec.diagColor, line: true }].concat(
      panels.filter((p) => p.label).map((p) => ({ label: p.label, color: p.color, line: false })),
    );
    let ly = originY + 14;
    for (const en of entries) {
      parts.push(
        en.line
          ? `<line x1="${originX + 10}" y1="${ly - 3}" x2="${originX + 30}" y2="${ly - 3}" stroke="${en.color}" stroke-width="1.2"${spec.diagDash === "none" ? "" : ` stroke-dasharray="${spec.diagDash}"`}/>`
          : `<circle cx="${originX + 20}" cy="${ly - 3}" r="3.4" fill="${en.color}"/>`,
        `<text x="${originX + 36}" y="${ly}" font-size="10">${esc(en.label)}</text>`,
      );
      ly += 14;
    }
  }
  return { body: parts.join("\n"), width: size, height: size };
}

function wrapSvg(inner: string, width: number, height: number, fontFamily: string): string {
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" ` +
    `viewBox="0 0 ${width} ${height}" font-family="${fontFamily}">\n` +
    `<rect width="${width}" height="${height}" fill="white"/>\n${inner}\n</svg>\n`
  );
}

/**
 * One calibration series with +/- (mult x SE) error bars, a 45-degree reference
 * line, and square axes.  Returns { svg, stats }.
 */
export function calibrationSvg(
  predicted: number[],
  actual: number[],
  opts: PlotOptions = {},
): { svg: string; stats: BinnedRow[] } {
  const style = opts.style ?? "course";
  const kind = opts.kind ?? "probability";
  const spec = STYLES[style];
  const size = opts.size ?? 300;
  const stats = binnedStats(predicted, actual, opts);
  const panels: Panel[] = [
    { rows: stats, label: opts.label ?? "Model", color: opts.color ?? spec.color, marker: spec.marker },
  ];
  const ox = 62;
  const oy = opts.title ? 34 : 16;
  const { body } = panelSvg(
    panels,
    spec,
    kind,
    size,
    opts.title,
    opts.xlabel ?? (kind === "probability" ? "Predicted P(home wins) in bin" : "Predicted margin in bin"),
    opts.ylabel ?? (kind === "probability" ? "Mean realized outcome in bin" : "Mean actual margin in bin"),
    opts.legend ?? true,
    ox,
    oy,
  );
  return { svg: wrapSvg(body, size + ox + 20, size + oy + 48, spec.fontFamily), stats };
}

/** One panel per model, side by side (like calibration_a_vs_b.pdf). */
export function calibrationPanelsSvg(
  predDict: Record<string, number[]>,
  actual: number[] | Record<string, number[]>,
  opts: PlotOptions = {},
): { svg: string; stats: Record<string, BinnedRow[]> } {
  const style = opts.style ?? "course";
  const kind = opts.kind ?? "probability";
  const spec = STYLES[style];
  const size = opts.size ?? 280;
  const names = Object.keys(predDict);
  const ox = 62;
  const oy = 34;
  const gap = 46;
  const bodies: string[] = [];
  const stats: Record<string, BinnedRow[]> = {};
  names.forEach((name, i) => {
    const a = Array.isArray(actual) ? actual : actual[name];
    const rows = binnedStats(predDict[name], a, opts);
    stats[name] = rows;
    const originX = ox + i * (size + ox + gap);
    const { body } = panelSvg(
      [{ rows, label: name, color: opts.color ?? spec.color, marker: spec.marker }],
      spec,
      kind,
      size,
      name,
      opts.xlabel ?? (kind === "probability" ? "Predicted win probability" : "Predicted margin in bin"),
      opts.ylabel ?? (kind === "probability" ? "Empirical home-win rate" : "Mean actual margin in bin"),
      opts.legend ?? true,
      originX,
      oy,
    );
    bodies.push(body);
  });
  const width = names.length * (size + ox + gap) + 20;
  return { svg: wrapSvg(bodies.join("\n"), width, size + oy + 48, spec.fontFamily), stats };
}

export type BucketOption = [BinMethod, number] | [BinMethod, number, string];

/**
 * The same data under several bucketing schemes, side by side, so the choice can
 * be made by eye.  Default samples a few equal-width and equal-count choices.
 */
export function compareBucketingsSvg(
  predicted: number[],
  actual: number[],
  options: BucketOption[] = [
    ["equal_width", 5],
    ["equal_width", 10],
    ["equal_count", 10],
    ["equal_count", 15],
  ],
  opts: PlotOptions = {},
): { svg: string; stats: Record<string, BinnedRow[]> } {
  const style = opts.style ?? "course";
  const kind = opts.kind ?? "probability";
  const spec = STYLES[style];
  const size = opts.size ?? 260;
  const ox = 62;
  const oy = 34;
  const gap = 46;
  const bodies: string[] = [];
  const stats: Record<string, BinnedRow[]> = {};
  options.forEach((opt, i) => {
    const [method, bins] = opt;
    const label = opt.length > 2 ? (opt[2] as string) : `${method}, ${bins} bins`;
    const rows = binnedStats(predicted, actual, { ...opts, bins, method });
    stats[label] = rows;
    const originX = ox + i * (size + ox + gap);
    const { body } = panelSvg(
      [{ rows, label: "", color: opts.color ?? spec.color, marker: spec.marker }],
      spec,
      kind,
      size,
      label,
      opts.xlabel ?? (kind === "probability" ? "Predicted P(home wins) in bin" : "Predicted margin in bin"),
      opts.ylabel ?? (kind === "probability" ? "Mean realized outcome in bin" : "Mean actual margin in bin"),
      false,
      originX,
      oy,
    );
    bodies.push(body);
  });
  const width = options.length * (size + ox + gap) + 20;
  return { svg: wrapSvg(bodies.join("\n"), width, size + oy + 48, spec.fontFamily), stats };
}

// ------------------------------------------------------------------
// CSV helpers
// ------------------------------------------------------------------

export interface Table {
  columns: string[];
  rows: string[][];
  num(name: string): number[];
  str(name: string): string[];
  has(name: string): boolean;
  /** The delimiter this table was parsed with (';' or ','). */
  sep: string;
}

/** Count `ch` in `line`, ignoring occurrences inside double-quoted fields. */
function countOutsideQuotes(line: string, ch: string): number {
  let n = 0;
  let inQ = false;
  let i = 0;
  while (i < line.length) {
    const c = line[i];
    if (c === '"') {
      if (inQ && line[i + 1] === '"') {
        i += 2;
        continue;
      }
      inQ = !inQ;
    } else if (c === ch && !inQ) {
      n++;
    }
    i++;
  }
  return n;
}

/**
 * Delimiter of a data file, detected from its header line.
 *
 * Returns ';' or ',' -- whichever occurs more often in the header, outside any
 * quoted field.  Counting the header rather than the data is what makes this safe
 * when a *field* contains the other character (e.g. a bin label "[0,0.1)" inside a
 * semicolon-separated file).
 */
export function sniffSep(headerLine: string): string {
  return countOutsideQuotes(headerLine, ";") > countOutsideQuotes(headerLine, ",") ? ";" : ",";
}

/**
 * Split delimited text into rows, honoring quoted fields.
 *
 * Quoting matters here: bin labels contain commas (e.g. "[0,0.1)"), so a naive
 * split would shred the golden fixture written by Python's csv module.
 * Handles RFC4180 doubled quotes ("") inside quoted fields, and CRLF endings.
 */
function splitDelimited(text: string, sep: string): string[][] {
  const rows: string[][] = [];
  let field = "";
  let row: string[] = [];
  let inQuotes = false;
  let i = 0;
  const pushField = (): void => {
    row.push(field);
    field = "";
  };
  const pushRow = (): void => {
    pushField();
    if (row.length > 1 || row[0] !== "") rows.push(row);
    row = [];
  };
  while (i < text.length) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i++;
        continue;
      }
      field += ch;
      i++;
      continue;
    }
    if (ch === '"') {
      inQuotes = true;
      i++;
      continue;
    }
    if (ch === sep) {
      pushField();
      i++;
      continue;
    }
    if (ch === "\r") {
      i++;
      continue;
    }
    if (ch === "\n") {
      pushRow();
      i++;
      continue;
    }
    field += ch;
    i++;
  }
  if (field.length > 0 || row.length > 0) pushRow();
  return rows;
}

/**
 * Parse delimited text.  The delimiter is auto-detected (comma or semicolon)
 * unless `sep` is given explicitly.  Quoted fields are honored.
 */
export function parseCsv(text: string, sep?: string): Table {
  const delim = sep ?? sniffSep(text.split(/\r?\n/)[0] ?? "");
  const all = splitDelimited(text, delim);
  if (all.length === 0) throw new RangeError("empty CSV");
  const columns = all[0].map((s) => s.trim());
  const rows = all.slice(1);
  const idx = (name: string): number => {
    const k = columns.indexOf(name);
    if (k < 0) throw new RangeError(`no column ${JSON.stringify(name)}`);
    return k;
  };
  return {
    columns,
    rows,
    sep: delim,
    has: (name: string): boolean => columns.includes(name),
    num(name: string): number[] {
      const k = idx(name);
      return rows.map((r) => (r[k] === undefined || r[k].trim() === "" ? NaN : Number(r[k])));
    },
    str(name: string): string[] {
      const k = idx(name);
      return rows.map((r) => r[k] ?? "");
    },
  };
}

/** Quote a CSV field if it contains a comma, quote, or newline. */
function csvField(v: string): string {
  return /[",\n\r]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
}

/** Rows of a binned-stats table as CSV text (bin labels quoted, as Python writes them). */
export function statsToCsv(rows: BinnedRow[]): string {
  const cols = ["Bin", "Count", "Avg Predicted", "Avg Actual"];
  if (rows.some((r) => r["Stderr Actual"] !== undefined)) cols.push("Stderr Actual");
  if (rows.some((r) => r["Stdev Actual"] !== undefined)) cols.push("Stdev Actual");
  const body = rows.map((r) =>
    cols
      .map((c) => {
        const v = (r as unknown as Record<string, number | string | undefined>)[c];
        return v === undefined ? "" : csvField(String(v));
      })
      .join(","),
  );
  return [cols.map(csvField).join(","), ...body].join("\n") + "\n";
}
