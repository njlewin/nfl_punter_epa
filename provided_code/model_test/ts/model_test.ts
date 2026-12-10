/**
 * Model comparison for probability / point forecasts, matching the CBS Business
 * Analytics add-in functions BA.RMSE, BA.Model_test, BA.Model_score, and
 * BA.Model_score_test.  TypeScript port of model_test.py.
 *
 * The question these answer: given two or more forecasting models scored on the
 * same games, which is better, and is the difference statistically significant?
 * Comparing RMSE (or accuracy, or R^2) alone does not settle significance; the
 * right tool is a PAIRED test on the game-level differences in loss between two
 * models (Diebold & Mariano 1995).
 *
 * Paired test (the engine behind every matrix here).  For each game i, form the
 * loss difference d_i = loss_i(model A) - loss_i(model B) and test whether its
 * mean is zero:
 *
 *     dbar = mean(d),   s_d = sample sd of d (ddof=1),   SE = s_d / sqrt(N)
 *     z    = dbar / SE = dbar * sqrt(N) / s_d
 *     p    = 1 - F_{t, N-1}(z)          (one-sided, alternative E[d] > 0)
 *
 * Under the null the d_i have mean zero; if model B has the smaller loss the d_i
 * have positive mean, so a small p is evidence that B is better.  The reference
 * distribution is Student-t with N-1 df.
 *
 * For point forecasts the per-game loss is the squared error (this is the Brier
 * score for a 0/1 outcome); BA.RMSE / BA.Model_test use it.  For categorical
 * probability forecasts the per-game loss is a proper scoring rule -- the Brier
 * (quadratic) score or the log loss; BA.Model_score / BA.Model_score_test use those.
 *
 * The comparison matrix.  For M models the result is an M x M matrix whose (i, j)
 * cell is the one-sided p-value for the claim "model j is significantly better
 * than model i" (better = smaller loss = lower RMSE).  Reading rule: find the model
 * with the lowest RMSE / average score, read DOWN its column, and any cell below
 * your significance threshold marks a model it significantly beats.  By
 * construction P[i][j] + P[j][i] = 1, and P[i][j] < 0.5 exactly when model j has
 * the lower RMSE.
 *
 * Zero runtime dependencies: the Student-t CDF is computed from a self-contained
 * incomplete-beta / Lanczos log-gamma implementation (matching scipy to ~1e-15).
 * Run directly with `node model_test.ts` (Node 22.18+ strips types natively).
 */

// ------------------------------------------------------------------
// Student-t survival function (self-contained; no scipy equivalent in JS)
// ------------------------------------------------------------------

/** Lanczos coefficients (g = 7, n = 9). */
const LANCZOS_G = 7;
const LANCZOS_C = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Natural log of the gamma function, via the Lanczos approximation. */
export function lgamma(x: number): number {
  if (x < 0.5) {
    // Reflection: lgamma(x) = log(pi / sin(pi x)) - lgamma(1 - x)
    return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  }
  const z = x - 1;
  let a = LANCZOS_C[0];
  const t = z + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_C[i] / (z + i);
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Continued fraction for the incomplete beta function (Lentz's method). */
function betacf(a: number, b: number, x: number, itmax = 300, eps = 3e-16): number {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-300) d = 1e-300;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= itmax; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const de = d * c;
    h *= de;
    if (Math.abs(de - 1) < eps) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b). */
export function betainc(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const lbeta = lgamma(a) + lgamma(b) - lgamma(a + b);
  const front = Math.exp(Math.log(x) * a + Math.log1p(-x) * b - lbeta);
  if (x < (a + 1) / (a + b + 2)) return (front * betacf(a, b, x)) / a;
  return 1 - (front * betacf(b, a, 1 - x)) / b;
}

/** Student-t CDF: P(T_df <= z). */
export function tCdf(z: number, df: number): number {
  const xb = df / (df + z * z);
  const ib = betainc(df / 2, 0.5, xb);
  return z > 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

/** Student-t survival function: P(T_df > z). */
export function tSf(z: number, df: number): number {
  return 1 - tCdf(z, df);
}

// ------------------------------------------------------------------
// Core paired test
// ------------------------------------------------------------------

export interface PairedTest {
  z: number;
  /** One-sided p that model B (lossB) is better (smaller loss) than model A. */
  p: number;
  /** Mean of d = lossA - lossB. */
  dbar: number;
  /** Sample sd of d (ddof = 1). */
  sd: number;
}

/**
 * One-sided paired t-test on per-game loss differences d = lossA - lossB.
 * p = P(T_{N-1} > z) is the one-sided p-value for the claim that model B is
 * better (smaller loss) than model A.
 */
export function pairedLossTest(lossA: number[], lossB: number[]): PairedTest {
  if (lossA.length !== lossB.length) {
    throw new RangeError("paired test needs equal-length loss vectors");
  }
  const n = lossA.length;
  if (n < 2) throw new RangeError("need at least 2 paired observations");
  const d = lossA.map((v, i) => v - lossB[i]);
  const dbar = d.reduce((s, v) => s + v, 0) / n;
  let ss = 0;
  for (const v of d) ss += (v - dbar) * (v - dbar);
  const sd = Math.sqrt(ss / (n - 1));
  if (sd === 0) {
    // Identical losses game by game: no evidence either way.
    return { z: 0, p: 0.5, dbar, sd: 0 };
  }
  const z = (dbar * Math.sqrt(n)) / sd;
  return { z, p: tSf(z, n - 1), dbar, sd };
}

/**
 * Build the M x M p-value matrix from per-game loss vectors.
 * P[i][j] = one-sided p that model j is better (smaller mean loss) than model i.
 * The diagonal is NaN.  P[i][j] + P[j][i] === 1 by construction.
 */
function pmatrixFromLosses(lossCols: number[][]): number[][] {
  const m = lossCols.length;
  const P: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(NaN));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      P[i][j] = pairedLossTest(lossCols[i], lossCols[j]).p;
    }
  }
  return P;
}

// ------------------------------------------------------------------
// Result container
// ------------------------------------------------------------------

export type Method = "squared_error" | "brier" | "log";

/**
 * Comparison of M models: top-row metric plus the p-value matrix.
 *
 * Note: fields are declared and assigned explicitly rather than using TypeScript
 * parameter properties, because Node's strip-only type stripping supports only
 * erasable syntax (parameter properties, enums, and namespaces require codegen).
 */
export class ModelTestResult {
  names: string[];
  /** RMSE (point forecasts) or average score (categorical). */
  metric: number[];
  /** "RMSE" or "Avg score". */
  metricLabel: string;
  /** (M, M), NaN diagonal. */
  pmatrix: number[][];
  n: number;
  method: Method;

  constructor(
    names: string[],
    metric: number[],
    metricLabel: string,
    pmatrix: number[][],
    n: number,
    method: Method,
  ) {
    this.names = names;
    this.metric = metric;
    this.metricLabel = metricLabel;
    this.pmatrix = pmatrix;
    this.n = n;
    this.method = method;
  }

  /** Index of the model with the smallest metric (best model). */
  best(): number {
    let k = 0;
    for (let i = 1; i < this.metric.length; i++) if (this.metric[i] < this.metric[k]) k = i;
    return k;
  }

  /** Names of models the best model beats at level alpha (its column < alpha). */
  significantlyBeatenByBest(alpha = 0.05): string[] {
    const j = this.best();
    const out: string[] = [];
    for (let i = 0; i < this.names.length; i++) {
      if (i !== j && this.pmatrix[i][j] < alpha) out.push(this.names[i]);
    }
    return out;
  }

  /** One-sided p that `better` beats `worse` (by name or index). */
  pvalue(better: string | number, worse: string | number): number {
    const idx = (v: string | number): number => {
      if (typeof v === "number") return v;
      const k = this.names.indexOf(v);
      if (k < 0) throw new RangeError(`unknown model ${JSON.stringify(v)}`);
      return k;
    };
    return this.pmatrix[idx(worse)][idx(better)];
  }

  /** Ordered scalar rows for the output block. */
  scalarRows(): [string, number][] {
    return [[this.metricLabel, this.metric[this.best()]]];
  }
}

// ------------------------------------------------------------------
// RMSE and the point-forecast model test (squared-error loss)
// ------------------------------------------------------------------

/**
 * Root mean squared error per column.
 * If `truth` is given, `data` holds predictions and errors are data - truth;
 * otherwise `data` already holds errors.  A 1-D array returns a scalar.
 */
export function rmse(data: number[], truth?: number[]): number;
export function rmse(data: number[][], truth?: number[]): number[];
export function rmse(data: number[] | number[][], truth?: number[]): number | number[] {
  if (data.length === 0) throw new RangeError("no data");
  if (!Array.isArray(data[0])) {
    const v = data as number[];
    const err = truth ? v.map((x, i) => x - truth[i]) : v;
    return Math.sqrt(err.reduce((s, e) => s + e * e, 0) / err.length);
  }
  const rows = data as number[][];
  const m = rows[0].length;
  const out: number[] = [];
  for (let j = 0; j < m; j++) {
    let ss = 0;
    for (let i = 0; i < rows.length; i++) {
      const e = truth ? rows[i][j] - truth[i] : rows[i][j];
      ss += e * e;
    }
    out.push(Math.sqrt(ss / rows.length));
  }
  return out;
}

export interface ModelTestOptions {
  /** (N, M) predictions, one column per model. */
  predictions?: number[][];
  /** (N,) truth values. */
  truth?: number[];
  /** (N, M) errors, as an alternative to predictions + truth. */
  errors?: number[][];
  names?: string[];
}

/**
 * Point-forecast model comparison (BA.Model_test): squared-error loss.
 * Provide either `predictions` (N, M) with `truth` (N,), or `errors` (N, M).
 */
export function modelTest(opts: ModelTestOptions): ModelTestResult {
  let err: number[][];
  if (opts.errors) {
    err = opts.errors;
  } else {
    if (!opts.predictions || !opts.truth) {
      throw new RangeError("give predictions and truth, or errors");
    }
    const t = opts.truth;
    err = opts.predictions.map((row, i) => row.map((v) => v - t[i]));
  }
  const n = err.length;
  const m = err[0].length;
  const lossCols: number[][] = [];
  const metric: number[] = [];
  for (let j = 0; j < m; j++) {
    const col = err.map((row) => row[j] * row[j]);
    lossCols.push(col);
    metric.push(Math.sqrt(col.reduce((s, v) => s + v, 0) / n));
  }
  const names = opts.names ?? Array.from({ length: m }, (_, j) => `Model ${j + 1}`);
  return new ModelTestResult(names, metric, "RMSE", pmatrixFromLosses(lossCols), n, "squared_error");
}

// ------------------------------------------------------------------
// Proper scoring rules and the categorical model test
// ------------------------------------------------------------------

export type Rule = 0 | 1 | "brier" | "quadratic" | "log" | "logloss";

function ruleId(rule: Rule): "brier" | "log" {
  if (rule === 0 || rule === "brier" || rule === "quadratic") return "brier";
  if (rule === 1 || rule === "log" || rule === "logloss") return "log";
  throw new RangeError(`unknown scoring rule ${JSON.stringify(rule)} (use 0/'brier' or 1/'log')`);
}

export interface ScoreOptions {
  rule?: Rule;
  /** Category labels, when `truth` holds labels rather than indices. */
  categories?: string[];
  /** True when `truth` holds 0-based indices (the add-in uses 1-based). */
  zeroIndexed?: boolean;
}

/** Resolve truth labels / integers to 0-based category indices. */
function resolveTruthIndex(
  truth: (number | string)[],
  categories?: string[],
  zeroIndexed = false,
): number[] {
  if (categories) {
    const lut = new Map(categories.map((c, k) => [c, k]));
    return truth.map((v) => {
      const k = lut.get(String(v));
      if (k === undefined) throw new RangeError(`truth value ${JSON.stringify(v)} not in categories`);
      return k;
    });
  }
  return truth.map((v) => {
    if (typeof v !== "number") {
      throw new TypeError("truth is non-numeric; pass `categories` to map labels");
    }
    return zeroIndexed ? v : v - 1; // add-in truth is 1-based
  });
}

/**
 * Per-game proper-scoring-rule loss for one model (lower is better).
 * @param probs (N, K) predicted category probabilities.
 */
export function scorePerGame(
  truth: (number | string)[],
  probs: number[][],
  opts: ScoreOptions = {},
): number[] {
  const rid = ruleId(opts.rule ?? "brier");
  const k = resolveTruthIndex(truth, opts.categories, opts.zeroIndexed);
  return probs.map((row, i) => {
    if (rid === "brier") {
      let s = 0;
      for (let j = 0; j < row.length; j++) {
        const e = j === k[i] ? 1 : 0;
        s += (row[j] - e) * (row[j] - e);
      }
      return s;
    }
    return -Math.log(row[k[i]]);
  });
}

/** Average proper-scoring-rule loss per model (BA.Model_score). */
export function modelScore(
  truth: (number | string)[],
  modelProbs: number[][][],
  opts: ScoreOptions = {},
): number[] {
  return modelProbs.map((m) => {
    const s = scorePerGame(truth, m, opts);
    return s.reduce((a, v) => a + v, 0) / s.length;
  });
}

/**
 * Categorical probability-forecast comparison (BA.Model_score_test).
 * Like modelTest, but the per-game loss is the proper scoring rule.
 */
export function modelScoreTest(
  truth: (number | string)[],
  modelProbs: number[][][],
  opts: ScoreOptions & { names?: string[] } = {},
): ModelTestResult {
  const lossCols = modelProbs.map((m) => scorePerGame(truth, m, opts));
  const n = lossCols[0].length;
  const avg = lossCols.map((c) => c.reduce((a, v) => a + v, 0) / c.length);
  const names = opts.names ?? modelProbs.map((_, j) => `Model ${j + 1}`);
  return new ModelTestResult(
    names,
    avg,
    "Avg score",
    pmatrixFromLosses(lossCols),
    n,
    ruleId(opts.rule ?? "brier"),
  );
}

// ------------------------------------------------------------------
// Add-in matrix output
// ------------------------------------------------------------------

/**
 * Text version of the add-in comparison block.  Top row is the metric; cell
 * (row i, col j) is the p-value that column model j beats row model i; the
 * diagonal is blank.  The header reproduces the add-in's "Model test (rows, cols)"
 * tag.
 */
export function formatMatrix(res: ModelTestResult, decimals = 4): string {
  const m = res.names.length;
  const tag = `Model test (${m + 2},${m + 1})`;
  const w = Math.max(12, Math.max(...res.names.map((s) => s.length)) + 2);
  const pad = (s: string): string => s.padStart(w);
  const lines: string[] = [tag.padEnd(18) + res.names.map(pad).join("")];
  lines.push(res.metricLabel.padEnd(18) + res.metric.map((v) => pad(v.toFixed(decimals))).join(""));
  for (let i = 0; i < m; i++) {
    const cells: string[] = [];
    for (let j = 0; j < m; j++) {
      cells.push(i === j ? pad("---") : pad(`${(res.pmatrix[i][j] * 100).toFixed(1)}%`));
    }
    lines.push(`Row: ${res.names[i]}`.padEnd(18) + cells.join(""));
  }
  return lines.join("\n");
}

/**
 * The add-in comparison block as rows of cells (the DataFrame analogue).
 * Row 0 is a header, row 1 the metric, then one row per model.  The diagonal is
 * an empty string.
 */
export function addinMatrix(
  res: ModelTestResult,
  decimals = 4,
  asPercent = true,
): (string | number)[][] {
  const m = res.names.length;
  const rows: (string | number)[][] = [];
  rows.push([`Model test (${m + 2},${m + 1})`, ...res.names]);
  rows.push([res.metricLabel, ...res.metric.map((v) => Number(v.toFixed(decimals)))]);
  for (let i = 0; i < m; i++) {
    const cells: (string | number)[] = [res.names[i]];
    for (let j = 0; j < m; j++) {
      if (i === j) cells.push("");
      else if (asPercent) cells.push(`${(res.pmatrix[i][j] * 100).toFixed(1)}%`);
      else cells.push(Number(res.pmatrix[i][j].toFixed(decimals)));
    }
    rows.push(cells);
  }
  return rows;
}

// ------------------------------------------------------------------
// CSV helpers
// ------------------------------------------------------------------

export interface Table {
  columns: string[];
  rows: string[][];
  /** Column as numbers. */
  num(name: string): number[];
  /** Several columns as a row-major numeric matrix. */
  matrix(names: string[]): number[][];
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
 * when a *field* contains the other character (e.g. a date written
 * "Tuesday, March 18, 2025" inside a semicolon-separated file).
 */
export function sniffSep(headerLine: string): string {
  return countOutsideQuotes(headerLine, ";") > countOutsideQuotes(headerLine, ",") ? ";" : ",";
}

/** Split delimited text into rows, honoring quoted fields and CRLF endings. */
function splitDelimited(text: string, sep: string): string[][] {
  const rows: string[][] = [];
  let field = "";
  let row: string[] = [];
  let inQ = false;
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
    if (inQ) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        inQ = false;
        i++;
        continue;
      }
      field += ch;
      i++;
      continue;
    }
    if (ch === '"') {
      inQ = true;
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
    num(name: string): number[] {
      const k = idx(name);
      return rows.map((r) => (r[k] === undefined || r[k].trim() === "" ? NaN : Number(r[k])));
    },
    matrix(names: string[]): number[][] {
      const ks = names.map(idx);
      return rows.map((r) => ks.map((k) => Number(r[k])));
    },
  };
}
