/**
 * Linear and logistic regression by least squares / maximum likelihood, matching
 * the CBS Business Analytics add-in functions LinearRegTrain / LinearRegPredict
 * and LogisticRegTrain / LogisticRegPredict.  TypeScript port of regression.py.
 *
 * Both families share one output block and one set of optional arguments; only the
 * fit and a couple of reported scalars differ.
 *
 *   LINEAR    y = b0 + b1 x1 + ... + bk xk + e         (ordinary least squares)
 *             std errors : sqrt(diag( s^2 (X'X)^{-1} )),  s^2 = RSS / (n - p)
 *             p-values   : two-sided t with (n - p) degrees of freedom
 *             reports    : R-sqr  (centered 1 - RSS/TSS with a constant;
 *                                  uncentered 1 - RSS/sum(y^2) without one)
 *             optional   : F-stat and its p-value (fTest: true)
 *
 *   LOGISTIC  P(y=1) = 1 / (1 + exp(-w)),  w = b0 + b1 x1 + ... (MLE, IRLS)
 *             std errors : sqrt(diag( (X'WX)^{-1} )),  W = diag(p_i (1-p_i))
 *             p-values   : two-sided Wald against the normal, 2 (1 - Phi(|z|))
 *             reports    : Log-likelihood
 *
 * Both report Number valid obs and Total obs.
 *
 * Shared optional arguments (mirror the add-in):
 *   constant       include (default) or exclude the intercept.
 *   naAction       0  discard rows with any missing value (default);
 *                  1  impute missing predictors by random resampling (seeded;
 *                     matches neither the add-in's RNG nor the Python port's --
 *                     see the note below);
 *                  2  impute missing predictors with the column mean.
 *   columnSelect   per-variable 1/0 flags to include/exclude X columns.
 *   rowWeight      integer weight per row; 0 excludes the row.  Weights act as
 *                  FREQUENCY weights for the point estimate, while the reported
 *                  std errors, R-sqr / log-likelihood, and F-stat are computed on
 *                  the distinct valid rows with unit weight, and Number valid obs
 *                  counts distinct rows with weight > 0.
 *
 * NA-ACTION 1 CAVEAT: resample-imputation draws from a seeded RNG.  The Python
 * module uses numpy's Generator; this port uses a small mulberry32 RNG.  Neither
 * matches the add-in bit-for-bit, and they do not match each other.  naAction 0
 * and 2 are fully deterministic and agree across both languages.
 *
 * Input files may be comma-separated (.csv) or semicolon-separated (.txt); the
 * delimiter is auto-detected from the header, so no --sep flag is needed.
 *
 * Zero runtime dependencies.  Run directly with `node regression.ts` (Node 22.18+
 * strips types natively; no build step).
 */

import {
  fSf,
  inverse,
  lstsq,
  matmul,
  matvec,
  normCdf,
  solve,
  transpose,
  tSfAbs,
  type Matrix,
} from "./linalg.ts";

// ------------------------------------------------------------------
// Result container (shared by both families)
// ------------------------------------------------------------------

export type Family = "linear" | "logistic";

/**
 * A fitted regression, in the add-in's reporting convention.
 *
 * Note: fields are declared and assigned explicitly rather than using TypeScript
 * parameter properties, because Node's strip-only type stripping supports only
 * erasable syntax.
 */
export class RegressionResult {
  family: Family;
  /** Coefficient labels, "Constant" first if an intercept was fit. */
  names: string[];
  coef: number[];
  se: number[];
  pvalue: number[];
  nValid: number;
  nTotal: number;
  constant: boolean;
  /** Coefficient covariance matrix. */
  cov: Matrix;
  xNames: string[];
  /** Logistic only. */
  loglik: number | null;
  /** Linear only. */
  r2: number | null;
  dfResid: number | null;
  fstat: number | null;
  fpvalue: number | null;
  converged: boolean;
  nIter: number;

  constructor(init: {
    family: Family;
    names: string[];
    coef: number[];
    se: number[];
    pvalue: number[];
    nValid: number;
    nTotal: number;
    constant: boolean;
    cov: Matrix;
    xNames: string[];
    loglik?: number | null;
    r2?: number | null;
    dfResid?: number | null;
    fstat?: number | null;
    fpvalue?: number | null;
    converged?: boolean;
    nIter?: number;
  }) {
    this.family = init.family;
    this.names = init.names;
    this.coef = init.coef;
    this.se = init.se;
    this.pvalue = init.pvalue;
    this.nValid = init.nValid;
    this.nTotal = init.nTotal;
    this.constant = init.constant;
    this.cov = init.cov;
    this.xNames = init.xNames;
    this.loglik = init.loglik ?? null;
    this.r2 = init.r2 ?? null;
    this.dfResid = init.dfResid ?? null;
    this.fstat = init.fstat ?? null;
    this.fpvalue = init.fpvalue ?? null;
    this.converged = init.converged ?? true;
    this.nIter = init.nIter ?? 0;
  }

  /** Ordered scalar rows for the output block. */
  scalarRows(): [string, number][] {
    const rows: [string, number][] = [];
    if (this.family === "linear") rows.push(["R-sqr", this.r2 as number]);
    else rows.push(["Log-likelihood", this.loglik as number]);
    rows.push(["Number valid obs", this.nValid]);
    rows.push(["Total obs", this.nTotal]);
    if (this.family === "linear" && this.fstat !== null) {
      rows.push(["F-stat", this.fstat]);
      rows.push(["p-value (F-test)", this.fpvalue as number]);
    }
    return rows;
  }

  /** Linear: fitted y.  Logistic: P(y = 1). */
  predict(X: number[][]): number[] {
    const b = this.coef;
    const eta = X.map((row) => {
      let s = this.constant ? b[0] : 0;
      const off = this.constant ? 1 : 0;
      for (let j = 0; j < row.length; j++) s += b[j + off] * row[j];
      return s;
    });
    if (this.family === "logistic") return eta.map((e) => 1 / (1 + Math.exp(-e)));
    return eta;
  }
}

// ------------------------------------------------------------------
// Seeded RNG (na_action = 1 only)
// ------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------
// Data preparation: NA handling, column select, weights, design matrix
// ------------------------------------------------------------------

export interface CommonOptions {
  /** Column labels for X (default "Var 1", "Var 2", ...). */
  xNames?: string[];
  constant?: boolean;
  /** 0 drop-missing (default), 1 resample-impute, 2 mean-impute. */
  naAction?: 0 | 1 | 2;
  /** Per-variable 1/0 flags to include/exclude X columns. */
  columnSelect?: number[];
  /** Integer weight per row; 0 excludes the row. */
  rowWeight?: number[];
  /** RNG seed for naAction 1. */
  seed?: number;
}

export interface Prepared {
  design: Matrix;
  y: number[];
  w: number[];
  names: string[];
  xNames: string[];
  nValid: number;
  nTotal: number;
}

/**
 * Apply column select, NA handling, and weights; build the design matrix.
 * Exported so the acceptance harness can re-derive the exact design the fit used
 * (the Python module's `_prepare` serves the same purpose).
 */
export function prepare(y: number[], X: number[][], opts: CommonOptions): Prepared {
  const constant = opts.constant ?? true;
  const naAction = opts.naAction ?? 0;
  const seed = opts.seed ?? 0;
  const nTotal = X.length;
  if (y.length !== nTotal) throw new RangeError("y and X have different numbers of rows");
  if (nTotal === 0) throw new RangeError("no rows supplied");

  let cols = X[0].length;
  let xNames = opts.xNames ? [...opts.xNames] : Array.from({ length: cols }, (_, i) => `Var ${i + 1}`);
  let Xv = X.map((r) => [...r]);

  if (opts.columnSelect) {
    if (opts.columnSelect.length !== cols) {
      throw new RangeError("columnSelect length must equal number of X columns");
    }
    const keepCols: number[] = [];
    opts.columnSelect.forEach((v, j) => {
      if (v) keepCols.push(j);
    });
    Xv = Xv.map((r) => keepCols.map((j) => r[j]));
    xNames = keepCols.map((j) => xNames[j]);
    cols = keepCols.length;
  }

  let wAll: number[];
  if (opts.rowWeight) {
    if (opts.rowWeight.length !== nTotal) {
      throw new RangeError("rowWeight length must equal number of rows");
    }
    wAll = [...opts.rowWeight];
  } else {
    wAll = new Array<number>(nTotal).fill(1);
  }

  // Rows to keep before imputation.
  const keep: number[] = [];
  for (let i = 0; i < nTotal; i++) {
    const yMissing = Number.isNaN(y[i]);
    const xMissing = Xv[i].some((v) => Number.isNaN(v));
    if (naAction === 0) {
      if (!yMissing && !xMissing) keep.push(i);
    } else if (!yMissing) {
      keep.push(i); // a missing outcome can never be used
    }
  }
  let Xf = keep.map((i) => [...Xv[i]]);
  const yf = keep.map((i) => y[i]);
  let wf = keep.map((i) => wAll[i]);

  if (naAction !== 0) {
    const rand = mulberry32(seed);
    for (let j = 0; j < cols; j++) {
      const missIdx: number[] = [];
      const observed: number[] = [];
      Xf.forEach((r, i) => {
        if (Number.isNaN(r[j])) missIdx.push(i);
        else observed.push(r[j]);
      });
      if (missIdx.length === 0) continue;
      if (observed.length === 0) throw new RangeError(`column '${xNames[j]}' is entirely missing`);
      if (naAction === 2) {
        const mean = observed.reduce((s, v) => s + v, 0) / observed.length;
        for (const i of missIdx) Xf[i][j] = mean;
      } else if (naAction === 1) {
        for (const i of missIdx) Xf[i][j] = observed[Math.floor(rand() * observed.length)];
      } else {
        throw new RangeError(`unknown naAction ${String(naAction)}`);
      }
    }
  }

  // Weight 0 excludes the row entirely.
  const pos: number[] = [];
  wf.forEach((w, i) => {
    if (w > 0) pos.push(i);
  });
  Xf = pos.map((i) => Xf[i]);
  const yOut = pos.map((i) => yf[i]);
  wf = pos.map((i) => wf[i]);
  const nValid = Xf.length;
  if (nValid === 0) throw new RangeError("no valid observations after NA / weight filtering");

  const design = constant ? Xf.map((r) => [1, ...r]) : Xf;
  const names = constant ? ["Constant", ...xNames] : [...xNames];
  return { design, y: yOut, w: wf, names, xNames, nValid, nTotal };
}

// ------------------------------------------------------------------
// Linear regression
// ------------------------------------------------------------------

export interface LinearOptions extends CommonOptions {
  /** Report the F-stat and its p-value. */
  fTest?: boolean;
}

/**
 * Fit linear regression, matching the add-in's LinearRegTrain.
 *
 * Row weights are frequency weights for the coefficients; std errors, R-sqr, and
 * the F-stat use unit weight on the distinct valid rows.
 */
export function linearRegTrain(y: number[], X: number[][], opts: LinearOptions = {}): RegressionResult {
  const constant = opts.constant ?? true;
  const { design, y: yf, w: wf, names, xNames, nValid, nTotal } = prepare(y, X, opts);
  const n = design.length;
  const p = design[0].length;

  // Weighted point estimate (frequency weights).
  const sw = wf.map(Math.sqrt);
  const Aw = design.map((row, i) => row.map((v) => v * sw[i]));
  const yw = yf.map((v, i) => v * sw[i]);
  const beta = lstsq(Aw, yw);

  // Inference on distinct valid rows, unit weight.
  const fitted = matvec(design, beta);
  const resid = yf.map((v, i) => v - fitted[i]);
  const rss = resid.reduce((s, r) => s + r * r, 0);
  const dfResid = n - p;
  if (dfResid <= 0) throw new RangeError("not enough observations for the number of coefficients");
  const sigma2 = rss / dfResid;
  const XtX = matmul(transpose(design), design);
  const XtXinv = inverse(XtX);
  const cov = XtXinv.map((row) => row.map((v) => v * sigma2));
  const se = cov.map((row, i) => Math.sqrt(Math.max(row[i], 0)));
  const pvalue = beta.map((b, i) => (se[i] > 0 ? tSfAbs(b / se[i], dfResid) : 0));

  let tss: number;
  let k: number;
  if (constant) {
    const ybar = yf.reduce((s, v) => s + v, 0) / yf.length;
    tss = yf.reduce((s, v) => s + (v - ybar) * (v - ybar), 0);
    k = p - 1;
  } else {
    tss = yf.reduce((s, v) => s + v * v, 0); // uncentered R-sqr when no intercept
    k = p;
  }
  const r2 = tss > 0 ? 1 - rss / tss : NaN;

  let fstat: number | null = null;
  let fpvalue: number | null = null;
  if (opts.fTest) {
    if (k > 0 && rss > 0) {
      fstat = ((tss - rss) / k) / (rss / dfResid);
      fpvalue = fSf(fstat, k, dfResid);
    } else {
      fstat = Infinity;
      fpvalue = 0;
    }
  }

  return new RegressionResult({
    family: "linear",
    names,
    coef: beta,
    se,
    pvalue,
    nValid,
    nTotal,
    constant,
    cov,
    xNames,
    r2,
    dfResid,
    fstat,
    fpvalue,
  });
}

/** Fitted y from a coefficient vector and new predictors (constant first). */
export function linearRegPredict(coef: number[], X: number[][], constant = true): number[] {
  return X.map((row) => {
    let s = constant ? coef[0] : 0;
    const off = constant ? 1 : 0;
    for (let j = 0; j < row.length; j++) s += coef[j + off] * row[j];
    return s;
  });
}

// ------------------------------------------------------------------
// Logistic regression
// ------------------------------------------------------------------

function fitIrls(
  X: Matrix,
  y: number[],
  w: number[],
  tol = 1e-12,
  maxit = 100,
): { beta: number[]; prob: number[]; converged: boolean; nIter: number } {
  const n = X.length;
  const p = X[0].length;
  let beta = new Array<number>(p).fill(0);
  let converged = false;
  let it = 0;
  for (it = 1; it <= maxit; it++) {
    const eta = matvec(X, beta);
    const prob = eta.map((e) => 1 / (1 + Math.exp(-e)));
    const Wd = prob.map((pi, i) => w[i] * pi * (1 - pi));
    // grad = X' (w (y - p))
    const r = y.map((yi, i) => w[i] * (yi - prob[i]));
    const grad = matvec(transpose(X), r);
    // H = X' diag(Wd) X
    const XW = X.map((row, i) => row.map((v) => v * Wd[i]));
    const H = matmul(transpose(XW), X);
    const step = solveStep(H, grad);
    beta = beta.map((b, j) => b + step[j]);
    if (Math.max(...step.map(Math.abs)) < tol) {
      converged = true;
      break;
    }
  }
  const eta = matvec(X, beta);
  const prob = eta.map((e) => 1 / (1 + Math.exp(-e)));
  return { beta, prob, converged, nIter: Math.min(it, maxit) };
}

/**
 * Solve H step = grad for the IRLS update.
 *
 * If the Hessian is singular to working precision (perfectly separated data, or a
 * collinear design), nudge the diagonal by a tiny ridge and retry rather than
 * failing outright -- the Python module falls back to numpy's lstsq in the same
 * spot for the same reason.
 */
function solveStep(H: Matrix, grad: number[]): number[] {
  try {
    return solve(H, grad);
  } catch {
    const Hr = H.map((row, i) => row.map((v, j) => (i === j ? v + 1e-10 : v)));
    return solve(Hr, grad);
  }
}

export interface LogisticOptions extends CommonOptions {
  tol?: number;
  maxit?: number;
}

/**
 * Fit logistic regression, matching the add-in's LogisticRegTrain.
 *
 * Row weights are frequency weights for the coefficients; the log-likelihood and
 * std errors use unit weight on the distinct valid rows.
 */
export function logisticRegTrain(
  y: number[],
  X: number[][],
  opts: LogisticOptions = {},
): RegressionResult {
  const constant = opts.constant ?? true;
  const { design, y: yf, w: wf, names, xNames, nValid, nTotal } = prepare(y, X, opts);
  const { beta, prob, converged, nIter } = fitIrls(design, yf, wf, opts.tol ?? 1e-12, opts.maxit ?? 100);

  const eps = 1e-15;
  const loglik = yf.reduce((s, yi, i) => {
    const pc = Math.min(Math.max(prob[i], eps), 1 - eps);
    return s + yi * Math.log(pc) + (1 - yi) * Math.log(1 - pc);
  }, 0);

  const Wd = prob.map((pi) => pi * (1 - pi));
  const XW = design.map((row, i) => row.map((v) => v * Wd[i]));
  const H = matmul(transpose(XW), design);
  const cov = inverse(H);
  const se = cov.map((row, i) => Math.sqrt(Math.max(row[i], 0)));
  const pvalue = beta.map((b, i) => {
    const z = se[i] > 0 ? b / se[i] : Infinity;
    return 2 * (1 - normCdf(Math.abs(z)));
  });

  return new RegressionResult({
    family: "logistic",
    names,
    coef: beta,
    se,
    pvalue,
    nValid,
    nTotal,
    constant,
    cov,
    xNames,
    loglik,
    converged,
    nIter,
  });
}

/** Predicted P(y=1) from a coefficient vector and new predictors. */
export function logisticRegPredict(coef: number[], X: number[][], constant = true): number[] {
  return linearRegPredict(coef, X, constant).map((e) => 1 / (1 + Math.exp(-e)));
}

// ------------------------------------------------------------------
// Add-in output block
// ------------------------------------------------------------------

const round = (v: number, d: number): number => {
  const f = Math.pow(10, d);
  return Math.round(v * f) / f;
};

/**
 * The add-in output block as rows of cells.
 *
 * Rows: Coefficients, Std error, p-value, then the family's scalar rows (R-sqr /
 * Log-likelihood, Number valid obs, Total obs, and F rows if present).  Scalars
 * occupy the first column only, as in the add-in.
 */
export function addinBlock(
  res: RegressionResult,
  decimals = 3,
  asPercent = true,
): { index: string[]; columns: string[]; rows: (string | number | null)[][] } {
  const columns = [...res.names];
  const index = ["Coefficients", "Std error", "p-value", ...res.scalarRows().map((r) => r[0])];
  const rows: (string | number | null)[][] = [];
  rows.push(res.coef.map((v) => round(v, decimals)));
  rows.push(res.se.map((v) => round(v, decimals)));
  rows.push(
    asPercent
      ? res.pvalue.map((v) => `${(v * 100).toFixed(1)}%`)
      : res.pvalue.map((v) => round(v, decimals + 1)),
  );
  for (const [label, value] of res.scalarRows()) {
    const row: (string | number | null)[] = new Array(columns.length).fill(null);
    if (label === "Number valid obs" || label === "Total obs") {
      row[0] = Math.trunc(value);
    } else if (label === "p-value (F-test)") {
      row[0] = asPercent ? `${(value * 100).toFixed(1)}%` : round(value, decimals + 1);
    } else {
      row[0] = round(value, decimals);
    }
    rows.push(row);
  }
  return { index, columns, rows };
}

/** Pretty text version of the add-in block (for console / notes). */
export function formatBlock(res: RegressionResult, decimals = 3): string {
  const cols = res.names;
  const nRows = 1 + 3 + res.scalarRows().length;
  const pad = (s: string): string => s.padStart(12);
  const lines: string[] = [
    `Y (${nRows},${cols.length + 1})`.padEnd(20) + cols.map(pad).join(""),
    "Coefficients".padEnd(20) + res.coef.map((v) => pad(v.toFixed(decimals))).join(""),
    "Std error".padEnd(20) + res.se.map((v) => pad(v.toFixed(decimals))).join(""),
    "p-value".padEnd(20) + res.pvalue.map((v) => `${(v * 100).toFixed(1)}%`.padStart(12)).join(""),
  ];
  for (const [label, value] of res.scalarRows()) {
    if (label === "Number valid obs" || label === "Total obs") {
      lines.push(label.padEnd(20) + pad(String(Math.trunc(value))));
    } else if (label === "p-value (F-test)") {
      lines.push(label.padEnd(20) + `${(value * 100).toFixed(1)}%`.padStart(12));
    } else {
      lines.push(label.padEnd(20) + pad(value.toFixed(decimals)));
    }
  }
  return lines.join("\n");
}

// ------------------------------------------------------------------
// CSV helpers (delimiter auto-detected; quoted fields and # comments honored)
// ------------------------------------------------------------------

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
 * when a *field* contains the other character.
 */
export function sniffSep(headerLine: string): string {
  return countOutsideQuotes(headerLine, ";") > countOutsideQuotes(headerLine, ",") ? ";" : ",";
}

export interface Table {
  columns: string[];
  rows: string[][];
  sep: string;
  num(name: string): number[];
  str(name: string): string[];
  matrix(names: string[]): number[][];
  has(name: string): boolean;
}

function splitDelimited(text: string, sep: string, comment?: string): string[][] {
  const rows: string[][] = [];
  let field = "";
  let row: string[] = [];
  let inQ = false;
  let i = 0;
  let lineStart = true;
  const pushField = (): void => {
    row.push(field);
    field = "";
  };
  const pushRow = (): void => {
    pushField();
    if (row.length > 1 || row[0] !== "") rows.push(row);
    row = [];
    lineStart = true;
  };
  while (i < text.length) {
    const ch = text[i];
    // A comment character outside quotes drops the rest of the line (as pandas' comment=).
    if (!inQ && comment && ch === comment) {
      while (i < text.length && text[i] !== "\n") i++;
      if (lineStart && row.length === 0 && field === "") {
        i++; // whole line was a comment: skip it entirely
        continue;
      }
      continue;
    }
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
      lineStart = false;
      i++;
      continue;
    }
    if (ch === sep) {
      pushField();
      lineStart = false;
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
    lineStart = false;
    i++;
  }
  if (field.length > 0 || row.length > 0) pushRow();
  return rows;
}

/**
 * Parse delimited text.  The delimiter is auto-detected (comma or semicolon)
 * unless `sep` is given.  Quoted fields are honored; if `comment` is given
 * (typically "#"), the rest of the line after that character is dropped.
 */
export function parseCsv(text: string, opts: { sep?: string; comment?: string } = {}): Table {
  const firstData = text
    .split(/\r?\n/)
    .find((l) => l.trim() !== "" && !(opts.comment && l.trimStart().startsWith(opts.comment)));
  const delim = opts.sep ?? sniffSep(firstData ?? "");
  const all = splitDelimited(text, delim, opts.comment);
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
    matrix(names: string[]): number[][] {
      const ks = names.map(idx);
      return rows.map((r) => ks.map((k) => (r[k] === undefined || r[k].trim() === "" ? NaN : Number(r[k]))));
    },
  };
}
