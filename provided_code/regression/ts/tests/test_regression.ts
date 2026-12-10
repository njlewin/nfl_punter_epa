/**
 * Tests for the regression skill (TypeScript).  Run: node tests/test_regression.ts
 * (exits nonzero on failure).  Mirrors tests/test_regression.py and reads the SAME
 * fixture CSVs from ../../tests/, so both languages are checked against one source
 * of golden truth.
 *
 * Golden cases take their expected numbers from the CBS add-in itself:
 *
 *   linear   small  -- add-in LinearRegTrain screenshot (with constant, centered R-sqr)
 *            full   -- no constant, column select Var1/Var3, row weights, F-test
 *   logistic small  -- add-in LogisticRegTrain screenshot (17 valid / 18 total)
 *            full   -- no constant, column select Var1/Var3, row weights
 *
 * Plus, for each family, a large sample from a known beta that checks recovery and
 * the exact first-order conditions that hold only at the fit; the special
 * functions against known reference values (JS has no scipy); and the delimiter
 * detection.
 */

import { readFileSync } from "node:fs";
import {
  erf,
  fSf,
  inverse,
  lgamma,
  lstsq,
  matmul,
  matvec,
  normCdf,
  transpose,
  tSfAbs,
} from "../linalg.ts";
import {
  addinBlock,
  formatBlock,
  linearRegPredict,
  linearRegTrain,
  logisticRegPredict,
  logisticRegTrain,
  parseCsv,
  sniffSep,
} from "../regression.ts";

const FAILS: string[] = [];
const HERE = new URL(".", import.meta.url).pathname;
const FIX = `${HERE}../../tests/`;

function check(name: string, ok: boolean, detail = ""): void {
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) FAILS.push(name);
}

function load(file: string, comment?: string) {
  return parseCsv(readFileSync(`${FIX}${file}`, "utf8"), comment ? { comment } : {});
}

const maxDev = (a: number[], b: number[]): number =>
  Math.max(...a.map((v, i) => Math.abs(v - b[i])));

/** Compare coef / se / pvalue against an add-in expected fixture. */
function cmp(res: { coef: number[]; se: number[]; pvalue: number[] }, expCsv: string, name: string): void {
  const exp = load(expCsv, "#");
  const dc = maxDev(res.coef, exp.num("coef"));
  const ds = maxDev(res.se, exp.num("se"));
  const dp = maxDev(res.pvalue, exp.num("pvalue"));
  check(`${name}: coefficients match add-in`, dc < 1e-6, `max dev=${dc.toExponential(2)}`);
  check(`${name}: std errors match add-in`, ds < 1e-6, `max dev=${ds.toExponential(2)}`);
  check(`${name}: p-values match add-in`, dp < 1e-6, `max dev=${dp.toExponential(2)}`);
}

/** Deterministic RNG for the large cases. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard normal deviates via Box-Muller. */
function makeNormal(seed: number): () => number {
  const rand = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * v;
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
}

// ------------------------------------------------------------------
// 0. Special functions (no scipy in JS)
// ------------------------------------------------------------------

function testSpecialFunctions(): void {
  console.log("special functions (no scipy in JS):");
  check("lgamma(0.5) == log(sqrt(pi))", Math.abs(lgamma(0.5) - 0.5723649429246999) < 1e-12);
  check("lgamma(10) == log(9!)", Math.abs(lgamma(10) - Math.log(362880)) < 1e-12);
  check("erf(0) == 0", erf(0) === 0);
  check("erf(1) == 0.842700792949715", Math.abs(erf(1) - 0.8427007929497149) < 1e-12,
    erf(1).toPrecision(16));
  check("erf is odd", Math.abs(erf(-0.7) + erf(0.7)) < 1e-15);
  check("normCdf(0) == 0.5", Math.abs(normCdf(0) - 0.5) < 1e-15);
  check("normCdf(1.96) == 0.975002104851780", Math.abs(normCdf(1.96) - 0.9750021048517795) < 1e-12,
    normCdf(1.96).toPrecision(16));
  check("normCdf symmetric", Math.abs(normCdf(-1.3) - (1 - normCdf(1.3))) < 1e-14);
  // Reference values verified against scipy.
  check("tSfAbs(2.3, 5) == 0.0697724693320373",
    Math.abs(tSfAbs(2.3, 5) - 0.06977246933203732) < 1e-12, tSfAbs(2.3, 5).toPrecision(16));
  check("fSf(21.1193641572612, 2, 6) == 0.00192427084731694",
    Math.abs(fSf(21.119364157261177, 2, 6) - 0.0019242708473169445) < 1e-14,
    fSf(21.119364157261177, 2, 6).toPrecision(16));
}

// ------------------------------------------------------------------
// 1. Linear algebra
// ------------------------------------------------------------------

function testLinalg(): void {
  console.log("linear algebra:");
  const A = [
    [4, -2, 1],
    [-2, 4, -2],
    [1, -2, 4],
  ];
  const Ainv = inverse(A);
  const I = matmul(A, Ainv);
  let dev = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) dev = Math.max(dev, Math.abs(I[i][j] - (i === j ? 1 : 0)));
  }
  check("A * inv(A) == I", dev < 1e-12, `max dev=${dev.toExponential(2)}`);

  // lstsq against an exactly-determined system: y = 1 + 2x fits perfectly.
  const X = [[1, 0], [1, 1], [1, 2], [1, 3]];
  const y = [1, 3, 5, 7];
  const b = lstsq(X, y);
  check("lstsq recovers exact fit", Math.abs(b[0] - 1) < 1e-10 && Math.abs(b[1] - 2) < 1e-10,
    `[${b.map((v) => v.toFixed(6)).join(", ")}]`);

  // Normal equations hold at the lstsq solution.
  const r = y.map((v, i) => v - matvec(X, b)[i]);
  const ne = matvec(transpose(X), r);
  check("X'(y - Xb) == 0", Math.max(...ne.map(Math.abs)) < 1e-10);

  let threw = false;
  try {
    inverse([[1, 2], [2, 4]]);
  } catch {
    threw = true;
  }
  check("singular matrix rejected", threw);
}

// ------------------------------------------------------------------
// 2. Linear golden
// ------------------------------------------------------------------

function testLinearSmall(): void {
  console.log("linear small golden (add-in, with constant):");
  const t = load("lin_small_addin.csv");
  const X = t.matrix(["Var1", "Var2", "Var3"]);
  const res = linearRegTrain(t.num("Y"), X, { xNames: ["Var1", "Var2", "Var3"] });
  check("names (Constant first)",
    JSON.stringify(res.names) === '["Constant","Var1","Var2","Var3"]', res.names.join(", "));
  cmp(res, "lin_small_addin_expected.csv", "linear-small");
  check("centered R-sqr matches add-in", Math.abs((res.r2 as number) - 0.19491517073893327) < 1e-9,
    `R2=${(res.r2 as number).toFixed(6)}`);
  check("valid / total obs", res.nValid === 9 && res.nTotal === 10, `${res.nValid}/${res.nTotal}`);

  const pred = load("lin_small_addin_predict.csv");
  const yhat = res.predict(pred.matrix(["Var1", "Var2", "Var3"]));
  const dp = maxDev(yhat, pred.num("yhat"));
  check("in-sample predictions match add-in", dp < 1e-9, `max dev=${dp.toExponential(2)}`);

  // Free function agrees with the method.
  const yhat2 = linearRegPredict(res.coef, pred.matrix(["Var1", "Var2", "Var3"]), true);
  check("linearRegPredict == res.predict", maxDev(yhat, yhat2) < 1e-15);
}

function testLinearFull(): void {
  console.log("linear full golden (no constant, select, weights, F-test):");
  const t = load("lin_full_addin.csv");
  const res = linearRegTrain(t.num("Y"), t.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
    constant: false,
    columnSelect: [1, 0, 1],
    rowWeight: t.num("weight"),
    fTest: true,
  });
  check("names (Var1, Var3; no Constant)", JSON.stringify(res.names) === '["Var1","Var3"]',
    res.names.join(", "));
  cmp(res, "lin_full_addin_expected.csv", "linear-full");
  check("uncentered R-sqr matches add-in", Math.abs((res.r2 as number) - 0.875618611649974) < 1e-9,
    `R2=${(res.r2 as number).toFixed(6)}`);
  check("F-stat matches add-in", Math.abs((res.fstat as number) - 21.119364157261177) < 1e-6,
    `F=${(res.fstat as number).toFixed(6)}`);
  check("F-test p-value matches add-in",
    Math.abs((res.fpvalue as number) - 0.0019242708473169445) < 1e-9,
    `p=${(res.fpvalue as number).toFixed(7)}`);
  check("valid / total obs (2 zero-weight rows dropped)", res.nValid === 8 && res.nTotal === 10,
    `${res.nValid}/${res.nTotal}`);
}

// ------------------------------------------------------------------
// 3. Logistic golden
// ------------------------------------------------------------------

function testLogisticSmall(): void {
  console.log("logistic small golden (add-in screenshot):");
  const t = load("log_small_addin.csv");
  const res = logisticRegTrain(t.num("Y"), t.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
  });
  check("names (Constant first)",
    JSON.stringify(res.names) === '["Constant","Var1","Var2","Var3"]', res.names.join(", "));
  cmp(res, "log_small_addin_expected.csv", "logistic-small");
  check("log-likelihood matches add-in", Math.abs((res.loglik as number) + 6.159422277796408) < 1e-6,
    `LL=${(res.loglik as number).toFixed(6)}`);
  check("valid / total obs", res.nValid === 17 && res.nTotal === 18, `${res.nValid}/${res.nTotal}`);

  const pred = load("log_small_addin_predict.csv");
  const prob = res.predict(pred.matrix(["Var1", "Var2", "Var3"]));
  const dp = maxDev(prob, pred.num("prob"));
  check("out-of-sample probabilities match add-in (3dp)", dp < 5e-4, `max dev=${dp.toExponential(2)}`);

  const prob2 = logisticRegPredict(res.coef, pred.matrix(["Var1", "Var2", "Var3"]), true);
  check("logisticRegPredict == res.predict", maxDev(prob, prob2) < 1e-15);
}

function testLogisticFull(): void {
  console.log("logistic full golden (no constant, select, weights):");
  const t = load("log_full_addin.csv");
  const res = logisticRegTrain(t.num("Y"), t.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
    constant: false,
    columnSelect: [1, 0, 1],
    rowWeight: t.num("weight"),
  });
  check("names (Var1, Var3; no Constant)", JSON.stringify(res.names) === '["Var1","Var3"]',
    res.names.join(", "));
  cmp(res, "log_full_addin_expected.csv", "logistic-full");
  check("log-likelihood matches add-in (unit weight)",
    Math.abs((res.loglik as number) + 10.81751745636336) < 1e-6,
    `LL=${(res.loglik as number).toFixed(6)}`);
  check("valid / total obs", res.nValid === 16 && res.nTotal === 18, `${res.nValid}/${res.nTotal}`);
}

// ------------------------------------------------------------------
// 4. Output block
// ------------------------------------------------------------------

function testBlocks(): void {
  console.log("add-in output blocks:");
  const tl = load("lin_small_addin.csv");
  const lin = linearRegTrain(tl.num("Y"), tl.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
  });
  const b = addinBlock(lin);
  check("linear block rows",
    JSON.stringify(b.index) === '["Coefficients","Std error","p-value","R-sqr","Number valid obs","Total obs"]',
    b.index.join(", "));
  check("linear block R-sqr row present",
    b.rows[3][0] === Math.round((lin.r2 as number) * 1000) / 1000, String(b.rows[3][0]));

  const tg = load("log_small_addin.csv");
  const log = logisticRegTrain(tg.num("Y"), tg.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
  });
  const b2 = addinBlock(log);
  check("logistic block rows",
    JSON.stringify(b2.index) === '["Coefficients","Std error","p-value","Log-likelihood","Number valid obs","Total obs"]',
    b2.index.join(", "));
  check("logistic block coefficient rounded", b2.rows[0][0] === -2.047, String(b2.rows[0][0]));
  const var2Col = b2.columns.indexOf("Var2");
  check("logistic block p-value as percent", b2.rows[2][var2Col] === "3.9%", String(b2.rows[2][var2Col]));

  const tf = load("lin_full_addin.csv");
  const linf = linearRegTrain(tf.num("Y"), tf.matrix(["Var1", "Var2", "Var3"]), {
    xNames: ["Var1", "Var2", "Var3"],
    constant: false,
    columnSelect: [1, 0, 1],
    rowWeight: tf.num("weight"),
    fTest: true,
  });
  const b3 = addinBlock(linf);
  check("linear F-test block adds F rows",
    JSON.stringify(b3.index.slice(-2)) === '["F-stat","p-value (F-test)"]', b3.index.slice(-2).join(", "));

  const txt = formatBlock(lin);
  check("formatBlock has header + 3 + scalars",
    txt.split("\n").length === 1 + 3 + lin.scalarRows().length, `${txt.split("\n").length} lines`);
}

// ------------------------------------------------------------------
// 5. Large recovery + first-order conditions
// ------------------------------------------------------------------

function testLinearRecovery(): void {
  console.log("linear recovery + normal equations:");
  const nrm = makeNormal(20260714);
  const n = 20000;
  const k = 4;
  const betaTrue = [2.0, -1.5, 0.7, 3.0, -0.4];
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const row = Array.from({ length: k }, () => nrm());
    X.push(row);
    y.push(betaTrue[0] + row.reduce((s, v, j) => s + v * betaTrue[j + 1], 0) + 2 * nrm());
  }
  const res = linearRegTrain(y, X);
  const within4 = res.coef.every((b, i) => Math.abs(b - betaTrue[i]) < 4 * res.se[i]);
  check("recovers true beta within 4 std errors", within4,
    `max dev=${maxDev(res.coef, betaTrue).toFixed(4)}`);

  const design = X.map((r) => [1, ...r]);
  const fitted = res.predict(X);
  const resid = y.map((v, i) => v - fitted[i]);
  const ne = matvec(transpose(design), resid);
  const maxNe = Math.max(...ne.map(Math.abs));
  check("normal equations X'(y-Xb)==0", maxNe < 1e-6, `max=${maxNe.toExponential(2)}`);
  const rsum = resid.reduce((s, v) => s + v, 0);
  check("residuals sum to zero (intercept)", Math.abs(rsum) < 1e-7, `sum=${rsum.toExponential(2)}`);
}

function testLogisticRecovery(): void {
  console.log("logistic recovery + score conditions:");
  const nrm = makeNormal(7);
  const rand = mulberry32(99);
  const n = 40000;
  const k = 4;
  const betaTrue = [-0.8, 1.3, -0.6, 0.9, -1.1];
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const row = Array.from({ length: k }, () => nrm());
    X.push(row);
    const eta = betaTrue[0] + row.reduce((s, v, j) => s + v * betaTrue[j + 1], 0);
    y.push(rand() < 1 / (1 + Math.exp(-eta)) ? 1 : 0);
  }
  const res = logisticRegTrain(y, X);
  check("converged", res.converged, `${res.nIter} iters`);
  const within4 = res.coef.every((b, i) => Math.abs(b - betaTrue[i]) < 4 * res.se[i]);
  check("recovers true beta within 4 std errors", within4,
    `max dev=${maxDev(res.coef, betaTrue).toFixed(4)}`);

  const design = X.map((r) => [1, ...r]);
  const p = res.predict(X);
  const score = matvec(transpose(design), y.map((v, i) => v - p[i]));
  const maxScore = Math.max(...score.map(Math.abs));
  check("score X'(y-p)==0", maxScore < 1e-6, `max=${maxScore.toExponential(2)}`);
  const dy = Math.abs(y.reduce((s, v) => s + v, 0) - p.reduce((s, v) => s + v, 0));
  check("sum(y)==sum(p)", dy < 1e-6, `dev=${dy.toExponential(2)}`);
}

// ------------------------------------------------------------------
// 6. Options: na_action, column select, weights
// ------------------------------------------------------------------

function testOptions(): void {
  console.log("options (na_action, select, weights):");
  const t = load("lin_small_addin.csv");
  const X = t.matrix(["Var1", "Var2", "Var3"]);
  const y = t.num("Y");

  // na_action 0 drops the row with a missing value; 2 mean-imputes and keeps it.
  const drop = linearRegTrain(y, X, { naAction: 0 });
  const mean = linearRegTrain(y, X, { naAction: 2 });
  check("na_action 0 drops incomplete rows", drop.nValid === 9, `${drop.nValid}`);
  check("na_action 2 keeps them (mean-imputed)", mean.nValid >= drop.nValid,
    `${mean.nValid} >= ${drop.nValid}`);
  check("na_action 2 changes the fit", maxDev(drop.coef, mean.coef) > 1e-12);

  // Column select reduces the design.
  const sel = linearRegTrain(y, X, { xNames: ["Var1", "Var2", "Var3"], columnSelect: [1, 0, 1] });
  check("column select keeps Var1, Var3",
    JSON.stringify(sel.names) === '["Constant","Var1","Var3"]', sel.names.join(", "));

  // Zero weights exclude rows.
  const w = y.map((_, i) => (i < 2 ? 0 : 1));
  const wres = linearRegTrain(y, X, { rowWeight: w });
  check("zero weights exclude rows", wres.nValid === drop.nValid - 2,
    `${wres.nValid} vs ${drop.nValid}`);

  // Frequency weights: duplicating a row == weight 2 on it (point estimate).
  const yd = [...y, y[0]];
  const Xd = [...X, X[0]];
  const dup = linearRegTrain(yd, Xd);
  const wt = linearRegTrain(y, X, { rowWeight: y.map((_, i) => (i === 0 ? 2 : 1)) });
  check("weight 2 == duplicated row (coefficients)", maxDev(dup.coef, wt.coef) < 1e-8,
    `max dev=${maxDev(dup.coef, wt.coef).toExponential(2)}`);
}

// ------------------------------------------------------------------
// 7. Delimiter detection
// ------------------------------------------------------------------

function testDelimiterDetection(): void {
  console.log("delimiter detection:");
  const commaText = readFileSync(`${FIX}lin_small_addin.csv`, "utf8");
  check("comma file detected as ','", sniffSep(commaText.split(/\r?\n/)[0]) === ",");
  const a = parseCsv(commaText);
  check("parsed sep reported", a.sep === ",", a.sep);

  const semiText = [a.columns.join(";"), ...a.rows.map((r) => r.join(";"))].join("\n");
  check("semicolon file detected as ';'", sniffSep(semiText.split(/\r?\n/)[0]) === ";");
  const b = parseCsv(semiText);
  check("semicolon parse identical to comma",
    JSON.stringify(a.columns) === JSON.stringify(b.columns) &&
      JSON.stringify(a.rows) === JSON.stringify(b.rows),
    `${b.rows.length} rows, sep='${b.sep}'`);

  // Same data, either delimiter, must give the same fit.
  const fitA = linearRegTrain(a.num("Y"), a.matrix(["Var1", "Var2", "Var3"]));
  const fitB = linearRegTrain(b.num("Y"), b.matrix(["Var1", "Var2", "Var3"]));
  check("';' and ',' give identical coefficients", maxDev(fitA.coef, fitB.coef) < 1e-15,
    `max dev=${maxDev(fitA.coef, fitB.coef).toExponential(2)}`);

  check("quoted header field does not fool detection", sniffSep('a;"b,c";d') === ";");
  const q = parseCsv('a;"b,c";d\n1;2;3\n');
  check("quoted header parsed as one column", JSON.stringify(q.columns) === '["a","b,c","d"]',
    JSON.stringify(q.columns));

  // '#' comment lines are dropped (the expected fixtures carry a scalars comment).
  const exp = load("lin_small_addin_expected.csv", "#");
  check("'#' comment line skipped", exp.rows.length === 4, `${exp.rows.length} rows`);
  check("comment file columns intact",
    JSON.stringify(exp.columns) === '["term","coef","se","pvalue"]', exp.columns.join(", "));
}

function main(): void {
  testSpecialFunctions();
  testLinalg();
  testLinearSmall();
  testLinearFull();
  testLogisticSmall();
  testLogisticFull();
  testBlocks();
  testLinearRecovery();
  testLogisticRecovery();
  testOptions();
  testDelimiterDetection();
  console.log();
  if (FAILS.length > 0) {
    console.log(`FAILURES: ${FAILS.length} -> ${JSON.stringify(FAILS)}`);
    process.exit(1);
  }
  console.log("ALL TESTS PASSED");
}

main();
