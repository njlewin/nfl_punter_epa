/**
 * Tests for the model_test skill (TypeScript).  Run: node tests/test_model_test.ts
 * (exits nonzero on failure).  Mirrors tests/test_model_test.py case for case and
 * reads the SAME fixture CSVs from ../../tests/, so both languages are checked
 * against one source of golden truth.
 *
 * GOLDEN cases take their expected numbers from the CBS add-in sheets and the
 * Session 4 notes:
 *
 *   ba_rmse_13game.csv  -- BA.RMSE + BA.Model_test on 13 games, 3 models
 *   tengame.csv         -- the hand-computable ten-game illustration (z=1.91, p=4.4%)
 *   scoring_9game.csv   -- BA.Model_score + BA.Model_score_test, Brier & log loss
 *
 * LARGE case: many games simulated from a known truth where model B is genuinely
 * better than model A, checking the exact matrix invariants (anti-symmetry, the
 * RMSE-ordering / p<0.5 equivalence, diagonal), that the test recovers B's
 * superiority at high significance, and that two identical models give p=0.5.
 *
 * The special functions (lgamma / betainc / tCdf) are also checked against known
 * reference values, since JS has no scipy to fall back on.
 */

import { readFileSync } from "node:fs";
import {
  addinMatrix,
  formatMatrix,
  lgamma,
  sniffSep,
  modelScore,
  modelScoreTest,
  modelTest,
  pairedLossTest,
  parseCsv,
  rmse,
  tCdf,
} from "../model_test.ts";

const FAILS: string[] = [];
const HERE = new URL(".", import.meta.url).pathname;
const FIX = `${HERE}../../tests/`;

function check(name: string, ok: boolean, detail = ""): void {
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) FAILS.push(name);
}

function load(file: string) {
  return parseCsv(readFileSync(`${FIX}${file}`, "utf8"));
}

const maxAbsDev = (a: number[], b: number[]): number =>
  Math.max(...a.map((v, i) => Math.abs(v - b[i])));

// ------------------------------------------------------------------
// 0. Special functions vs known references (scipy-verified constants)
// ------------------------------------------------------------------

function testSpecialFunctions(): void {
  console.log("special functions (no scipy in JS):");
  // lgamma reference values.
  check("lgamma(0.5) == log(sqrt(pi))", Math.abs(lgamma(0.5) - 0.5723649429246999) < 1e-12);
  check("lgamma(1) == 0", Math.abs(lgamma(1)) < 1e-12);
  check("lgamma(10) == log(9!)", Math.abs(lgamma(10) - Math.log(362880)) < 1e-12);
  // Student-t CDF reference values (match scipy to ~1e-15).
  check("tCdf(1.91, 9) == 0.955769198853533", Math.abs(tCdf(1.91, 9) - 0.9557691988535332) < 1e-12,
    tCdf(1.91, 9).toPrecision(16));
  check("tCdf(0, df) == 0.5", Math.abs(tCdf(0, 7) - 0.5) < 1e-12);
  check("tCdf symmetric: F(-z)==1-F(z)", Math.abs(tCdf(-1.4, 12) - (1 - tCdf(1.4, 12))) < 1e-12);
}

// ------------------------------------------------------------------
// 1. 13-game RMSE + model-test golden
// ------------------------------------------------------------------

function testRmse13game(): void {
  console.log("13-game RMSE + model test (add-in sheet):");
  const t = load("ba_rmse_13game.csv");
  const truth = t.num("truth");
  const preds = t.matrix(["Model1", "Model2", "Model3"]);

  const expRmse = [1.148608063894804, 0.5249805367556967, 0.6395554590818106];
  const r = rmse(preds, truth);
  check("RMSE (predictions + truth)", maxAbsDev(r, expRmse) < 1e-12, `max dev=${maxAbsDev(r, expRmse).toExponential(2)}`);

  const errs = preds.map((row, i) => row.map((v) => v - truth[i]));
  const r2 = rmse(errs);
  check("RMSE (errors directly)", maxAbsDev(r2, expRmse) < 1e-12);

  const res = modelTest({ predictions: preds, truth });
  check("metric == RMSE", maxAbsDev(res.metric, expRmse) < 1e-12);

  const expP = [
    [NaN, 0.0029068761865103762, 0.0005757845183623969],
    [0.9970931238134897, NaN, 0.7746446192057872],
    [0.9994242154816376, 0.22535538079421286, NaN],
  ];
  let dev = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      if (i === j) continue;
      dev = Math.max(dev, Math.abs(res.pmatrix[i][j] - expP[i][j]));
    }
  }
  check("p-value matrix matches add-in", dev < 1e-12, `max dev=${dev.toExponential(2)}`);
  check("best model is Model 2 (index 1)", res.best() === 1, res.names[res.best()]);
}

// ------------------------------------------------------------------
// 2. Ten-game hand-computable golden
// ------------------------------------------------------------------

function testTengame(): void {
  console.log("ten-game illustration (notes, t9):");
  const t = load("tengame.csv");
  const y = t.num("y");
  const preds = t.matrix(["pA", "pB"]);
  const res = modelTest({ predictions: preds, truth: y, names: ["Model A", "Model B"] });

  check("RMSE_A == 0.4682", Math.abs(res.metric[0] - 0.4682) < 5e-5, res.metric[0].toFixed(4));
  check("RMSE_B == 0.4050", Math.abs(res.metric[1] - 0.405) < 5e-5, res.metric[1].toFixed(4));

  const lossA = preds.map((r, i) => (r[0] - y[i]) ** 2);
  const lossB = preds.map((r, i) => (r[1] - y[i]) ** 2);
  const { z, dbar, sd } = pairedLossTest(lossA, lossB);
  check("z == 1.91", Math.abs(z - 1.91) < 5e-3, `z=${z.toFixed(3)}`);
  check("dbar == 0.0552", Math.abs(dbar - 0.0552) < 5e-5, `dbar=${dbar.toFixed(4)}`);
  check("sd == 0.0916", Math.abs(sd - 0.0916) < 5e-5, `sd=${sd.toFixed(4)}`);
  check("p(B beats A) == 4.4%", Math.abs(res.pmatrix[0][1] - 0.044) < 5e-4,
    `${(res.pmatrix[0][1] * 100).toFixed(2)}%`);
  check("reverse cell == 95.6%", Math.abs(res.pmatrix[1][0] - 0.956) < 5e-4,
    `${(res.pmatrix[1][0] * 100).toFixed(2)}%`);
}

// ------------------------------------------------------------------
// 3. Scoring rules + score-test golden
// ------------------------------------------------------------------

function testScoring(): void {
  console.log("scoring rules + score test (add-in sheet):");
  const t = load("scoring_9game.csv");
  const truth = t.num("truth"); // 1-indexed categories
  const m1 = t.matrix(["M1_A", "M1_B", "M1_C"]);
  const m2 = t.matrix(["M2_A", "M2_B", "M2_C"]);

  const brier1 = modelScore(truth, [m1], { rule: "brier" });
  const avg = modelScore(truth, [m1, m2], { rule: "brier" });
  check("avg Brier scores match add-in",
    Math.abs(avg[0] - 0.3720927536033113) < 1e-12 && Math.abs(avg[1] - 0.6419753086419754) < 1e-12,
    `${avg[0].toFixed(6)}, ${avg[1].toFixed(6)}`);
  check("single-model modelScore agrees", Math.abs(brier1[0] - avg[0]) < 1e-15);

  const res = modelScoreTest(truth, [m1, m2], { rule: "brier", names: ["Model 1", "Model 2"] });
  check("score-test p(M2 beats M1) == add-in",
    Math.abs(res.pmatrix[0][1] - 0.9945357361481411) < 1e-12, res.pmatrix[0][1].toFixed(6));
  check("score-test p(M1 beats M2) == add-in",
    Math.abs(res.pmatrix[1][0] - 0.005464263851858905) < 1e-12, res.pmatrix[1][0].toFixed(6));

  // Label + categories mapping should match the 1-indexed integer path.
  const lab = ["A", "B", "B", "C", "A", "A", "C", "B", "A"];
  const avgLab = modelScore(lab, [m1, m2], { rule: "brier", categories: ["A", "B", "C"] });
  check("label + categories mapping matches integer path", maxAbsDev(avgLab, avg) < 1e-12);

  // Log loss runs and is positive for these probabilities.
  const logAvg = modelScore(truth, [m1, m2], { rule: "log" });
  check("log loss finite and positive", logAvg.every((v) => Number.isFinite(v) && v > 0),
    logAvg.map((v) => v.toFixed(4)).join(", "));
}

// ------------------------------------------------------------------
// 4. Output block
// ------------------------------------------------------------------

function testBlock(): void {
  console.log("add-in matrix block:");
  const t = load("ba_rmse_13game.csv");
  const res = modelTest({ predictions: t.matrix(["Model1", "Model2", "Model3"]), truth: t.num("truth") });
  const block = addinMatrix(res);
  check("block tag shows dims", block[0][0] === "Model test (5,4)", String(block[0][0]));
  check("block second row is RMSE", block[1][0] === "RMSE");
  check("block diagonal blank", block[2][1] === "" && block[3][2] === "");
  check("block off-diagonal is percent", block[2][2] === "0.3%", String(block[2][2]));
  const txt = formatMatrix(res);
  check("formatMatrix has a row per model", txt.split("\n").length === 5, `${txt.split("\n").length} lines`);
}

// ------------------------------------------------------------------
// 5. Large: invariants + recovery of a genuinely better model
// ------------------------------------------------------------------

/** Deterministic RNG (mulberry32) so the large case is reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function testLarge(): void {
  console.log("large simulated comparison + invariants:");
  const rand = mulberry32(20260714);
  const N = 4000;
  const q: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < N; i++) {
    const qi = 0.15 + rand() * 0.7;
    q.push(qi);
    y.push(rand() < qi ? 1 : 0);
  }
  // Model B = truth; Model A = truth pushed toward 0.5; Model C = identical to B.
  const preds = q.map((qi) => [0.5 + 0.6 * (qi - 0.5), qi, qi]);
  const res = modelTest({ predictions: preds, truth: y, names: ["A", "B", "C"] });
  const m = 3;

  let anti = 0;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      anti = Math.max(anti, Math.abs(res.pmatrix[i][j] + res.pmatrix[j][i] - 1));
    }
  }
  check("P[i][j] + P[j][i] == 1", anti < 1e-12, `max dev=${anti.toExponential(2)}`);
  check("diagonal is NaN", [0, 1, 2].every((i) => Number.isNaN(res.pmatrix[i][i])));

  let ok = true;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      if (Math.abs(res.metric[j] - res.metric[i]) > 1e-12) {
        if (res.pmatrix[i][j] < 0.5 !== res.metric[j] < res.metric[i]) ok = false;
      }
    }
  }
  check("p<0.5 iff column model has lower RMSE", ok);

  check("B has lower RMSE than A", res.metric[1] < res.metric[0],
    `${res.metric[1].toFixed(4)} < ${res.metric[0].toFixed(4)}`);
  check("B beats A significantly (p<0.001)", res.pvalue("B", "A") < 1e-3,
    `p=${res.pvalue("B", "A").toExponential(2)}`);

  check("identical models -> equal RMSE", Math.abs(res.metric[1] - res.metric[2]) < 1e-12);
  check("identical models -> p == 0.5", Math.abs(res.pmatrix[1][2] - 0.5) < 1e-12,
    `p=${res.pmatrix[1][2].toFixed(4)}`);
}

// ------------------------------------------------------------------
// Delimiter detection
// ------------------------------------------------------------------

function testDelimiterDetection(): void {
  console.log("delimiter detection:");
  const commaText = readFileSync(`${FIX}ba_rmse_13game.csv`, "utf8");
  check("comma file detected as ','", sniffSep(commaText.split(/\r?\n/)[0]) === ",");

  const a = parseCsv(commaText);
  check("parsed sep reported", a.sep === ",", a.sep);

  // Re-emit the same fields with ';' and confirm an identical parse.  Comparing the
  // raw string cells isolates the delimiter handling from float formatting.
  const semiText = [a.columns.join(";"), ...a.rows.map((r) => r.join(";"))].join("\n");
  check("semicolon file detected as ';'", sniffSep(semiText.split(/\r?\n/)[0]) === ";");
  const b = parseCsv(semiText);
  check("semicolon parse identical to comma",
    JSON.stringify(a.columns) === JSON.stringify(b.columns) &&
      JSON.stringify(a.rows) === JSON.stringify(b.rows),
    `${b.rows.length} rows, sep='${b.sep}'`);

  // A quoted header label containing the other delimiter must not fool detection.
  check("quoted header field does not fool detection", sniffSep('a;"b,c";d') === ";");
  const q = parseCsv('a;"b,c";d\n1;2;3\n');
  check("quoted header parsed as one column", JSON.stringify(q.columns) === '["a","b,c","d"]',
    JSON.stringify(q.columns));

  // An explicit sep overrides detection.
  const forced = parseCsv("a,b\n1,2\n", ",");
  check("explicit sep honored", forced.columns.length === 2 && forced.sep === ",");
}

function main(): void {
  testSpecialFunctions();
  testRmse13game();
  testTengame();
  testScoring();
  testBlock();
  testLarge();
  testDelimiterDetection();
  console.log();
  if (FAILS.length > 0) {
    console.log(`FAILURES: ${FAILS.length} -> ${JSON.stringify(FAILS)}`);
    process.exit(1);
  }
  console.log("ALL TESTS PASSED");
}

main();
