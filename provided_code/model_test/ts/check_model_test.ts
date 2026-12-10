/**
 * Acceptance check for the model comparison on any data file (TypeScript).
 * Mirrors check_model_test.py.
 *
 * Verifies the exact matrix invariants that hold only if the paired test is
 * implemented correctly -- no pre-computed p-values needed:
 *
 *   * P[i][j] + P[j][i] == 1  for every off-diagonal pair;
 *   * the diagonal is NaN;
 *   * P[i][j] < 0.5  exactly when column model j has the lower RMSE;
 *   * p-values lie in [0, 1].
 *
 * Usage (point forecasts, squared-error loss):
 *   node check_model_test.ts data.csv --truth y --models M1,M2,M3
 *
 * To also lock the RMSE against a reference:
 *   node check_model_test.ts data.csv --truth y --models M1,M2,M3 \
 *       --expect-rmse 1.1486,0.5250,0.6396
 *
 * Exits nonzero if any check fails.
 */

import { readFileSync } from "node:fs";
import { modelTest, parseCsv } from "./model_test.ts";

const TOL = 1e-10;

function parseFlags(argv: string[]): Map<string, string> {
  const out = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (!tok.startsWith("--")) continue;
    const eq = tok.indexOf("=");
    if (eq > -1) out.set(tok.slice(2, eq), tok.slice(eq + 1));
    else out.set(tok.slice(2), argv[++i] ?? "");
  }
  return out;
}

function checkFile(
  csv: string,
  truthCol: string,
  modelCols: string[],
  expectRmse?: number[],
  tol = 1e-9,
): boolean {
  const t = parseCsv(readFileSync(csv, "utf8"));
  const res = modelTest({
    predictions: t.matrix(modelCols),
    truth: t.num(truthCol),
    names: modelCols,
  });
  const m = modelCols.length;
  const results: [string, boolean, string][] = [];
  const rec = (name: string, ok: boolean, detail = ""): void => {
    results.push([name, ok, detail]);
  };

  let anti = 0;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      anti = Math.max(anti, Math.abs(res.pmatrix[i][j] + res.pmatrix[j][i] - 1));
    }
  }
  rec("P[i][j] + P[j][i] == 1", anti < TOL, `max dev=${anti.toExponential(2)}`);
  rec("diagonal is NaN", Array.from({ length: m }, (_, i) => i).every((i) => Number.isNaN(res.pmatrix[i][i])));

  let ok = true;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      if (Math.abs(res.metric[j] - res.metric[i]) > TOL) {
        if (res.pmatrix[i][j] < 0.5 !== res.metric[j] < res.metric[i]) ok = false;
      }
    }
  }
  rec("p<0.5 iff column has lower RMSE", ok);

  let inRange = true;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      if (i === j) continue;
      const p = res.pmatrix[i][j];
      if (!(p >= 0 && p <= 1)) inRange = false;
    }
  }
  rec("p-values in [0, 1]", inRange);

  if (expectRmse) {
    const dev = Math.max(...res.metric.map((v, i) => Math.abs(v - expectRmse[i])));
    rec("RMSE matches reference", dev < tol, `max dev=${dev.toExponential(2)}`);
  }

  console.log(`file: ${csv}`);
  console.log(`  ${res.n} games, ${m} models`);
  console.log(
    `  ${res.metricLabel}: ` + modelCols.map((c, i) => `${c}=${res.metric[i].toFixed(4)}`).join(", "),
  );
  const beaten = res.significantlyBeatenByBest(0.05);
  console.log(
    `  best: ${modelCols[res.best()]}; significantly beats (5%): ${beaten.length ? beaten.join(", ") : "none"}`,
  );
  console.log("  checks:");
  let allOk = true;
  for (const [name, o, detail] of results) {
    allOk &&= o;
    console.log(`    [${o ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  }
  console.log(`  => ${allOk ? "ALL PASS" : "FAILURES PRESENT"}`);
  return allOk;
}

const USAGE = `usage: node check_model_test.ts data.csv --truth Y --models M1,M2,M3
                 [--expect-rmse 1.1,0.5,0.6] [--tol 1e-9]`;

function main(): void {
  const argv = process.argv.slice(2);
  const csv = argv[0];
  if (!csv || csv.startsWith("--")) {
    console.error(USAGE);
    process.exit(2);
  }
  const flags = parseFlags(argv.slice(1));
  const truth = flags.get("truth");
  const models = flags.get("models");
  if (!truth || !models) {
    console.error(USAGE);
    process.exit(2);
  }
  const expect = flags.get("expect-rmse");
  const ok = checkFile(
    csv,
    truth,
    models.split(",").map((s) => s.trim()),
    expect ? expect.split(",").map(Number) : undefined,
    Number(flags.get("tol") ?? 1e-9),
  );
  process.exit(ok ? 0 : 1);
}

main();
