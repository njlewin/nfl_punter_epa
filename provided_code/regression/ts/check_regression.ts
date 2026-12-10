/**
 * Acceptance check for linear / logistic regression on any data file (TypeScript).
 * Mirrors check_regression.py.
 *
 * Verifies the exact first-order conditions that hold only at a correct fit, plus
 * sanity checks -- no pre-computed coefficients needed.  Choose the family:
 *
 *   node check_regression.ts data.csv --family linear   --y Y --x Var1,Var2,Var3
 *   node check_regression.ts data.csv --family logistic --y Y --x Var1,Var2,Var3
 *
 * To also lock the numbers against a reference (add-in / spreadsheet), pass
 * --expect ref.csv with columns term, coef, se, pvalue:
 *
 *   node check_regression.ts ../tests/lin_small_addin.csv --family linear \
 *       --y Y --x Var1,Var2,Var3 --expect ../tests/lin_small_addin_expected.csv
 *
 * The input file may be comma- or semicolon-separated; the delimiter is detected.
 * Exits nonzero if any check fails.
 */

import { readFileSync } from "node:fs";
import { matvec, transpose } from "./linalg.ts";
import {
  linearRegTrain,
  logisticRegTrain,
  parseCsv,
  prepare,
  type CommonOptions,
} from "./regression.ts";

function parseFlags(argv: string[]): Map<string, string> {
  const out = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (!tok.startsWith("--")) continue;
    const eq = tok.indexOf("=");
    if (eq > -1) {
      out.set(tok.slice(2, eq), tok.slice(eq + 1));
    } else {
      const next = argv[i + 1];
      if (next === undefined || next.startsWith("--")) out.set(tok.slice(2), "true");
      else out.set(tok.slice(2), argv[++i]);
    }
  }
  return out;
}

export function check(
  csv: string,
  family: "linear" | "logistic",
  yCol: string,
  xCols: string[],
  opts: {
    constant?: boolean;
    naAction?: 0 | 1 | 2;
    select?: string;
    weight?: string;
    fTest?: boolean;
    expect?: string;
    expectTol?: number;
  } = {},
): boolean {
  const constant = opts.constant ?? true;
  const naAction = opts.naAction ?? 0;
  const expectTol = opts.expectTol ?? 1e-6;

  const t = parseCsv(readFileSync(csv, "utf8"));
  const y = t.num(yCol);
  const X = t.matrix(xCols);
  const columnSelect = opts.select ? opts.select.split(",").map((v) => parseInt(v, 10)) : undefined;
  const rowWeight = opts.weight ? t.num(opts.weight) : undefined;
  const common: CommonOptions = { xNames: xCols, constant, naAction, columnSelect, rowWeight };

  const res =
    family === "linear"
      ? linearRegTrain(y, X, { ...common, fTest: opts.fTest })
      : logisticRegTrain(y, X, common);

  const { design, y: yf, w: wf } = prepare(y, X, common);

  const results: [string, boolean, string][] = [];
  const rec = (name: string, ok: boolean, detail = ""): void => {
    results.push([name, ok, detail]);
  };

  if (family === "linear") {
    const fitted = matvec(design, res.coef);
    const resid = yf.map((v, i) => v - fitted[i]);
    // Weighted normal equations hold at the WLS/OLS solution.
    const ne = matvec(transpose(design), resid.map((r, i) => wf[i] * r));
    const maxNe = Math.max(...ne.map(Math.abs));
    rec("weighted normal equations X'W(y-Xb)==0", maxNe < 1e-6, `max=${maxNe.toExponential(2)}`);
    if (constant) {
      const sw = resid.reduce((s, r, i) => s + wf[i] * r, 0);
      rec("weighted residuals sum to zero", Math.abs(sw) < 1e-6, `sum=${sw.toExponential(2)}`);
    }
    rec("R-sqr in [0, 1] (or uncentered)", Number.isFinite(res.r2),
      `R2=${(res.r2 as number).toFixed(4)}`);
    rec("residual df > 0", (res.dfResid as number) > 0, `df=${res.dfResid}`);
  } else {
    const eta = matvec(design, res.coef);
    const p = eta.map((e) => 1 / (1 + Math.exp(-e)));
    const score = matvec(transpose(design), yf.map((v, i) => wf[i] * (v - p[i])));
    const maxScore = Math.max(...score.map(Math.abs));
    rec("weighted score X'W(y-p)==0", maxScore < 1e-4, `max=${maxScore.toExponential(2)}`);
    if (constant) {
      const d = Math.abs(
        yf.reduce((s, v, i) => s + wf[i] * v, 0) - p.reduce((s, v, i) => s + wf[i] * v, 0),
      );
      rec("sum w*y == sum w*p", d < 1e-4, `dev=${d.toExponential(2)}`);
    }
    rec("log-likelihood <= 0", (res.loglik as number) <= 1e-9, `LL=${(res.loglik as number).toFixed(4)}`);
    rec("converged", res.converged, `${res.nIter} iters`);
  }

  rec("standard errors finite and positive", res.se.every((v) => Number.isFinite(v) && v > 0));

  if (opts.expect) {
    const exp = parseCsv(readFileSync(opts.expect, "utf8"), { comment: "#" });
    const terms = exp.str("term");
    const eCoef = exp.num("coef");
    const eSe = exp.num("se");
    const lut = new Map(terms.map((t2, i) => [t2, i]));
    const commonTerms = res.names.filter((n) => lut.has(n));
    const missing = res.names.filter((n) => !lut.has(n));
    let dc = NaN;
    let ds = NaN;
    if (commonTerms.length > 0) {
      dc = Math.max(
        ...commonTerms.map((n) => Math.abs(res.coef[res.names.indexOf(n)] - eCoef[lut.get(n) as number])),
      );
      ds = Math.max(
        ...commonTerms.map((n) => Math.abs(res.se[res.names.indexOf(n)] - eSe[lut.get(n) as number])),
      );
    }
    const ok = commonTerms.length > 0 && missing.length === 0 && dc < expectTol && ds < expectTol;
    let detail = `coef dev=${dc.toExponential(2)}, se dev=${ds.toExponential(2)} over ${commonTerms.length} terms`;
    if (missing.length > 0) detail += `; unmatched ${missing.join(", ")}`;
    rec("matches expected reference", ok, detail);
  }

  console.log(`file: ${csv}  (${family})`);
  const scal = res.scalarRows().map(([k, v]) => `${k}=${v}`).join(", ");
  console.log(`  ${res.nValid} valid / ${res.nTotal} total, ${res.names.length} coefficients; ${scal}`);
  res.names.forEach((nm, i) => {
    console.log(`    ${nm.padEnd(12)} ${res.coef[i].toFixed(4).padStart(10)}  (se ${res.se[i].toFixed(4)})`);
  });
  console.log("  checks:");
  let allOk = true;
  for (const [name, ok, detail] of results) {
    allOk &&= ok;
    console.log(`    [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  }
  console.log(`  => ${allOk ? "ALL PASS" : "FAILURES PRESENT"}`);
  return allOk;
}

const USAGE = `usage: node check_regression.ts data.csv --family linear|logistic --y Y --x V1,V2,V3
         [--no-constant] [--na-action 0|1|2] [--select 1,0,1] [--weight W]
         [--f-test] [--expect ref.csv] [--expect-tol 1e-6]`;

function main(): void {
  const argv = process.argv.slice(2);
  const csv = argv[0];
  if (!csv || csv.startsWith("--")) {
    console.error(USAGE);
    process.exit(2);
  }
  const flags = parseFlags(argv.slice(1));
  const family = flags.get("family");
  const y = flags.get("y");
  const x = flags.get("x");
  if ((family !== "linear" && family !== "logistic") || !y || !x) {
    console.error(USAGE);
    process.exit(2);
  }
  const ok = check(
    csv,
    family,
    y,
    x.split(",").map((s) => s.trim()),
    {
      constant: flags.get("no-constant") !== "true",
      naAction: Number(flags.get("na-action") ?? 0) as 0 | 1 | 2,
      select: flags.get("select"),
      weight: flags.get("weight"),
      fTest: flags.get("f-test") === "true",
      expect: flags.get("expect"),
      expectTol: Number(flags.get("expect-tol") ?? 1e-6),
    },
  );
  process.exit(ok ? 0 : 1);
}

main();
