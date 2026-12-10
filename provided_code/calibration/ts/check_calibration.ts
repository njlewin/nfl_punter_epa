/**
 * Acceptance check + CLI for binned statistics / calibration (TypeScript).
 * Mirrors check_calibration.py.
 *
 * Verifies the invariants that hold only if the binning and SE are correct -- no
 * pre-computed table needed:
 *
 *   * counts sum to the number of (included, non-missing) rows;
 *   * the count-weighted mean of the per-bin means equals the overall mean;
 *   * for a 0/1 outcome, Stderr Actual == mult * sqrt(w(1-w)/n);
 *   * bin edges are strictly increasing.
 *
 * Usage:
 *   node check_calibration.ts data.csv --pred p --actual y [--include c]
 *                             [--bins 10] [--method equal_width|equal_count]
 *
 * To lock the table against a reference (e.g. the add-in), pass --expect ref.csv
 * with columns Bin, Count, Avg Predicted, Avg Actual, Stderr Actual.
 *
 * To write the plot, pass --out cal.svg (add --compare for several bucketings).
 *
 * Exits nonzero if any check fails.
 */

import { readFileSync, writeFileSync } from "node:fs";
import {
  binEdges,
  binnedStats,
  calibrationSvg,
  compareBucketingsSvg,
  formatStats,
  parseCsv,
  statsToCsv,
  type BinMethod,
  type Kind,
  type Style,
} from "./calibration.ts";

const TOL = 1e-9;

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
      // Support boolean flags with no value (e.g. --compare).
      if (next === undefined || next.startsWith("--")) out.set(tok.slice(2), "true");
      else out.set(tok.slice(2), argv[++i]);
    }
  }
  return out;
}

interface CheckOpts {
  bins: number;
  method: BinMethod;
  stderrMult: number;
  expect?: string;
  tol: number;
}

function checkFile(
  csv: string,
  predCol: string,
  actualCol: string,
  includeCol: string | undefined,
  opts: CheckOpts,
): { ok: boolean; stats: ReturnType<typeof binnedStats> } {
  const t = parseCsv(readFileSync(csv, "utf8"));
  const p = t.num(predCol);
  const a = t.num(actualCol);
  const include = includeCol ? t.num(includeCol) : undefined;
  const st = binnedStats(p, a, {
    bins: opts.bins,
    method: opts.method,
    include,
    stderrMult: opts.stderrMult,
  });

  // Rows actually used.
  const usedP: number[] = [];
  const usedA: number[] = [];
  for (let i = 0; i < p.length; i++) {
    if (Number.isNaN(p[i]) || Number.isNaN(a[i])) continue;
    if (include && !(include[i] > 0)) continue;
    usedP.push(p[i]);
    usedA.push(a[i]);
  }

  const results: [string, boolean, string][] = [];
  const rec = (name: string, ok: boolean, detail = ""): void => {
    results.push([name, ok, detail]);
  };

  const total = st.reduce((s, r) => s + r.Count, 0);
  rec("counts sum to rows used", total === usedP.length, `${total} vs ${usedP.length}`);

  const nz = st.filter((r) => r.Count > 0);
  const wmean = nz.reduce((s, r) => s + r.Count * r["Avg Actual"], 0) / nz.reduce((s, r) => s + r.Count, 0);
  const overall = usedA.reduce((s, v) => s + v, 0) / usedA.length;
  rec("count-weighted mean of bin means == overall mean", Math.abs(wmean - overall) < TOL,
    `${wmean.toFixed(6)} vs ${overall.toFixed(6)}`);

  const isBinary = usedA.every((v) => v === 0 || v === 1);
  if (isBinary) {
    const dev = Math.max(
      ...nz.map((r) => {
        const w = r["Avg Actual"];
        const exp = opts.stderrMult * Math.sqrt((w * (1 - w)) / r.Count);
        return Math.abs((r["Stderr Actual"] as number) - exp);
      }),
    );
    rec("Stderr Actual == mult*sqrt(w(1-w)/n) (binary)", dev < TOL, `max dev=${dev.toExponential(2)}`);
  }

  const edges = binEdges(usedP, { bins: opts.bins, method: opts.method });
  rec("bin edges strictly increasing", edges.every((v, i) => i === 0 || v > edges[i - 1]));

  if (opts.expect) {
    const exp = parseCsv(readFileSync(opts.expect, "utf8"));
    const m = Math.min(exp.rows.length, st.length);
    const eCount = exp.num("Count");
    const eP = exp.num("Avg Predicted");
    const eA = exp.num("Avg Actual");
    const eS = exp.num("Stderr Actual");
    let dc = 0;
    let dp = 0;
    let da = 0;
    let ds = 0;
    for (let i = 0; i < m; i++) {
      dc = Math.max(dc, Math.abs(st[i].Count - eCount[i]));
      dp = Math.max(dp, Math.abs(st[i]["Avg Predicted"] - eP[i]));
      da = Math.max(da, Math.abs(st[i]["Avg Actual"] - eA[i]));
      ds = Math.max(ds, Math.abs((st[i]["Stderr Actual"] as number) - eS[i]));
    }
    rec("matches expected table", dc === 0 && dp < opts.tol && da < opts.tol && ds < opts.tol,
      `count dev=${dc.toFixed(0)}, pred=${dp.toExponential(2)}, act=${da.toExponential(2)}, se=${ds.toExponential(2)}`);
  }

  console.log(`file: ${csv}  (${opts.method}, ${opts.bins} bins)`);
  console.log(formatStats(st));
  console.log("  checks:");
  let allOk = true;
  for (const [name, ok, detail] of results) {
    allOk &&= ok;
    console.log(`    [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  }
  console.log(`  => ${allOk ? "ALL PASS" : "FAILURES PRESENT"}`);
  return { ok: allOk, stats: st };
}

const USAGE = `usage: node check_calibration.ts data.csv --pred P --actual Y [--include C]
         [--bins 10] [--method equal_width|equal_count] [--kind probability|margin]
         [--style course|default] [--mult 2] [--expect ref.csv] [--tol 1e-9]
         [--out cal.svg] [--compare] [--stats-out table.csv]`;

function main(): void {
  const argv = process.argv.slice(2);
  const csv = argv[0];
  if (!csv || csv.startsWith("--")) {
    console.error(USAGE);
    process.exit(2);
  }
  const flags = parseFlags(argv.slice(1));
  const pred = flags.get("pred");
  const actual = flags.get("actual");
  if (!pred || !actual) {
    console.error(USAGE);
    process.exit(2);
  }
  const bins = Number(flags.get("bins") ?? 10);
  const method = (flags.get("method") ?? "equal_width") as BinMethod;
  const stderrMult = Number(flags.get("mult") ?? 2);

  const { ok, stats } = checkFile(csv, pred, actual, flags.get("include"), {
    bins,
    method,
    stderrMult,
    expect: flags.get("expect"),
    tol: Number(flags.get("tol") ?? 1e-9),
  });

  const statsOut = flags.get("stats-out");
  if (statsOut) {
    writeFileSync(statsOut, statsToCsv(stats));
    console.log(`\nwrote ${statsOut}`);
  }

  const out = flags.get("out");
  if (out) {
    const t = parseCsv(readFileSync(csv, "utf8"));
    const p = t.num(pred);
    const a = t.num(actual);
    const kind = (flags.get("kind") ?? "probability") as Kind;
    const style = (flags.get("style") ?? "course") as Style;
    const svg = flags.get("compare")
      ? compareBucketingsSvg(p, a, undefined, { style, kind, stderrMult }).svg
      : calibrationSvg(p, a, { bins, method, style, kind, stderrMult }).svg;
    writeFileSync(out, svg);
    console.log(`wrote ${out}`);
  }

  process.exit(ok ? 0 : 1);
}

main();
