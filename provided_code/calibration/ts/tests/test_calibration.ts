/**
 * Tests for the calibration skill (TypeScript).  Run: node tests/test_calibration.ts
 * (exits nonzero on failure).  Mirrors tests/test_calibration.py and reads the SAME
 * fixture CSVs from ../../tests/, so both languages are checked against one source
 * of golden truth.
 *
 * GOLDEN: reproduce the BA.Binned_stats table exactly (Bin / Count / Avg Predicted /
 * Avg Actual / Stderr Actual) from the add-in sheet fixture.
 *
 * INVARIANTS + LARGE: equal-count bins hold ~equal counts on tie-free data and
 * cover all rows; counts sum to N; the count-weighted mean of the bin means equals
 * the overall mean; the binary SE equals 2*sqrt(w(1-w)/n).  On a large simulated
 * sample, a well-calibrated model sits within 2 SE of the diagonal in most bins
 * while a miscalibrated one does not.
 *
 * SVG SMOKE: the plotting functions emit well-formed SVG with one marker per
 * non-empty bin, in both styles and both kinds.
 */

import { readFileSync } from "node:fs";
import {
  binEdges,
  binnedStats,
  sniffSep,
  calibrationPanelsSvg,
  calibrationSvg,
  compareBucketingsSvg,
  formatStats,
  parseCsv,
  statsToCsv,
} from "../calibration.ts";

const FAILS: string[] = [];
const HERE = new URL(".", import.meta.url).pathname;
const FIX = `${HERE}../../tests/`;

function check(name: string, ok: boolean, detail = ""): void {
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) FAILS.push(name);
}

/** Deterministic RNG (mulberry32) so simulated cases are reproducible. */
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
// 1. Golden: reproduce BA.Binned_stats
// ------------------------------------------------------------------

function testBinnedStatsGolden(): void {
  console.log("binned stats golden (BA.Binned_stats sheet):");
  const t = parseCsv(readFileSync(`${FIX}binned_stats_2000.csv`, "utf8"));
  const exp = parseCsv(readFileSync(`${FIX}binned_stats_expected.csv`, "utf8"));
  const st = binnedStats(t.num("predicted"), t.num("actual"), {
    bins: 10,
    method: "equal_width",
    include: t.num("include"),
    stderr: true,
    stderrMult: 2,
    ddof: 0,
  });

  const expBins = exp.rows.map((r) => r[exp.columns.indexOf("Bin")]);
  const gotBins = st.map((r) => r.Bin);
  check("bin labels match", JSON.stringify(gotBins) === JSON.stringify(expBins),
    `${gotBins.slice(0, 2).join(", ")}...`);

  const expCount = exp.num("Count");
  check("counts match", st.every((r, i) => r.Count === expCount[i]),
    `[${st.map((r) => r.Count).join(", ")}]`);

  const dev = (col: keyof typeof st[0], expCol: string): number => {
    const e = exp.num(expCol);
    return Math.max(...st.map((r, i) => Math.abs((r[col] as number) - e[i])));
  };
  const dp = dev("Avg Predicted", "Avg Predicted");
  check("avg predicted matches", dp < 1e-12, `max dev=${dp.toExponential(2)}`);
  const da = dev("Avg Actual", "Avg Actual");
  check("avg actual matches", da < 1e-12, `max dev=${da.toExponential(2)}`);
  const ds = dev("Stderr Actual", "Stderr Actual");
  check("stderr actual (2xSE) matches", ds < 1e-12, `max dev=${ds.toExponential(2)}`);
}

// ------------------------------------------------------------------
// 2. SE formula and binning invariants
// ------------------------------------------------------------------

function testInvariants(): void {
  console.log("SE formula + binning invariants:");
  const t = parseCsv(readFileSync(`${FIX}binned_stats_2000.csv`, "utf8"));
  const inc = t.num("include");
  const p: number[] = [];
  const a: number[] = [];
  t.num("predicted").forEach((v, i) => {
    if (inc[i] > 0) {
      p.push(v);
      a.push(t.num("actual")[i]);
    }
  });

  const st = binnedStats(p, a, { bins: 10, method: "equal_width" });
  const seDev = Math.max(
    ...st.map((r) => {
      const w = r["Avg Actual"];
      const expected = 2 * Math.sqrt((w * (1 - w)) / r.Count);
      return Math.abs((r["Stderr Actual"] as number) - expected);
    }),
  );
  check("2xSE == 2*sqrt(w(1-w)/n)", seDev < 1e-12, `max dev=${seDev.toExponential(2)}`);

  const total = st.reduce((s, r) => s + r.Count, 0);
  check("counts sum to N", total === p.length, `${total} vs ${p.length}`);

  const wmean = st.reduce((s, r) => s + r.Count * r["Avg Actual"], 0) / total;
  const overall = a.reduce((s, v) => s + v, 0) / a.length;
  check("count-weighted mean of bin means == overall mean", Math.abs(wmean - overall) < 1e-12,
    `${wmean.toFixed(6)} vs ${overall.toFixed(6)}`);

  // equal_count holds ~equal counts, but only on tie-free data (identical values
  // cannot be split).  The sheet data is capped at 0.01/0.99 with many ties.
  const r1 = mulberry32(0);
  const r2 = mulberry32(1);
  const cont = Array.from({ length: 5000 }, () => r1());
  const ay = cont.map((q) => (r2() < q ? 1 : 0));
  const stq = binnedStats(cont, ay, { bins: 10, method: "equal_count" });
  const counts = stq.map((r) => r.Count);
  const spread = Math.max(...counts) - Math.min(...counts);
  check("equal_count bins ~equal size (tie-free)", spread <= 2,
    `counts ${Math.min(...counts)}-${Math.max(...counts)}`);
  check("equal_count counts sum to N", counts.reduce((s, v) => s + v, 0) === cont.length);

  const stTie = binnedStats(p, a, { bins: 10, method: "equal_count" });
  check("equal_count with ties still covers all rows",
    stTie.reduce((s, r) => s + r.Count, 0) === p.length);

  const e = binEdges(p, { bins: 10, method: "equal_count" });
  check("edges strictly increasing", e.every((v, i) => i === 0 || v > e[i - 1]));
  check("edges cover data", e[0] <= Math.min(...p) && e[e.length - 1] >= Math.max(...p));
}

// ------------------------------------------------------------------
// 3. Large: calibration detects mis/well-calibrated models
// ------------------------------------------------------------------

function testLargeRecovery(): void {
  console.log("large simulated calibration:");
  const rand = mulberry32(20260714);
  const N = 20000;
  const q: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < N; i++) {
    const qi = 0.02 + rand() * 0.96;
    q.push(qi);
    y.push(rand() < qi ? 1 : 0);
  }
  const pB = q;
  const pA = q.map((qi) => Math.min(Math.max(0.5 + 0.6 * (qi - 0.5), 0), 1));

  const offBins = (pred: number[]): number[] => {
    const st = binnedStats(pred, y, { bins: 10, method: "equal_width" });
    return st.map((r) => Math.abs(r["Avg Actual"] - r["Avg Predicted"]) / ((r["Stderr Actual"] as number) / 2));
  };
  const offB = offBins(pB);
  const fracB = offB.filter((v) => v <= 2).length / offB.length;
  check("well-calibrated: most bins within 2 SE", fracB >= 0.8, `${(fracB * 100).toFixed(0)}% within 2 SE`);

  const offA = offBins(pA);
  const beyond = offA.filter((v) => v > 2).length;
  check("miscalibrated: several bins beyond 2 SE", beyond >= 2, `${beyond} bins beyond 2 SE`);
}

// ------------------------------------------------------------------
// 4. SVG smoke tests
// ------------------------------------------------------------------

function testSvg(): void {
  console.log("SVG smoke tests:");
  const rand = mulberry32(1);
  const q: number[] = [];
  const y: number[] = [];
  for (let i = 0; i < 3000; i++) {
    const qi = 0.05 + rand() * 0.9;
    q.push(qi);
    y.push(rand() < qi ? 1 : 0);
  }

  const { svg, stats } = calibrationSvg(q, y, { bins: 10, style: "course", kind: "probability" });
  check("SVG is well-formed", svg.startsWith("<svg") && svg.trim().endsWith("</svg>"));
  const markers = (svg.match(/<circle /g) ?? []).length;
  const nonEmpty = stats.filter((r) => r.Count > 0).length;
  // One marker per non-empty bin, plus one legend swatch.
  check("one marker per non-empty bin (+legend)", markers === nonEmpty + 1,
    `${markers} circles, ${nonEmpty} bins`);
  check("45-degree line present", svg.includes('stroke-dasharray="5,4"'));
  check("error bars present", (svg.match(/<line /g) ?? []).length > nonEmpty);

  const def = calibrationSvg(q, y, { style: "default" });
  check("default style uses diamonds + solid red diagonal",
    def.svg.includes("<polygon") && def.svg.includes('stroke="red"'));

  const panels = calibrationPanelsSvg({ "Model A": q, "Model B": q }, y, { bins: 10 });
  check("panels: one stats table per model",
    Object.keys(panels.stats).length === 2 && panels.svg.includes("Model A") && panels.svg.includes("Model B"));

  const cmp = compareBucketingsSvg(q, y);
  check("compare: 4 default bucketings", Object.keys(cmp.stats).length === 4);
  check("compare labels rendered", cmp.svg.includes("equal_width, 10 bins") && cmp.svg.includes("equal_count, 15 bins"));

  // margin kind
  const pm = Array.from({ length: 3000 }, () => (rand() - 0.5) * 20);
  const am = pm.map((v) => v + (rand() - 0.5) * 30);
  const mg = calibrationSvg(pm, am, { bins: 8, method: "equal_count", kind: "margin" });
  check("margin kind produces stats and SVG",
    mg.stats.reduce((s, r) => s + r.Count, 0) === pm.length && mg.svg.startsWith("<svg"));
}

// ------------------------------------------------------------------
// 5. Table formatting / CSV round-trip
// ------------------------------------------------------------------

function testTables(): void {
  console.log("table output:");
  const t = parseCsv(readFileSync(`${FIX}binned_stats_2000.csv`, "utf8"));
  const st = binnedStats(t.num("predicted"), t.num("actual"), { include: t.num("include") });
  const txt = formatStats(st);
  check("formatStats has header + one line per bin", txt.split("\n").length === st.length + 1);
  const csv = statsToCsv(st);
  check("statsToCsv header matches add-in columns",
    csv.split("\n")[0] === "Bin,Count,Avg Predicted,Avg Actual,Stderr Actual", csv.split("\n")[0]);
  check("statsToCsv has one row per bin", csv.trim().split("\n").length === st.length + 1);
}

// ------------------------------------------------------------------
// Delimiter detection
// ------------------------------------------------------------------

function testDelimiterDetection(): void {
  console.log("delimiter detection:");
  const commaText = readFileSync(`${FIX}binned_stats_2000.csv`, "utf8");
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
  testBinnedStatsGolden();
  testInvariants();
  testLargeRecovery();
  testSvg();
  testTables();
  testDelimiterDetection();
  console.log();
  if (FAILS.length > 0) {
    console.log(`FAILURES: ${FAILS.length} -> ${JSON.stringify(FAILS)}`);
    process.exit(1);
  }
  console.log("ALL TESTS PASSED");
}

main();
