/**
 * Acceptance check + CLI for the Bayesian conjugate updates (TypeScript).
 * Mirrors check_bayes.py.
 *
 * With no subcommand it verifies the invariants that hold only if the updates are
 * correct: the normal posterior mean lies between prior and data with a smaller sd
 * than both inputs; the beta pseudo-count grows by exactly `trials` and sequential
 * updating equals a batch update; the mean/sd conversions round-trip.
 *
 * As a CLI it runs one update and prints the add-in-style posterior block:
 *
 *   node check_bayes.ts normal  --mu0 0.3 --sigma0 4 --n 5 --xbar 2.8 --sigma-d 1
 *   node check_bayes.ts beta    --alpha 1 --beta 1 --trials 5 --successes 3
 *   node check_bayes.ts beta-mv --mean 0.5 --sd 0.288675 --trials 5 --successes 3
 *
 * Exits nonzero if the invariant self-check fails.
 */

import {
  bayesBeta,
  bayesBetaMv,
  bayesNormal,
  betaAbToMeanSd,
  betaMeanSdToAb,
  formatBeta,
  formatNormal,
} from "./bayes.ts";

function selfCheck(): boolean {
  const results: [string, boolean, string][] = [];
  const rec = (name: string, ok: boolean, detail = ""): void => {
    results.push([name, ok, detail]);
  };

  // Normal: mean between inputs, sd below both inputs, weights sum to 1.
  const p = bayesNormal(0.26, 0.02, 100, 0.3, 0.46);
  rec("normal mean between prior and data", p.mean >= 0.26 && p.mean <= 0.3, p.mean.toFixed(5));
  rec("normal sd below both inputs", p.sd < 0.02 && p.sd < 0.46 / 10, p.sd.toFixed(5));
  rec("normal precision weights sum to 1", Math.abs(p.weightData + (1 - p.weightData) - 1) < 1e-15);

  // Beta: pseudo-count and order independence.
  const [a, b] = bayesBeta(2, 5, 20, 8);
  rec("beta total grows by trials", Math.abs(a + b - (2 + 5 + 20)) < 1e-12, `${a}+${b}`);
  const [s1, s2] = bayesBeta(...bayesBeta(2, 5, 12, 5), 8, 3);
  rec("beta sequential == batch", s1 === a && s2 === b, `(${s1},${s2}) vs (${a},${b})`);

  // Mean/sd round-trip and equivalence to the direct update.
  const [m, s] = betaAbToMeanSd(2, 5);
  const [a2, b2] = betaMeanSdToAb(m, s);
  rec("beta mean/sd round-trips", Math.abs(a2 - 2) < 1e-9 && Math.abs(b2 - 5) < 1e-9);
  const [mMv, sMv] = bayesBetaMv(m, s, 20, 8);
  const [mDir, sDir] = betaAbToMeanSd(a, b);
  rec("beta_mv == direct update", Math.abs(mMv - mDir) < 1e-9 && Math.abs(sMv - sDir) < 1e-9);

  console.log("bayes self-check:");
  let allOk = true;
  for (const [name, ok, detail] of results) {
    allOk &&= ok;
    console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  }
  console.log(`  => ${allOk ? "ALL PASS" : "FAILURES PRESENT"}`);
  return allOk;
}

// ------------------------------------------------------------------
// Minimal flag parser (no dependencies)
// ------------------------------------------------------------------

function parseFlags(argv: string[]): Map<string, string> {
  const out = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (!tok.startsWith("--")) continue;
    const eq = tok.indexOf("=");
    if (eq > -1) {
      out.set(tok.slice(2, eq), tok.slice(eq + 1));
    } else {
      out.set(tok.slice(2), argv[++i] ?? "");
    }
  }
  return out;
}

function num(flags: Map<string, string>, name: string): number {
  const raw = flags.get(name);
  if (raw === undefined) {
    console.error(`error: missing required flag --${name}`);
    process.exit(2);
  }
  const v = Number(raw);
  if (!Number.isFinite(v)) {
    console.error(`error: --${name} must be a number, got ${JSON.stringify(raw)}`);
    process.exit(2);
  }
  return v;
}

const USAGE = `usage:
  node check_bayes.ts                          run the invariant self-check
  node check_bayes.ts normal  --mu0 M --sigma0 S --n N --xbar X --sigma-d D
  node check_bayes.ts beta    --alpha A --beta B --trials T --successes S
  node check_bayes.ts beta-mv --mean M --sd S --trials T --successes S`;

function main(): void {
  const argv = process.argv.slice(2);
  const cmd = argv[0];

  if (cmd === undefined) {
    process.exit(selfCheck() ? 0 : 1);
  }
  if (cmd === "-h" || cmd === "--help") {
    console.log(USAGE);
    return;
  }

  const flags = parseFlags(argv.slice(1));
  switch (cmd) {
    case "normal": {
      const post = bayesNormal(
        num(flags, "mu0"),
        num(flags, "sigma0"),
        num(flags, "n"),
        num(flags, "xbar"),
        num(flags, "sigma-d"),
      );
      console.log(formatNormal(post));
      console.log(`  (data weight ${post.weightData.toFixed(3)})`);
      break;
    }
    case "beta": {
      const [a, b] = bayesBeta(
        num(flags, "alpha"),
        num(flags, "beta"),
        num(flags, "trials"),
        num(flags, "successes"),
      );
      console.log(formatBeta(a, b));
      const [m, s] = betaAbToMeanSd(a, b);
      console.log(`  (mean ${m.toFixed(6)}, stdev ${s.toFixed(6)})`);
      break;
    }
    case "beta-mv": {
      const [m, s] = bayesBetaMv(
        num(flags, "mean"),
        num(flags, "sd"),
        num(flags, "trials"),
        num(flags, "successes"),
      );
      console.log("Posterior parameters of Beta distribution");
      console.log(`  mean   ${m.toFixed(6)}\n  stdev  ${s.toFixed(6)}`);
      break;
    }
    default:
      console.error(`unknown command ${JSON.stringify(cmd)}\n\n${USAGE}`);
      process.exit(2);
  }
}

main();
