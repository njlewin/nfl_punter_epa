/**
 * Tests for the bayes skill (TypeScript).  Run: node tests/test_bayes.ts
 * (exits nonzero on failure).  Mirrors tests/test_bayes.py case for case.
 *
 * GOLDEN cases take their expected numbers from the BA_bayes add-in sheet, so they
 * are correct independently of this code:
 *
 *   normal   bayesNormal(0.3, 4, 5, 2.8, 1)     -> (2.769135802469136, 0.4444444444444444)
 *   beta     bayesBeta(1, 1, 5, 3)              -> (4, 3)
 *   betaMv   bayesBetaMv(0.5, 0.288675..., 5, 3)-> (0.5714285714285714, 0.1749635530559413)
 *
 * PROPERTY cases check the guarantees stated in the notes: the normal posterior
 * mean lies between prior and data and its sd is smaller than both inputs; the
 * beta mean/sd round-trips and agrees with the direct (alpha, beta) update;
 * limiting behavior (n=0, huge n, diffuse prior) is correct; sequential updating
 * equals a single batch update.
 */

import {
  bayesBeta,
  bayesBetaMv,
  bayesNormal,
  bayesNormalArray,
  betaAbToMeanSd,
  betaMeanSdToAb,
} from "../bayes.ts";

const FAILS: string[] = [];

function check(name: string, ok: boolean, detail = ""): void {
  console.log(`  [${ok ? "PASS" : "FAIL"}] ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) FAILS.push(name);
}

// ------------------------------------------------------------------
// Golden: reproduce the add-in sheet
// ------------------------------------------------------------------

function testNormalGolden(): void {
  console.log("normal-normal golden (BA.Bayes_normal):");
  const post = bayesNormal(0.3, 4, 5, 2.8, 1);
  check("mu* matches add-in", Math.abs(post.mean - 2.769135802469136) < 1e-12, post.mean.toPrecision(16));
  check("sigma* matches add-in", Math.abs(post.sd - 0.4444444444444444) < 1e-12, post.sd.toPrecision(16));
}

function testBetaGolden(): void {
  console.log("beta-binomial golden (BA.Bayes_beta):");
  const [a, b] = bayesBeta(1, 1, 5, 3);
  check("alpha* == 4", a === 4, String(a));
  check("beta* == 3", b === 3, String(b));
}

function testBetaMvGolden(): void {
  console.log("beta mean/sd golden (BA.Bayes_beta_mv):");
  // sd of Beta(1,1) = sqrt(1*1/((1+1)^2*(1+1+1))) = 0.288675...
  const sd = Math.sqrt((1 * 1) / ((1 + 1) ** 2 * (1 + 1 + 1)));
  const [m, s] = bayesBetaMv(0.5, sd, 5, 3);
  check("mean* matches add-in", Math.abs(m - 0.5714285714285714) < 1e-12, m.toPrecision(16));
  check("sd* matches add-in", Math.abs(s - 0.1749635530559413) < 1e-12, s.toPrecision(16));
  const [a0, b0] = betaMeanSdToAb(0.5, sd);
  check(
    "mean/sd -> (alpha,beta) recovers Beta(1,1)",
    Math.abs(a0 - 1) < 1e-9 && Math.abs(b0 - 1) < 1e-9,
    `(${a0.toFixed(6)}, ${b0.toFixed(6)})`,
  );
}

// ------------------------------------------------------------------
// Properties: normal
// ------------------------------------------------------------------

function testNormalProperties(): void {
  console.log("normal-normal properties:");
  const [mu0, sigma0, n, xbar, sigmaD] = [0.26, 0.02, 100, 0.3, 0.46];
  const post = bayesNormal(mu0, sigma0, n, xbar, sigmaD);

  check(
    "posterior mean between prior and data",
    mu0 <= post.mean && post.mean <= xbar,
    `${mu0} <= ${post.mean.toFixed(4)} <= ${xbar}`,
  );
  const seData = sigmaD / Math.sqrt(n);
  check(
    "posterior sd < prior sd and < data SE",
    post.sd < sigma0 && post.sd < seData,
    `sd*=${post.sd.toFixed(5)}, sigma0=${sigma0}, SE=${seData.toFixed(5)}`,
  );

  const p0 = bayesNormal(mu0, sigma0, 0, xbar, sigmaD);
  check(
    "n=0 -> posterior == prior",
    Math.abs(p0.mean - mu0) < 1e-12 && Math.abs(p0.sd - sigma0) < 1e-12,
  );

  const big = bayesNormal(mu0, sigma0, 1e8, xbar, sigmaD);
  check("n->inf -> mean ~ xbar", Math.abs(big.mean - xbar) < 1e-3, big.mean.toFixed(5));
  check("n->inf -> sd ~ data SE", Math.abs(big.sd - sigmaD / Math.sqrt(1e8)) < 1e-9);

  const diffuse = bayesNormal(mu0, 1e6, n, xbar, sigmaD);
  check("diffuse prior -> mean ~ xbar", Math.abs(diffuse.mean - xbar) < 1e-3, diffuse.mean.toFixed(5));

  const sym = bayesNormal(0, 1, 1, 1, 1); // prior precision = data precision = 1
  check("equal precision -> midpoint mean", Math.abs(sym.mean - 0.5) < 1e-12, String(sym.mean));
  check("weight_data == 0.5 at equal precision", Math.abs(sym.weightData - 0.5) < 1e-12);
}

// ------------------------------------------------------------------
// Properties: beta
// ------------------------------------------------------------------

function testBetaProperties(): void {
  console.log("beta-binomial properties:");
  for (const [a, b] of [[2, 5], [10, 3], [1, 1], [0.5, 0.5]] as [number, number][]) {
    const [m, s] = betaAbToMeanSd(a, b);
    const [a2, b2] = betaMeanSdToAb(m, s);
    check(
      `round-trip Beta(${a},${b})`,
      Math.abs(a - a2) < 1e-9 && Math.abs(b - b2) < 1e-9,
      `-> (${a2.toFixed(6)}, ${b2.toFixed(6)})`,
    );
  }

  const [a, b, trials, succ] = [2, 5, 20, 8];
  const [aPost, bPost] = bayesBeta(a, b, trials, succ);
  const [mDirect, sDirect] = betaAbToMeanSd(aPost, bPost);
  const [mPre, sPre] = betaAbToMeanSd(a, b);
  const [mMv, sMv] = bayesBetaMv(mPre, sPre, trials, succ);
  check(
    "beta_mv == direct (alpha,beta) update",
    Math.abs(mMv - mDirect) < 1e-9 && Math.abs(sMv - sDirect) < 1e-9,
    `(${mMv.toFixed(6)},${sMv.toFixed(6)}) vs (${mDirect.toFixed(6)},${sDirect.toFixed(6)})`,
  );

  const priorMean = a / (a + b);
  const obsRate = succ / trials;
  check(
    "posterior mean between prior mean and data rate",
    Math.min(priorMean, obsRate) <= mDirect && mDirect <= Math.max(priorMean, obsRate),
    `${priorMean.toFixed(3)} .. ${mDirect.toFixed(3)} .. ${obsRate.toFixed(3)}`,
  );

  check(
    "alpha*+beta* == alpha+beta+trials",
    Math.abs(aPost + bPost - (a + b + trials)) < 1e-12,
  );

  const [a1, b1] = bayesBeta(a, b, 12, 5);
  const [a2, b2] = bayesBeta(a1, b1, 8, 3);
  check(
    "sequential update == batch update",
    a2 === aPost && b2 === bPost,
    `seq (${a2},${b2}) vs batch (${aPost},${bPost})`,
  );
}

// ------------------------------------------------------------------
// Vectorized helper
// ------------------------------------------------------------------

function testArray(): void {
  console.log("vectorized normal update:");
  const nArr = [10, 50, 200];
  const xbarArr = [0.4, 0.1, -0.2];
  const sdArr = [0.7, 1.0, 1.2];
  const out = bayesNormalArray(0, 0.118, nArr, xbarArr, sdArr);
  check("array update returns one result per row", out.mean.length === 3 && out.sd.length === 3);
  let matches = true;
  for (let i = 0; i < 3; i++) {
    const one = bayesNormal(0, 0.118, nArr[i], xbarArr[i], sdArr[i]);
    if (Math.abs(one.mean - out.mean[i]) > 1e-12 || Math.abs(one.sd - out.sd[i]) > 1e-12) {
      matches = false;
    }
  }
  check("array update == scalar update row by row", matches);
  check(
    "scalars broadcast against arrays",
    bayesNormalArray(0, 0.118, 10, xbarArr, 1.0).mean.length === 3,
  );
}

// ------------------------------------------------------------------
// Input validation
// ------------------------------------------------------------------

function testValidation(): void {
  console.log("input validation:");
  const raises = (fn: () => unknown): boolean => {
    try {
      fn();
      return false;
    } catch {
      return true;
    }
  };
  check("sigma0 <= 0 rejected", raises(() => bayesNormal(0, 0, 5, 1, 1)));
  check("sigmaD <= 0 rejected", raises(() => bayesNormal(0, 1, 5, 1, 0)));
  check("successes > trials rejected", raises(() => bayesBeta(1, 1, 3, 5)));
  check("alpha <= 0 rejected", raises(() => bayesBeta(0, 1, 5, 3)));
  check("sd beyond Beta bound rejected", raises(() => betaMeanSdToAb(0.5, 0.6))); // var 0.36 > 0.25
}

function main(): void {
  testNormalGolden();
  testBetaGolden();
  testBetaMvGolden();
  testNormalProperties();
  testBetaProperties();
  testArray();
  testValidation();
  console.log();
  if (FAILS.length > 0) {
    console.log(`FAILURES: ${FAILS.length} -> ${JSON.stringify(FAILS)}`);
    process.exit(1);
  }
  console.log("ALL TESTS PASSED");
}

main();
