/**
 * Bayesian conjugate updates, matching the CBS Business Analytics add-in functions
 * BA.Bayes_normal, BA.Bayes_beta, and BA.Bayes_beta_mv (Session 2 notes).
 *
 * TypeScript port of bayes.py; both produce identical numbers (verified by the
 * golden tests, which use the add-in's own values, and by a cross-check script).
 * Names are camelCase per TS convention: bayesNormal <-> bayes_normal, etc.
 *
 * Three conjugate updates:
 *
 *   NORMAL-NORMAL  (bayesNormal)
 *     Prior on an unknown mean mu is Normal(mu0, sigma0).  Data are n observations
 *     with sample mean xbar, each Normal(mu, sigmaD) with KNOWN per-observation
 *     standard deviation sigmaD.  The posterior on mu is Normal(mu*, sigma*), a
 *     precision-weighted average (precision = 1 / variance):
 *
 *         mu*    = (mu0/sigma0^2 + n*xbar/sigmaD^2) / (1/sigma0^2 + n/sigmaD^2)
 *         sigma* = sqrt( 1 / (1/sigma0^2 + n/sigmaD^2) )
 *
 *     mu* sits between mu0 and xbar, pulled toward whichever carries more
 *     precision; sigma* is smaller than both sigma0 and the data standard error
 *     sigmaD/sqrt(n).
 *
 *   BETA-BINOMIAL  (bayesBeta)
 *     Prior on a success probability is Beta(alpha, beta).  After `trials`
 *     Bernoulli trials with `successes` successes, the posterior is
 *         Beta(alpha + successes, beta + trials - successes).
 *
 *   BETA-BINOMIAL via mean/sd  (bayesBetaMv)
 *     Same update, but the Beta prior and posterior are expressed through their
 *     mean and standard deviation instead of (alpha, beta):
 *         alpha = mean * kappa,  beta = (1 - mean) * kappa,
 *         kappa = mean(1 - mean)/sd^2 - 1.
 *
 * Zero runtime dependencies.  Run directly with `node bayes.ts` (Node 22.18+
 * strips types natively; no build step).
 */

// ------------------------------------------------------------------
// Normal-normal
// ------------------------------------------------------------------

/** Posterior Normal(mean, sd) plus the pieces of the precision-weighted update. */
export interface NormalPosterior {
  /** mu* */
  mean: number;
  /** sigma* */
  sd: number;
  priorPrecision: number;
  dataPrecision: number;
  /** Fraction of the posterior mean coming from the data (0 = all prior). */
  weightData: number;
}

/**
 * Normal-normal conjugate update (BA.Bayes_normal).
 *
 * @param mu0    prior mean of the unknown mean
 * @param sigma0 prior standard deviation of the unknown mean
 * @param n      number of observations
 * @param xbar   sample mean of the observations
 * @param sigmaD known per-observation standard deviation
 *
 * Note: the add-in argument order is (mu0, sigma0, n, xbar, sigmaD, mode); this
 * function takes the same five statistical inputs (the mode only selects the
 * add-in's return shape).
 */
export function bayesNormal(
  mu0: number,
  sigma0: number,
  n: number,
  xbar: number,
  sigmaD: number,
): NormalPosterior {
  if (!(sigma0 > 0) || !(sigmaD > 0)) {
    throw new RangeError("sigma0 and sigmaD must be positive");
  }
  if (!(n >= 0)) throw new RangeError("n must be non-negative");
  const priorPrecision = 1 / (sigma0 * sigma0);
  const dataPrecision = n / (sigmaD * sigmaD);
  const total = priorPrecision + dataPrecision;
  if (total === 0) throw new RangeError("prior precision + data precision is zero");
  const mean = (priorPrecision * mu0 + dataPrecision * xbar) / total;
  const sd = Math.sqrt(1 / total);
  return {
    mean,
    sd,
    priorPrecision,
    dataPrecision,
    weightData: dataPrecision / total,
  };
}

// ------------------------------------------------------------------
// Beta-binomial
// ------------------------------------------------------------------

/**
 * Beta-binomial conjugate update (BA.Bayes_beta).
 * Returns the posterior [alpha*, beta*] = [alpha + successes, beta + trials - successes].
 */
export function bayesBeta(
  alpha: number,
  beta: number,
  trials: number,
  successes: number,
): [number, number] {
  if (!(alpha > 0) || !(beta > 0)) {
    throw new RangeError("alpha and beta must be positive");
  }
  const failures = trials - successes;
  if (!(trials >= 0) || !(successes >= 0) || !(failures >= 0)) {
    throw new RangeError("need 0 <= successes <= trials");
  }
  return [alpha + successes, beta + failures];
}

// ------------------------------------------------------------------
// Beta mean/sd <-> (alpha, beta)
// ------------------------------------------------------------------

/**
 * Convert a Beta mean and standard deviation to [alpha, beta].
 * kappa = mean(1 - mean)/sd^2 - 1;  alpha = mean*kappa,  beta = (1-mean)*kappa.
 * Requires 0 < mean < 1 and 0 < sd^2 < mean(1 - mean) (the Beta variance bound).
 */
export function betaMeanSdToAb(mean: number, sd: number): [number, number] {
  if (!(mean > 0 && mean < 1)) {
    throw new RangeError("mean must be strictly between 0 and 1");
  }
  const variance = sd * sd;
  const bound = mean * (1 - mean);
  if (!(variance > 0 && variance < bound)) {
    throw new RangeError(
      `sd^2 must be in (0, mean(1-mean)=${bound.toPrecision(6)}) for a valid Beta`,
    );
  }
  const kappa = bound / variance - 1;
  return [mean * kappa, (1 - mean) * kappa];
}

/** Convert Beta [alpha, beta] to [mean, standard deviation]. */
export function betaAbToMeanSd(alpha: number, beta: number): [number, number] {
  const s = alpha + beta;
  const mean = alpha / s;
  const variance = (alpha * beta) / (s * s * (s + 1));
  return [mean, Math.sqrt(variance)];
}

/**
 * Beta-binomial update expressed via mean and sd (BA.Bayes_beta_mv).
 * Converts the (mean, sd) prior to (alpha, beta), applies bayesBeta, and converts
 * the posterior back to [mean*, sd*].
 */
export function bayesBetaMv(
  mean: number,
  sd: number,
  trials: number,
  successes: number,
): [number, number] {
  const [alpha, beta] = betaMeanSdToAb(mean, sd);
  const [aPost, bPost] = bayesBeta(alpha, beta, trials, successes);
  return betaAbToMeanSd(aPost, bPost);
}

// ------------------------------------------------------------------
// Vectorized normal helper
// ------------------------------------------------------------------

/**
 * Vectorized normal-normal update over arrays of inputs (mirrors
 * bayes_normal_array in the Python module).  Any argument may be a scalar or an
 * array; arrays must all share one length.  Useful for shrinking many players /
 * teams at once (e.g. a per-kicker sigmaD).
 */
export function bayesNormalArray(
  mu0: number | number[],
  sigma0: number | number[],
  n: number | number[],
  xbar: number | number[],
  sigmaD: number | number[],
): { mean: number[]; sd: number[] } {
  const args = [mu0, sigma0, n, xbar, sigmaD];
  const lengths = args.filter(Array.isArray).map((a) => (a as number[]).length);
  if (lengths.length === 0) throw new TypeError("at least one argument must be an array");
  const len = lengths[0];
  if (!lengths.every((l) => l === len)) {
    throw new RangeError(`array arguments must share one length; got ${lengths.join(", ")}`);
  }
  const at = (v: number | number[], i: number): number => (Array.isArray(v) ? v[i] : v);
  const mean: number[] = new Array(len);
  const sd: number[] = new Array(len);
  for (let i = 0; i < len; i++) {
    const post = bayesNormal(at(mu0, i), at(sigma0, i), at(n, i), at(xbar, i), at(sigmaD, i));
    mean[i] = post.mean;
    sd[i] = post.sd;
  }
  return { mean, sd };
}

// ------------------------------------------------------------------
// Add-in style output blocks
// ------------------------------------------------------------------

/** Text block for a normal-normal posterior (mean / stdev). */
export function formatNormal(post: NormalPosterior, decimals = 6): string {
  return (
    "Posterior parameters of normal distribution\n" +
    `  mean   ${post.mean.toFixed(decimals)}\n` +
    `  stdev  ${post.sd.toFixed(decimals)}`
  );
}

/** Text block for a Beta posterior (alpha / beta). */
export function formatBeta(alpha: number, beta: number, decimals = 6): string {
  return (
    "Posterior parameters of Beta distribution\n" +
    `  alpha  ${Number(alpha.toPrecision(decimals))}\n` +
    `  beta   ${Number(beta.toPrecision(decimals))}`
  );
}
