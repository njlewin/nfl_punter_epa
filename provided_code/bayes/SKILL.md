---
name: bayes
description: >
  Bayesian conjugate updates for a normal mean and for a success probability,
  matching the CBS Business Analytics add-in functions BA.Bayes_normal,
  BA.Bayes_beta, and BA.Bayes_beta_mv (Session 2 notes). Given a prior and some
  observed data it returns the posterior: a normal-normal update returns the
  precision-weighted posterior (mean, sd) of an unknown mean with known
  per-observation noise; a beta-binomial update returns the posterior (alpha,
  beta) after trials/successes; and a mean/sd variant does the same beta update
  expressed through the Beta mean and standard deviation. Use whenever a noisy
  observed average or rate should be mean-reverted toward a population prior --
  rookie/player projection, small-sample rate estimation, shrinkage estimates.
---

# Bayesian conjugate updates (add-in compatible)

Combine a prior with observed data to get a posterior. The posterior is a
mean-reverted compromise between the prior and the data, weighted by how much
information each carries.

## The three updates

**Normal-normal** (`bayes_normal`, BA.Bayes_normal). Prior on an unknown mean is
Normal(mu0, sigma0); data are n observations with sample mean xbar, each
Normal(mu, sigma_d) with known per-observation sd sigma_d. Posterior is
Normal(mu*, sigma*), a precision-weighted average (precision = 1/variance):

    mu*    = (mu0/sigma0^2 + n*xbar/sigma_d^2) / (1/sigma0^2 + n/sigma_d^2)
    sigma* = sqrt( 1 / (1/sigma0^2 + n/sigma_d^2) )

mu* sits between mu0 and xbar; sigma* is smaller than both sigma0 and the data
standard error sigma_d/sqrt(n). sigma0 (spread of skill across the population) and
sigma_d (noise of a single observation) measure different things and are usually
very different in magnitude -- that difference is what sets the shrinkage.

**Beta-binomial** (`bayes_beta`, BA.Bayes_beta). Prior on a success probability is
Beta(alpha, beta); after `trials` with `successes`, the posterior is
`Beta(alpha + successes, beta + trials - successes)`.

**Beta via mean/sd** (`bayes_beta_mv`, BA.Bayes_beta_mv). The same beta update, but
the prior and posterior are expressed as a mean and standard deviation instead of
(alpha, beta), using `kappa = mean(1-mean)/sd^2 - 1`, `alpha = mean*kappa`,
`beta = (1-mean)*kappa`.

## Matches the add-in exactly

Golden tests reproduce the `BA_bayes` sheet: `bayes_normal(0.3, 4, 5, 2.8, 1)` ->
`(2.769135802469136, 0.4444444444444444)`; `bayes_beta(1, 1, 5, 3)` -> `(4, 3)`;
`bayes_beta_mv(0.5, 0.288675..., 5, 3)` -> `(0.5714285714285714,
0.1749635530559413)` -- all to ~1e-12.

## Functions

- `bayes_normal(mu0, sigma0, n, xbar, sigma_d)` -> `NormalPosterior` with `.mean`,
  `.sd`, and `.weight_data` (fraction of the mean coming from the data).
- `bayes_beta(alpha, beta, trials, successes)` -> `(alpha*, beta*)`.
- `bayes_beta_mv(mean, sd, trials, successes)` -> `(mean*, sd*)`.
- `beta_mean_sd_to_ab(mean, sd)` / `beta_ab_to_mean_sd(alpha, beta)` -- the Beta
  parameterization conversions.
- `bayes_normal_array(...)` -- vectorized normal update to shrink many
  players/teams at once (e.g. a per-kicker sigma_d), needs numpy.
- `format_normal` / `format_beta` -- add-in-style text blocks.

The add-in's `BA.Bayes_normal` argument order is `(mu0, sigma0, n, xbar, sigma_d,
mode)`; this skill takes the same five statistical inputs (the mode only selects
the add-in's return shape).

## Checkable properties (what the harness verifies)

Hold only if the updates are right: the normal posterior mean lies between prior
and data with sd below both sigma0 and sigma_d/sqrt(n); n=0 returns the prior
unchanged; n->infinity or a diffuse prior drives the posterior to the data;
the beta pseudo-count grows by exactly `trials`; sequential updates equal a single
batch update (order independence); the mean/sd conversions round-trip and the
mean/sd update equals the direct (alpha, beta) update.

## How to run

```python
import bayes
post = bayes.bayes_normal(mu0=0.3, sigma0=4, n=5, xbar=2.8, sigma_d=1)
post.mean, post.sd, post.weight_data          # 2.7691..., 0.4444..., 0.988

a, b = bayes.bayes_beta(alpha=1, beta=1, trials=5, successes=3)      # (4, 3)
m, s = bayes.bayes_beta_mv(mean=0.5, sd=0.288675, trials=5, successes=3)

# shrink many kickers at once toward mu0=0 with per-kicker sigma_d:
mu_star, sd_star = bayes.bayes_normal_array(0.0, 0.118, n_arr, xbar_arr, sigma_d_arr)
```

```
python check_bayes.py                          # run the invariant self-check
python check_bayes.py normal  --mu0 0.3 --sigma0 4 --n 5 --xbar 2.8 --sigma-d 1
python check_bayes.py beta    --alpha 1 --beta 1 --trials 5 --successes 3
python check_bayes.py beta-mv --mean 0.5 --sd 0.288675 --trials 5 --successes 3
```

## Tests

`tests/test_bayes.py` -- the three add-in golden cases plus the property and
validation checks. Run: `python tests/test_bayes.py` (exits nonzero on failure).
`check_bayes.py` (no arguments) runs a compact invariant self-check and doubles as
the single-update CLI.

## TypeScript

A TypeScript port lives in `ts/`, with the same functions, the same add-in golden
values, and the same property checks. Zero runtime dependencies and no build step
— Node 22.18+ strips types natively.

```
cd ts
node tests/test_bayes.ts     # golden + property tests
node check_bayes.ts          # invariant self-check
node check_bayes.ts normal --mu0 0.3 --sigma0 4 --n 5 --xbar 2.8 --sigma-d 1
npx tsc --noEmit             # optional typecheck; offline, no install needed
```

Names are camelCase (`bayes_normal` → `bayesNormal`, `beta_ab_to_mean_sd` →
`betaAbToMeanSd`); the numbers are identical to the Python module, matching the
add-in to ~1e-12 in both. `bayesNormal` returns an object with `.mean`, `.sd`, and
`.weightData`; `bayesBeta` / `bayesBetaMv` return `[alpha, beta]` / `[mean, sd]`
tuples.

## Notes

- `sigma0` and `sigma_d` must be positive; `0 <= successes <= trials`; and for the
  mean/sd variant the Beta variance bound `sd^2 < mean(1-mean)` must hold, else the
  (mean, sd) pair is not a valid Beta.
- Pure standard library (`math`); numpy is optional, used only by
  `bayes_normal_array`.
