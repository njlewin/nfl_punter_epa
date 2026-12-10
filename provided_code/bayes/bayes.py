"""
Bayesian conjugate updates, matching the CBS Business Analytics add-in functions
BA.Bayes_normal, BA.Bayes_beta, and BA.Bayes_beta_mv (Session 2 notes).

Three conjugate updates:

  NORMAL-NORMAL  (Bayes_normal)
    Prior on an unknown mean mu is Normal(mu0, sigma0).  Data are n observations
    with sample mean xbar, each Normal(mu, sigma_d) with KNOWN per-observation
    standard deviation sigma_d.  The posterior on mu is Normal(mu*, sigma*), a
    precision-weighted average (precision = 1 / variance):

        mu*     = (mu0/sigma0^2 + n*xbar/sigma_d^2) / (1/sigma0^2 + n/sigma_d^2)
        sigma*  = sqrt( 1 / (1/sigma0^2 + n/sigma_d^2) )

    mu* sits between mu0 and xbar, pulled toward whichever carries more precision;
    sigma* is smaller than both sigma0 and the data standard error sigma_d/sqrt(n).

  BETA-BINOMIAL  (Bayes_beta)
    Prior on a success probability is Beta(alpha, beta).  After `trials` Bernoulli
    trials with `successes` successes, the posterior is
        Beta(alpha + successes, beta + trials - successes).

  BETA-BINOMIAL via mean/sd  (Bayes_beta_mv)
    Same update, but the Beta prior and posterior are expressed through their mean
    and standard deviation instead of (alpha, beta):
        alpha = mean * kappa,  beta = (1 - mean) * kappa,
        kappa = mean(1 - mean)/sd^2 - 1.
    Update in (alpha, beta) space, then convert the posterior back to (mean, sd).

Usage:
    import bayes
    post = bayes.bayes_normal(mu0=0.3, sigma0=4, n=5, xbar=2.8, sigma_d=1)
    post.mean, post.sd                       # 2.7691..., 0.4444...

    a, b = bayes.bayes_beta(alpha=1, beta=1, trials=5, successes=3)   # (4, 3)
    m, s = bayes.bayes_beta_mv(mean=0.5, sd=0.288675, trials=5, successes=3)

Requires: only the standard library (math).  numpy / pandas are optional and used
only by the vectorized helper and the table formatter.
"""

import math
from dataclasses import dataclass


# ------------------------------------------------------------------
# Normal-normal
# ------------------------------------------------------------------

@dataclass
class NormalPosterior:
    """Posterior Normal(mean, sd) plus the pieces of the precision-weighted update."""
    mean: float          # mu*
    sd: float            # sigma*
    prior_precision: float
    data_precision: float

    @property
    def weight_data(self):
        """Fraction of the posterior mean coming from the data (0 = all prior)."""
        return self.data_precision / (self.prior_precision + self.data_precision)

    def as_tuple(self):
        return (self.mean, self.sd)


def bayes_normal(mu0, sigma0, n, xbar, sigma_d):
    """Normal-normal conjugate update (BA.Bayes_normal).

    Parameters
    ----------
    mu0, sigma0 : prior mean and standard deviation of the unknown mean.
    n           : number of observations.
    xbar        : sample mean of the observations.
    sigma_d     : known per-observation standard deviation.

    Returns
    -------
    NormalPosterior with .mean (mu*) and .sd (sigma*).

    Note: the add-in argument order is (mu0, sigma0, n, xbar, sigma_d, mode); this
    function takes the same five statistical inputs (the mode only selects the
    add-in's return shape).
    """
    if sigma0 <= 0 or sigma_d <= 0:
        raise ValueError("sigma0 and sigma_d must be positive")
    if n < 0:
        raise ValueError("n must be non-negative")
    prior_prec = 1.0 / (sigma0 * sigma0)
    data_prec = n / (sigma_d * sigma_d)
    total_prec = prior_prec + data_prec
    if total_prec == 0:
        raise ValueError("prior precision + data precision is zero")
    mu_star = (prior_prec * mu0 + data_prec * xbar) / total_prec
    sigma_star = math.sqrt(1.0 / total_prec)
    return NormalPosterior(mu_star, sigma_star, prior_prec, data_prec)


# ------------------------------------------------------------------
# Beta-binomial
# ------------------------------------------------------------------

def bayes_beta(alpha, beta, trials, successes):
    """Beta-binomial conjugate update (BA.Bayes_beta).

    Returns the posterior (alpha*, beta*) = (alpha + successes,
    beta + trials - successes).
    """
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    failures = trials - successes
    if trials < 0 or successes < 0 or failures < 0:
        raise ValueError("need 0 <= successes <= trials")
    return (alpha + successes, beta + failures)


# ------------------------------------------------------------------
# Beta mean/sd <-> (alpha, beta)
# ------------------------------------------------------------------

def beta_mean_sd_to_ab(mean, sd):
    """Convert a Beta mean and standard deviation to (alpha, beta).

    kappa = mean(1 - mean)/sd^2 - 1;  alpha = mean*kappa,  beta = (1-mean)*kappa.
    Requires 0 < mean < 1 and 0 < sd^2 < mean(1 - mean) (the Beta variance bound).
    """
    if not (0.0 < mean < 1.0):
        raise ValueError("mean must be strictly between 0 and 1")
    var = sd * sd
    bound = mean * (1.0 - mean)
    if not (0.0 < var < bound):
        raise ValueError(f"sd^2 must be in (0, mean(1-mean)={bound:.6g}) for a valid Beta")
    kappa = bound / var - 1.0
    return (mean * kappa, (1.0 - mean) * kappa)


def beta_ab_to_mean_sd(alpha, beta):
    """Convert Beta (alpha, beta) to (mean, standard deviation)."""
    s = alpha + beta
    mean = alpha / s
    var = (alpha * beta) / (s * s * (s + 1.0))
    return (mean, math.sqrt(var))


def bayes_beta_mv(mean, sd, trials, successes):
    """Beta-binomial update expressed via mean and sd (BA.Bayes_beta_mv).

    Converts the (mean, sd) prior to (alpha, beta), applies bayes_beta, and
    converts the posterior back to (mean*, sd*).
    """
    alpha, beta = beta_mean_sd_to_ab(mean, sd)
    a_post, b_post = bayes_beta(alpha, beta, trials, successes)
    return beta_ab_to_mean_sd(a_post, b_post)


# ------------------------------------------------------------------
# Vectorized normal helper (optional, needs numpy)
# ------------------------------------------------------------------

def bayes_normal_array(mu0, sigma0, n, xbar, sigma_d):
    """Vectorized normal-normal update over arrays of inputs.

    Any argument may be a scalar or an array; they broadcast together.  Returns
    (mu_star, sigma_star) as numpy arrays.  Useful for shrinking many players /
    teams at once (e.g. per-kicker sigma_d).
    """
    import numpy as np
    mu0 = np.asarray(mu0, float); sigma0 = np.asarray(sigma0, float)
    n = np.asarray(n, float); xbar = np.asarray(xbar, float)
    sigma_d = np.asarray(sigma_d, float)
    prior_prec = 1.0 / sigma0 ** 2
    data_prec = n / sigma_d ** 2
    total = prior_prec + data_prec
    mu_star = (prior_prec * mu0 + data_prec * xbar) / total
    sigma_star = np.sqrt(1.0 / total)
    return mu_star, sigma_star


# ------------------------------------------------------------------
# Add-in style output block
# ------------------------------------------------------------------

def format_normal(post, decimals=6):
    """Text block for a normal-normal posterior (mean / stdev)."""
    return (f"Posterior parameters of normal distribution\n"
            f"  mean   {post.mean:.{decimals}f}\n"
            f"  stdev  {post.sd:.{decimals}f}")


def format_beta(alpha, beta, decimals=6):
    """Text block for a Beta posterior (alpha / beta)."""
    return (f"Posterior parameters of Beta distribution\n"
            f"  alpha  {alpha:.{decimals}g}\n"
            f"  beta   {beta:.{decimals}g}")
