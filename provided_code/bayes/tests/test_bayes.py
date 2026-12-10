"""Tests for the bayes skill.  Run: python tests/test_bayes.py  (exits nonzero on failure).

GOLDEN cases take their expected numbers from the BA_bayes add-in sheet, so they
are correct independently of this code:

  normal   Bayes_normal(0.3, 4, n=5, xbar=2.8, sigma_d=1) -> (2.769135802469136, 0.4444444444444444)
  beta     Bayes_beta(1, 1, trials=5, successes=3)        -> (4, 3)
  beta_mv  Bayes_beta_mv(0.5, 0.288675..., 5, 3)          -> (0.5714285714285714, 0.1749635530559413)

PROPERTY cases check the mathematical guarantees stated in the notes: the normal
posterior mean lies between prior and data and its sd is smaller than both inputs;
the beta mean/sd round-trips and agrees with the direct (alpha, beta) update;
limiting behavior (n=0, huge n, diffuse prior) is correct; sequential updating
equals a single batch update.
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bayes  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------------------
# Golden: reproduce the add-in sheet
# ------------------------------------------------------------------

def test_normal_golden():
    print("normal-normal golden (BA.Bayes_normal):")
    post = bayes.bayes_normal(mu0=0.3, sigma0=4, n=5, xbar=2.8, sigma_d=1)
    check("mu* matches add-in", abs(post.mean - 2.769135802469136) < 1e-12,
          f"{post.mean:.15f}")
    check("sigma* matches add-in", abs(post.sd - 0.4444444444444444) < 1e-12,
          f"{post.sd:.15f}")


def test_beta_golden():
    print("beta-binomial golden (BA.Bayes_beta):")
    a, b = bayes.bayes_beta(alpha=1, beta=1, trials=5, successes=3)
    check("alpha* == 4", a == 4, str(a))
    check("beta* == 3", b == 3, str(b))


def test_beta_mv_golden():
    print("beta mean/sd golden (BA.Bayes_beta_mv):")
    sd = math.sqrt(1 * 1 / ((1 + 1) ** 2 * (1 + 1 + 1)))   # sd of Beta(1,1) = 0.288675...
    m, s = bayes.bayes_beta_mv(mean=0.5, sd=sd, trials=5, successes=3)
    check("mean* matches add-in", abs(m - 0.5714285714285714) < 1e-12, f"{m:.15f}")
    check("sd* matches add-in", abs(s - 0.1749635530559413) < 1e-12, f"{s:.15f}")
    # Beta(1,1) prior recovered exactly from its mean/sd.
    a0, b0 = bayes.beta_mean_sd_to_ab(0.5, sd)
    check("mean/sd -> (alpha,beta) recovers Beta(1,1)",
          abs(a0 - 1) < 1e-9 and abs(b0 - 1) < 1e-9, f"({a0:.6f}, {b0:.6f})")


# ------------------------------------------------------------------
# Properties: normal
# ------------------------------------------------------------------

def test_normal_properties():
    print("normal-normal properties:")
    mu0, sigma0, n, xbar, sigma_d = 0.260, 0.020, 100, 0.300, 0.460
    post = bayes.bayes_normal(mu0, sigma0, n, xbar, sigma_d)

    check("posterior mean between prior and data", mu0 <= post.mean <= xbar,
          f"{mu0} <= {post.mean:.4f} <= {xbar}")
    se_data = sigma_d / math.sqrt(n)
    check("posterior sd < prior sd and < data SE",
          post.sd < sigma0 and post.sd < se_data,
          f"sd*={post.sd:.5f}, sigma0={sigma0}, SE={se_data:.5f}")

    # n = 0: posterior equals the prior exactly.
    p0 = bayes.bayes_normal(mu0, sigma0, 0, xbar, sigma_d)
    check("n=0 -> posterior == prior", abs(p0.mean - mu0) < 1e-12 and abs(p0.sd - sigma0) < 1e-12)

    # Huge n: posterior mean -> xbar, sd -> data SE.
    big = bayes.bayes_normal(mu0, sigma0, 10 ** 8, xbar, sigma_d)
    check("n->inf -> mean ~ xbar", abs(big.mean - xbar) < 1e-3, f"{big.mean:.5f}")
    check("n->inf -> sd ~ data SE", abs(big.sd - sigma_d / math.sqrt(10 ** 8)) < 1e-9)

    # Diffuse prior (sigma0 -> inf): posterior mean -> xbar.
    diff = bayes.bayes_normal(mu0, 1e6, n, xbar, sigma_d)
    check("diffuse prior -> mean ~ xbar", abs(diff.mean - xbar) < 1e-3, f"{diff.mean:.5f}")

    # Symmetry: equal precision -> posterior mean is the simple average.
    sym = bayes.bayes_normal(0.0, 1.0, 1, 1.0, 1.0)   # prior prec = data prec = 1
    check("equal precision -> midpoint mean", abs(sym.mean - 0.5) < 1e-12, f"{sym.mean}")
    check("weight_data == 0.5 at equal precision", abs(sym.weight_data - 0.5) < 1e-12)


# ------------------------------------------------------------------
# Properties: beta
# ------------------------------------------------------------------

def test_beta_properties():
    print("beta-binomial properties:")
    # Round-trip (alpha,beta) <-> (mean,sd).
    for a, b in [(2.0, 5.0), (10.0, 3.0), (1.0, 1.0), (0.5, 0.5)]:
        m, s = bayes.beta_ab_to_mean_sd(a, b)
        a2, b2 = bayes.beta_mean_sd_to_ab(m, s)
        check(f"round-trip Beta({a},{b})", abs(a - a2) < 1e-9 and abs(b - b2) < 1e-9,
              f"-> ({a2:.6f}, {b2:.6f})")

    # mean/sd update == direct (alpha,beta) update, converted.
    a, b, trials, succ = 2.0, 5.0, 20, 8
    a_post, b_post = bayes.bayes_beta(a, b, trials, succ)
    m_direct, s_direct = bayes.beta_ab_to_mean_sd(a_post, b_post)
    m_pre, s_pre = bayes.beta_ab_to_mean_sd(a, b)
    m_mv, s_mv = bayes.bayes_beta_mv(m_pre, s_pre, trials, succ)
    check("beta_mv == direct (alpha,beta) update",
          abs(m_mv - m_direct) < 1e-9 and abs(s_mv - s_direct) < 1e-9,
          f"({m_mv:.6f},{s_mv:.6f}) vs ({m_direct:.6f},{s_direct:.6f})")

    # Posterior mean between prior mean and observed rate.
    prior_mean = a / (a + b)
    obs_rate = succ / trials
    check("posterior mean between prior mean and data rate",
          min(prior_mean, obs_rate) <= m_direct <= max(prior_mean, obs_rate),
          f"{prior_mean:.3f} .. {m_direct:.3f} .. {obs_rate:.3f}")

    # Total pseudo-count grows by exactly `trials`.
    check("alpha*+beta* == alpha+beta+trials", abs((a_post + b_post) - (a + b + trials)) < 1e-12)

    # Sequential == batch (order independence).
    a1, b1 = bayes.bayes_beta(a, b, 12, 5)
    a2, b2 = bayes.bayes_beta(a1, b1, 8, 3)
    ab, bb = bayes.bayes_beta(a, b, 20, 8)
    check("sequential update == batch update", a2 == ab and b2 == bb,
          f"seq ({a2},{b2}) vs batch ({ab},{bb})")


# ------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------

def test_validation():
    print("input validation:")
    def raises(fn):
        try:
            fn(); return False
        except (ValueError, ZeroDivisionError):
            return True
    check("sigma0 <= 0 rejected", raises(lambda: bayes.bayes_normal(0, 0, 5, 1, 1)))
    check("sigma_d <= 0 rejected", raises(lambda: bayes.bayes_normal(0, 1, 5, 1, 0)))
    check("successes > trials rejected", raises(lambda: bayes.bayes_beta(1, 1, 3, 5)))
    check("alpha <= 0 rejected", raises(lambda: bayes.bayes_beta(0, 1, 5, 3)))
    check("sd beyond Beta bound rejected",
          raises(lambda: bayes.beta_mean_sd_to_ab(0.5, 0.6)))  # var 0.36 > 0.25


def main():
    for t in (test_normal_golden, test_beta_golden, test_beta_mv_golden,
              test_normal_properties, test_beta_properties, test_validation):
        t()
    print()
    if FAILS:
        print(f"FAILURES: {len(FAILS)} -> {FAILS}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
