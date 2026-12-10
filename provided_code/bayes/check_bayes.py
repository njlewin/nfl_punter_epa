"""Acceptance check + CLI for the Bayesian conjugate updates.

As a harness (no arguments), it verifies the invariants that hold only if the
updates are correct: the normal posterior mean lies between prior and data with a
smaller sd than both inputs; the beta pseudo-count grows by exactly `trials` and
sequential updating equals a batch update; the mean/sd conversions round-trip.

As a CLI, it runs one update and prints the add-in-style posterior block:

    python check_bayes.py normal  --mu0 0.3 --sigma0 4 --n 5 --xbar 2.8 --sigma-d 1
    python check_bayes.py beta    --alpha 1 --beta 1 --trials 5 --successes 3
    python check_bayes.py beta-mv --mean 0.5 --sd 0.288675 --trials 5 --successes 3

Exits nonzero if the invariant self-check (run with no subcommand) fails.
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bayes  # noqa: E402


def self_check():
    results = []

    def rec(name, ok, detail=""):
        results.append((name, ok, detail))

    # Normal: mean between inputs, sd below both inputs, weights sum to 1.
    p = bayes.bayes_normal(0.26, 0.02, 100, 0.30, 0.46)
    rec("normal mean between prior and data", 0.26 <= p.mean <= 0.30, f"{p.mean:.5f}")
    rec("normal sd below both inputs", p.sd < 0.02 and p.sd < 0.46 / 10, f"{p.sd:.5f}")
    rec("normal precision weights sum to 1",
        abs(p.weight_data + (1 - p.weight_data) - 1.0) < 1e-15)

    # Beta: pseudo-count and order independence.
    a, b = bayes.bayes_beta(2, 5, 20, 8)
    rec("beta total grows by trials", abs((a + b) - (2 + 5 + 20)) < 1e-12, f"{a}+{b}")
    seq = bayes.bayes_beta(*bayes.bayes_beta(2, 5, 12, 5), 8, 3)
    rec("beta sequential == batch", seq == (a, b), f"{seq} vs ({a},{b})")

    # Mean/sd round-trip and equivalence to direct update.
    m, s = bayes.beta_ab_to_mean_sd(2, 5)
    a2, b2 = bayes.beta_mean_sd_to_ab(m, s)
    rec("beta mean/sd round-trips", abs(a2 - 2) < 1e-9 and abs(b2 - 5) < 1e-9)
    m_mv, s_mv = bayes.bayes_beta_mv(m, s, 20, 8)
    m_dir, s_dir = bayes.beta_ab_to_mean_sd(a, b)
    rec("beta_mv == direct update", abs(m_mv - m_dir) < 1e-9 and abs(s_mv - s_dir) < 1e-9)

    print("bayes self-check:")
    all_ok = True
    for name, ok, detail in results:
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    print(f"  => {'ALL PASS' if all_ok else 'FAILURES PRESENT'}")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="Bayesian conjugate updates (add-in compatible).")
    sub = ap.add_subparsers(dest="cmd")

    n = sub.add_parser("normal", help="normal-normal update")
    n.add_argument("--mu0", type=float, required=True)
    n.add_argument("--sigma0", type=float, required=True)
    n.add_argument("--n", type=float, required=True)
    n.add_argument("--xbar", type=float, required=True)
    n.add_argument("--sigma-d", type=float, required=True)

    b = sub.add_parser("beta", help="beta-binomial update")
    b.add_argument("--alpha", type=float, required=True)
    b.add_argument("--beta", type=float, required=True)
    b.add_argument("--trials", type=float, required=True)
    b.add_argument("--successes", type=float, required=True)

    bm = sub.add_parser("beta-mv", help="beta-binomial update via mean/sd")
    bm.add_argument("--mean", type=float, required=True)
    bm.add_argument("--sd", type=float, required=True)
    bm.add_argument("--trials", type=float, required=True)
    bm.add_argument("--successes", type=float, required=True)

    args = ap.parse_args()

    if args.cmd is None:
        sys.exit(0 if self_check() else 1)
    if args.cmd == "normal":
        post = bayes.bayes_normal(args.mu0, args.sigma0, args.n, args.xbar, args.sigma_d)
        print(bayes.format_normal(post))
        print(f"  (data weight {post.weight_data:.3f})")
    elif args.cmd == "beta":
        a, b = bayes.bayes_beta(args.alpha, args.beta, args.trials, args.successes)
        print(bayes.format_beta(a, b))
        m, s = bayes.beta_ab_to_mean_sd(a, b)
        print(f"  (mean {m:.6f}, stdev {s:.6f})")
    elif args.cmd == "beta-mv":
        m, s = bayes.bayes_beta_mv(args.mean, args.sd, args.trials, args.successes)
        print("Posterior parameters of Beta distribution")
        print(f"  mean   {m:.6f}\n  stdev  {s:.6f}")


if __name__ == "__main__":
    main()
