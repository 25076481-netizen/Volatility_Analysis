"""
Value-at-Risk (VaR) and Conditional VaR / Expected Shortfall, three ways.

    1. Parametric (Z-based) VaR
       Assumes returns ~ Normal(mu, sigma). VaR_a = -(mu + z_a * sigma) * position.
       This is the direct application of the standard normal Z-distribution
       from the quick-reference sheet: fast, but understates risk when
       returns are fat-tailed (which equity returns usually are).

    2. Historical simulation VaR
       No distribution assumption — just takes the empirical alpha-quantile
       of actual historical returns. Captures real fat tails and skew.

    3. Monte Carlo VaR
       Simulates many paths from the fitted Normal distribution. Should
       converge to the parametric answer; useful as a sanity check and as
       a template for more complex (e.g. t-distributed, or multi-asset) MC.

Also reports CVaR / Expected Shortfall (average loss beyond the VaR cutoff),
which desks increasingly favor because VaR alone says nothing about how bad
the tail beyond the cutoff actually is.

Usage:
    python3 03_var_cvar.py AAPL 1000000     # $1,000,000 position
"""
import sys

import numpy as np
from scipy.stats import norm

from utils import fetch_prices, log_returns

CONFIDENCE_LEVELS = [0.95, 0.99]
N_MC_SIMULATIONS = 100_000


def parametric_var(rets, alpha, position):
    mu, sigma = rets.mean(), rets.std()
    z = norm.ppf(1 - alpha)  # negative number, e.g. -1.645 for 95%
    var_return = mu + z * sigma
    return -var_return * position, mu, sigma


def historical_var(rets, alpha, position):
    q = np.quantile(rets, 1 - alpha)
    return -q * position


def monte_carlo_var(mu, sigma, alpha, position, n=N_MC_SIMULATIONS, seed=42):
    rng = np.random.default_rng(seed)
    sim_rets = rng.normal(mu, sigma, n)
    q = np.quantile(sim_rets, 1 - alpha)
    return -q * position


def expected_shortfall(rets, alpha, position):
    """Historical (empirical) CVaR: average of the worst (1-alpha) tail."""
    q = np.quantile(rets, 1 - alpha)
    tail = rets[rets <= q]
    return -tail.mean() * position


def analyze(ticker, position=1_000_000, period="2y"):
    prices = fetch_prices(ticker, period=period)[ticker]
    rets = log_returns(prices)

    print(f"\n=== {ticker}: 1-day VaR / CVaR on a ${position:,.0f} position ===")
    print(f"(sample: {len(rets)} trading days, daily mean={rets.mean()*100:.3f}%, "
          f"daily std={rets.std()*100:.3f}%)\n")

    header = f"{'Confidence':>10} | {'Parametric VaR':>15} | {'Historical VaR':>15} | {'Monte Carlo VaR':>16} | {'Hist. CVaR/ES':>14}"
    print(header)
    print("-" * len(header))

    for alpha in CONFIDENCE_LEVELS:
        p_var, mu, sigma = parametric_var(rets, alpha, position)
        h_var = historical_var(rets, alpha, position)
        mc_var = monte_carlo_var(mu, sigma, alpha, position)
        es = expected_shortfall(rets, alpha, position)
        print(f"{alpha:>9.0%} | ${p_var:>13,.0f} | ${h_var:>13,.0f} | ${mc_var:>14,.0f} | ${es:>12,.0f}")

    print(
        "\nNote: parametric VaR assumes Normal returns (the Z-distribution "
        "assumption from the quick-reference sheet). If historical VaR is "
        "meaningfully larger than parametric VaR, that's the fat-tail effect "
        "showing up — the normal assumption is understating real risk."
    )


if __name__ == "__main__":
    ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "JPM"
    position = float(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
    analyze(ticker, position)
