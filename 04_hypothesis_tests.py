"""
The three classical hypothesis tests from the quick-reference sheet,
applied to real return series: chi-square (variance), t-test (mean), and
F-test / Levene (variance comparison across two names).

    1. Chi-square test on variance
       H0: the stock's true variance equals some target/benchmark variance
       (e.g. its own long-run historical variance, or an index's).
       Test stat: (n-1) * S^2 / sigma0^2 ~ chi2(n-1)

    2. One-sample t-test on mean return
       H0: true daily mean return = 0 (i.e. no statistically detectable
       drift once you account for sampling noise).
       Uses scipy's t-test directly (this is exactly the t = (xbar-mu)/(S/sqrt(n))
       statistic from the sheet).

    3. F-test / Levene test comparing volatility of two stocks
       H0: the two stocks have equal variance (e.g. sector pair, or
       old vs new strategy). Classic F-test assumes normal returns; Levene
       is the robust version recommended in the notes for fat-tailed
       financial data, so both are reported side by side.

Usage:
    python3 04_hypothesis_tests.py AAPL MSFT     # compare two names
    python3 04_hypothesis_tests.py AAPL          # single-name tests only
"""
import sys

import numpy as np
from scipy import stats

from utils import fetch_prices, log_returns


def chi_square_variance_test(rets, target_var):
    n = len(rets)
    sample_var = rets.var(ddof=1)
    chi2_stat = (n - 1) * sample_var / target_var
    # two-sided test
    p_lower = stats.chi2.cdf(chi2_stat, df=n - 1)
    p_value = 2 * min(p_lower, 1 - p_lower)
    return chi2_stat, p_value, sample_var


def one_sample_ttest(rets):
    t_stat, p_value = stats.ttest_1samp(rets, popmean=0.0)
    return t_stat, p_value


def f_test_variance(rets_a, rets_b):
    var_a, var_b = rets_a.var(ddof=1), rets_b.var(ddof=1)
    # convention: larger variance in the numerator
    if var_a >= var_b:
        f_stat, df1, df2 = var_a / var_b, len(rets_a) - 1, len(rets_b) - 1
    else:
        f_stat, df1, df2 = var_b / var_a, len(rets_b) - 1, len(rets_a) - 1
    p_upper = 1 - stats.f.cdf(f_stat, df1, df2)
    p_value = 2 * p_upper  # two-sided, since we already forced ratio >= 1
    return f_stat, p_value, var_a, var_b


def analyze_single(ticker, period="2y"):
    prices = fetch_prices(ticker, period=period)[ticker]
    rets = log_returns(prices)

    print(f"\n=== {ticker}: single-name hypothesis tests (n={len(rets)}) ===")

    # Chi-square: is the most recent 60d variance different from the full-period variance?
    recent = rets.iloc[-60:]
    target_var = rets.var(ddof=1)
    chi2_stat, p_val, sample_var = chi_square_variance_test(recent, target_var)
    print(f"\n[Chi-square] Is recent 60d variance different from {period} baseline variance?")
    print(f"  baseline var={target_var:.6f}, recent 60d var={sample_var:.6f}")
    print(f"  chi2={chi2_stat:.2f}, df={len(recent)-1}, p-value={p_val:.4f} "
          f"-> {'REJECT H0 (variance has shifted)' if p_val < 0.05 else 'fail to reject H0 (no significant shift)'}")

    t_stat, p_val = one_sample_ttest(rets)
    ann_mean = rets.mean() * 252 * 100
    print(f"\n[t-test] Is the mean daily return significantly different from 0?")
    print(f"  mean daily return={rets.mean()*100:.4f}% (annualized ~{ann_mean:.2f}%)")
    print(f"  t={t_stat:.2f}, p-value={p_val:.4f} "
          f"-> {'REJECT H0 (drift is statistically significant)' if p_val < 0.05 else 'fail to reject H0 (drift is noise, not signal)'}")


def analyze_pair(ticker_a, ticker_b, period="2y"):
    prices = fetch_prices([ticker_a, ticker_b], period=period)
    rets = log_returns(prices)
    rets_a, rets_b = rets[ticker_a], rets[ticker_b]

    print(f"\n=== {ticker_a} vs {ticker_b}: volatility comparison (n={len(rets)}) ===")

    f_stat, p_val, var_a, var_b = f_test_variance(rets_a, rets_b)
    print(f"\n[F-test] H0: equal variance")
    print(f"  {ticker_a} daily var={var_a:.6f}  |  {ticker_b} daily var={var_b:.6f}")
    print(f"  F={f_stat:.2f}, p-value={p_val:.4f} "
          f"-> {'REJECT H0 (volatilities differ significantly)' if p_val < 0.05 else 'fail to reject H0 (volatilities not significantly different)'}")

    levene_stat, levene_p = stats.levene(rets_a, rets_b)
    print(f"\n[Levene] robust alternative (doesn't assume normal returns)")
    print(f"  W={levene_stat:.2f}, p-value={levene_p:.4f} "
          f"-> {'REJECT H0 (volatilities differ significantly)' if levene_p < 0.05 else 'fail to reject H0 (volatilities not significantly different)'}")

    if p_val < 0.05 and levene_p >= 0.05:
        print("\n  Note: F-test and Levene disagree — a sign the return data is "
              "not well approximated by a normal distribution. Trust Levene here.")


if __name__ == "__main__":
    args = [a.upper() for a in sys.argv[1:]]
    if len(args) >= 2:
        analyze_pair(args[0], args[1])
    elif len(args) == 1:
        analyze_single(args[0])
    else:
        analyze_single("JPM")
        analyze_pair("JPM", "GS")
