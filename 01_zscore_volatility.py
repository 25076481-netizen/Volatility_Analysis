"""
Rolling Z-score ("z-zone") analysis of daily returns.

Idea: standardize each day's return against a trailing rolling mean/std.
z = (r_t - rolling_mean) / rolling_std  ~ roughly N(0,1) if returns are
locally well-behaved. Bucketing |z| into zones gives a fast, explainable
signal for "is today's move normal, or does it deserve attention".

Zones (typical desk convention):
    |z| < 1        -> Normal
    1 <= |z| < 2    -> Watch
    2 <= |z| < 3    -> Elevated
    |z| >= 3        -> Extreme (tail event)

Usage:
    python3 01_zscore_volatility.py AAPL
    python3 01_zscore_volatility.py            # defaults to JPM
"""
import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import fetch_prices, log_returns

ROLLING_WINDOW = 60  # trading days used to estimate the local mean/std
OUT_DIR = os.path.join(os.path.dirname(__file__), "output")


def zscore_zone(z):
    az = abs(z)
    if az >= 3:
        return "Extreme"
    if az >= 2:
        return "Elevated"
    if az >= 1:
        return "Watch"
    return "Normal"


def analyze(ticker, period="2y", window=ROLLING_WINDOW):
    prices = fetch_prices(ticker, period=period)[ticker]
    rets = log_returns(prices)

    roll_mean = rets.rolling(window).mean()
    roll_std = rets.rolling(window).std()
    z = (rets - roll_mean) / roll_std
    z = z.dropna()

    zones = z.apply(zscore_zone)

    latest_date = z.index[-1]
    latest_z = z.iloc[-1]
    latest_zone = zones.iloc[-1]
    latest_ret_pct = rets.loc[latest_date] * 100

    print(f"\n=== {ticker}: rolling {window}d Z-score of daily log returns ===")
    print(f"Latest ({latest_date.date()}): return = {latest_ret_pct:+.2f}%, "
          f"z = {latest_z:+.2f}  ->  zone = {latest_zone}")

    zone_counts = zones.value_counts()
    total = len(zones)
    print("\nHistorical zone distribution:")
    for zone in ["Normal", "Watch", "Elevated", "Extreme"]:
        n = int(zone_counts.get(zone, 0))
        print(f"  {zone:<9} {n:>4} days  ({n/total:5.1%})")

    extreme_days = z[zones.isin(["Elevated", "Extreme"])].sort_values(key=abs, ascending=False).head(10)
    print("\nTop 10 most extreme days on record:")
    for date, zval in extreme_days.items():
        print(f"  {date.date()}  z={zval:+.2f}  return={rets.loc[date]*100:+.2f}%  ({zscore_zone(zval)})")

    _plot(ticker, prices, z, window)
    return z, zones


def _plot(ticker, prices, z, window):
    os.makedirs(OUT_DIR, exist_ok=True)
    aligned_prices = prices.loc[z.index]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(aligned_prices.index, aligned_prices.values, color="#1f4e79", linewidth=1.2)
    ax1.set_title(f"{ticker} — price with return Z-score ({window}d rolling window)")
    ax1.set_ylabel("Price")
    ax1.grid(alpha=0.3)

    ax2.plot(z.index, z.values, color="#2f5496", linewidth=0.9)
    for level, color in [(1, "#f2c811"), (2, "#e07b00"), (3, "#c00000")]:
        ax2.axhline(level, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
        ax2.axhline(-level, color=color, linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.fill_between(z.index, -1, 1, color="#70ad47", alpha=0.08)
    ax2.set_ylabel("Z-score")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, f"{ticker}_zscore.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nChart saved to {out_path}")


if __name__ == "__main__":
    ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "JPM"
    analyze(ticker)
