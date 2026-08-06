"""
Historical / realized volatility, compared across estimators.

Compares three common ways to estimate "current" volatility:
    - Rolling 20d, 60d, 252d annualized std of daily log returns
    - EWMA (RiskMetrics lambda = 0.94): reacts faster to regime changes
      than a flat window because recent days get exponentially more weight

Investment-bank framing: a 20d window is closer to what a trading desk
watches intraday risk with; 252d is closer to what a risk/credit team uses
for through-the-cycle sizing. When they diverge sharply, that's usually the
first sign of a volatility regime shift.

Usage:
    python3 02_historical_volatility.py AAPL
"""
import sys
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import fetch_prices, log_returns, annualize_vol, ewma_volatility

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")
WINDOWS = [20, 60, 252]


def analyze(ticker, period="3y"):
    prices = fetch_prices(ticker, period=period)[ticker]
    rets = log_returns(prices)

    rolling_vols = {
        f"{w}d": annualize_vol(rets.rolling(w).std()) for w in WINDOWS
    }
    ewma_vol = annualize_vol(ewma_volatility(rets))

    print(f"\n=== {ticker}: annualized volatility by estimator ===")
    for label, series in rolling_vols.items():
        print(f"  {label:>5} rolling : {series.iloc[-1]*100:6.2f}%  (current)")
    print(f"  EWMA (l=0.94) : {ewma_vol.iloc[-1]*100:6.2f}%  (current)")

    full_period_vol = annualize_vol(rets.std())
    print(f"\n  Full-period ({period}) average: {full_period_vol*100:.2f}%")

    current_20d = rolling_vols["20d"].iloc[-1]
    current_252d = rolling_vols["252d"].iloc[-1]
    ratio = current_20d / current_252d
    if ratio > 1.3:
        note = "short-term vol is running HOT relative to the 1y baseline"
    elif ratio < 0.7:
        note = "short-term vol is unusually CALM relative to the 1y baseline"
    else:
        note = "short-term and long-term vol are broadly in line"
    print(f"  20d/252d ratio = {ratio:.2f}x -> {note}")

    _plot(ticker, rolling_vols, ewma_vol)
    return rolling_vols, ewma_vol


def _plot(ticker, rolling_vols, ewma_vol):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ["#9dc3e6", "#2f5496", "#1f3864"]
    for (label, series), color in zip(rolling_vols.items(), colors):
        ax.plot(series.index, series.values * 100, label=f"{label} rolling", color=color, linewidth=1.1)
    ax.plot(ewma_vol.index, ewma_vol.values * 100, label="EWMA (0.94)", color="#c00000", linewidth=1.1, linestyle="--")

    ax.set_title(f"{ticker} — annualized volatility, rolling windows vs EWMA")
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, f"{ticker}_volatility.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nChart saved to {out_path}")


if __name__ == "__main__":
    ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "JPM"
    analyze(ticker)
