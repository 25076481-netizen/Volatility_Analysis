"""
Daily multi-stock Z-score / volatility screener.

Pulls a basket of names, and for each one reports:
    - today's return Z-score (vs its own trailing 60d mean/std) and zone
    - current 20d annualized volatility
    - current 20d vol as a percentile of its own trailing 1y vol history
      ("vol percentile" — is today's volatility high or low *for this name*,
      not in absolute terms, since a bank stock and a biotech have very
      different "normal" vol levels)

Sorts by |z| so the most notable names float to the top — this is the kind
of thing you could plausibly run every morning as a watchlist screen.

Usage:
    python3 05_multi_stock_screener.py
    python3 05_multi_stock_screener.py AAPL MSFT JPM GS XOM
"""
import sys
import os

from utils import fetch_prices, log_returns, annualize_vol

OUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# a small cross-sector basket relevant to a generalist IB internship:
# banks, tech, energy, healthcare, consumer
DEFAULT_BASKET = [
    "JPM", "GS", "MS",       # financials
    "AAPL", "MSFT", "NVDA",  # tech
    "XOM", "CVX",            # energy
    "JNJ", "PFE",            # healthcare
    "KO", "PG",              # consumer staples
]

ROLLING_WINDOW = 60
VOL_WINDOW = 20


def zscore_zone(z):
    az = abs(z)
    if az >= 3:
        return "Extreme"
    if az >= 2:
        return "Elevated"
    if az >= 1:
        return "Watch"
    return "Normal"


def screen(tickers, period="1y"):
    prices = fetch_prices(tickers, period=period)
    rets = log_returns(prices)

    rows = []
    for ticker in tickers:
        r = rets[ticker].dropna()
        if len(r) < ROLLING_WINDOW + 5:
            continue

        roll_mean = r.rolling(ROLLING_WINDOW).mean()
        roll_std = r.rolling(ROLLING_WINDOW).std()
        z = (r - roll_mean) / roll_std
        latest_z = z.iloc[-1]

        vol_20d = annualize_vol(r.rolling(VOL_WINDOW).std())
        current_vol = vol_20d.iloc[-1]
        vol_percentile = (vol_20d.dropna() <= current_vol).mean()

        rows.append({
            "ticker": ticker,
            "last_return_pct": r.iloc[-1] * 100,
            "z": latest_z,
            "zone": zscore_zone(latest_z),
            "vol_20d_pct": current_vol * 100,
            "vol_percentile": vol_percentile * 100,
        })

    rows.sort(key=lambda row: abs(row["z"]), reverse=True)
    _print_table(rows)
    _save_csv(rows)
    return rows


def _print_table(rows):
    print(f"\n=== Daily Z-score / volatility screen ({len(rows)} names) ===\n")
    header = f"{'Ticker':<8}{'Return':>9}{'Z-score':>10}{'Zone':>10}{'20d Vol':>10}{'Vol %ile':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['ticker']:<8}{row['last_return_pct']:>8.2f}%{row['z']:>10.2f}"
              f"{row['zone']:>10}{row['vol_20d_pct']:>9.1f}%{row['vol_percentile']:>9.1f}%")

    flagged = [r for r in rows if r["zone"] in ("Elevated", "Extreme")]
    if flagged:
        names = ", ".join(r["ticker"] for r in flagged)
        print(f"\nFlagged for review today: {names}")
    else:
        print("\nNo names in the Elevated/Extreme zone today.")


def _save_csv(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "daily_screen.csv")
    with open(out_path, "w") as f:
        f.write("ticker,last_return_pct,z,zone,vol_20d_pct,vol_percentile\n")
        for row in rows:
            f.write(f"{row['ticker']},{row['last_return_pct']:.4f},{row['z']:.4f},"
                    f"{row['zone']},{row['vol_20d_pct']:.4f},{row['vol_percentile']:.4f}\n")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    basket = [a.upper() for a in sys.argv[1:]] or DEFAULT_BASKET
    screen(basket)
