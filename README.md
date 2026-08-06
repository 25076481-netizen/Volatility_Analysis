# Volatility & Z-Score Analysis Toolkit

A small collection of Python scripts for equity volatility analysis, built while
prepping for an investment banking internship. Covers Z-score ("z-zone") return
screening, historical/EWMA volatility, VaR & CVaR, and the classical
chi-square / t-test / F-test hypothesis tests, all run against live data pulled
from Yahoo Finance.

## Setup

```bash
pip3 install yfinance numpy pandas scipy matplotlib
```

No API key required — `yfinance` pulls free (delayed) data from Yahoo Finance.

## Folder structure

```
Volatility_Analysis/
├── utils.py                      shared data fetch + return/vol helpers
├── 01_zscore_volatility.py       Z-score / zone analysis + chart
├── 02_historical_volatility.py   rolling vs. EWMA volatility + chart
├── 03_var_cvar.py                parametric / historical / Monte Carlo VaR + CVaR
├── 04_hypothesis_tests.py        chi-square, t-test, F-test, Levene
├── 05_multi_stock_screener.py    cross-sector daily Z-score screen -> CSV
└── output/                       generated charts (.png) and daily_screen.csv
```

## Usage

All scripts take a stock ticker (or two) as a command-line argument and default
to a sensible ticker if you leave it out.

```bash
cd Volatility_Analysis

# 1. Rolling Z-score of daily returns, bucketed into Normal/Watch/Elevated/Extreme
python3 01_zscore_volatility.py AAPL

# 2. Historical volatility: 20d/60d/252d rolling vs. EWMA (RiskMetrics)
python3 02_historical_volatility.py AAPL

# 3. 1-day VaR & CVaR/Expected Shortfall on a $ position, three methods
python3 03_var_cvar.py AAPL 1000000

# 4. Hypothesis tests — chi-square (variance shift), t-test (mean return),
#    F-test + Levene (volatility comparison between two names)
python3 04_hypothesis_tests.py JPM GS

# 5. Cross-sector daily screener — ranks a basket of tickers by |Z-score|
python3 05_multi_stock_screener.py AAPL MSFT JPM GS XOM
```

Scripts `01` and `02` save a chart to `output/<TICKER>_zscore.png` /
`output/<TICKER>_volatility.png`. Script `05` writes `output/daily_screen.csv`.
Scripts `03` and `04` print results to the terminal only (no chart).

## Methodology notes

- Returns are **daily log returns**, `r_t = ln(P_t / P_{t-1})`.
- Volatility is annualized by `sqrt(252)`; return drift by `x252` (US trading days).
- Z-score zones: `|z|<1` Normal, `1–2` Watch, `2–3` Elevated, `>3` Extreme.
- Parametric VaR and the classic F-test assume normally distributed returns —
  the toolkit deliberately also reports historical/empirical figures (and
  Levene's test) alongside them, since real equity returns are fat-tailed and
  the two approaches noticeably diverge in the tails.

## Limitations

- Data is free, delayed Yahoo Finance data — fine for learning/prototyping,
  not for production trading or client-facing risk reporting.
- All statistics are backward-looking (rolling windows / historical samples)
  and will lag genuine regime changes.
- Sample windows and confidence levels are demonstration defaults, not
  calibrated to any firm's actual risk policy.
