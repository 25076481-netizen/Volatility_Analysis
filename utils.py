"""Shared data + math helpers for the volatility / Z-score analysis scripts.

All prices come from Yahoo Finance via yfinance (free, no API key). Every
script in this folder imports from here so the fetch/annualization logic
only lives in one place.
"""
import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252
EWMA_LAMBDA = 0.94  # RiskMetrics default decay factor


def fetch_prices(tickers, period="2y", interval="1d"):
    """Download adjusted close prices for one or more tickers.

    Returns a DataFrame indexed by date, one column per ticker, regardless
    of whether `tickers` is a single symbol or a list.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    raw = yf.download(
        tickers, period=period, interval=interval,
        auto_adjust=True, progress=False, group_by="ticker",
    )
    prices = pd.concat({t: raw[t]["Close"] for t in tickers}, axis=1)
    prices.columns = tickers
    return prices.dropna(how="all")


def log_returns(prices):
    """Daily log returns. Preferred over simple returns for vol/Z work
    because they're additive across time and better approximate normality.
    """
    return np.log(prices / prices.shift(1)).dropna()


def annualize_vol(daily_std, periods=TRADING_DAYS_PER_YEAR):
    return daily_std * np.sqrt(periods)


def annualize_return(daily_mean, periods=TRADING_DAYS_PER_YEAR):
    return daily_mean * periods


def ewma_volatility(returns, lam=EWMA_LAMBDA):
    """RiskMetrics-style EWMA volatility: recent shocks get more weight
    than a flat rolling window, so it reacts faster to vol regime changes.
    """
    var = returns.var()
    ewma_var = returns.pow(2).ewm(alpha=(1 - lam), adjust=False).mean()
    ewma_var.iloc[0] = var
    return np.sqrt(ewma_var)
