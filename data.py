"""Download daily SPY OHLCV from Yahoo Finance and cache it to SPY.csv."""

import pandas as pd
import yfinance as yf


def load(ticker="SPY", start="2015-01-01", end="2025-01-01", path=None):
    """Split- and dividend-adjusted daily bars. `end` is exclusive."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):   # newer yfinance adds a ticker level
        df.columns = df.columns.droplevel(1)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(path or f"{ticker}.csv")
    return df


if __name__ == "__main__":
    df = load()
    print(f"Saved {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")
