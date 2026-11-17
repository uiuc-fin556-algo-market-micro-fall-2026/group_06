"""Read the daily stock CSV and calculate trailing indicators."""
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {
    "Ticker": "ticker", "DlyCalDt": "date", "DlyOpen": "open",
    "DlyHigh": "high", "DlyLow": "low", "DlyClose": "close",
    "DlyVol": "volume", "sprtrn": "market_return", "Split": "split",
}


def project_path(folder):
    local = Path(folder) / "data/project-path.txt"
    value = os.environ.get("FIN556_PROJECT_PATH")
    return Path(value or (local.read_text().strip() if local.is_file() else Path(folder).parent)).expanduser()


def stock_path(folder, project=None):
    project = Path(project) if project is not None else project_path(folder)
    candidates = [project / "data/data_dashboard/data_preML.csv", project / "data.csv",
                  Path(folder) / "data/stocks.csv"]
    return next((p for p in candidates if p.is_file()), candidates[0])


def fingerprint(path):
    try:
        stat = Path(path).expanduser().stat()
        return stat.st_size, stat.st_mtime_ns
    except OSError:
        return None


def load_stocks(path):
    try:
        source = BytesIO(path) if isinstance(path, bytes) else Path(path).expanduser()
        wanted = set(COLUMNS) | {"DlyRet", "RET_1"}
        raw = pd.read_csv(source, usecols=lambda c: c in wanted, keep_default_na=False)
    except (OSError, ValueError, UnicodeError) as error:
        raise ValueError("Cannot read the stock CSV. Check the path in Data settings.") from error
    required = {"Ticker", "DlyCalDt", "DlyClose", "sprtrn"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError("Missing stock columns: " + ", ".join(missing))
    return_column = "DlyRet" if "DlyRet" in raw else "RET_1"
    if return_column not in raw:
        raise ValueError("The stock CSV needs DlyRet or RET_1 returns.")
    df = raw.reindex(columns=COLUMNS).rename(columns=COLUMNS)
    df["return"] = raw[return_column]
    if "Split" not in raw:
        df = df.drop(columns="split")
    df["ticker"] = df.ticker.astype("string").str.strip().str.upper()
    df["date"] = pd.to_datetime(df.date, errors="coerce", format="mixed", utc=True).dt.tz_localize(None).dt.normalize()
    if df.empty or df.date.isna().any() or df.ticker.isna().any() or df.ticker.eq("").any():
        raise ValueError("Stock data is empty or has invalid dates/tickers.")
    if df.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate stock/date rows found. Resolve them in the source file.")
    for column in ["open", "high", "low", "close", "volume", "return", "market_return"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if df[["close", "return", "market_return"]].isna().any().any():
        raise ValueError("Missing or invalid close/return values. No missing returns are filled in.")
    if df.close.le(0).any() or df[["return", "market_return"]].lt(-1).any().any():
        raise ValueError("Prices must be positive and returns cannot be below −100%.")
    if df.groupby("date").market_return.nunique().gt(1).any():
        raise ValueError("S&P 500 returns disagree across stocks on the same date.")
    if df.groupby("date").ticker.nunique().ne(df.ticker.nunique()).any():
        raise ValueError("Stocks have different date coverage. Check the missing stock/date rows.")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    prices = df[["open", "high", "low", "close"]]
    invalid_candles = prices.notna().all(axis=1) & (
        prices.min(axis=1).le(0) | df.high.lt(prices.max(axis=1)) | df.low.gt(prices.min(axis=1)))
    df.loc[invalid_candles, ["open", "high", "low"]] = np.nan
    df.loc[df.volume.lt(0), "volume"] = np.nan
    groups = df.groupby("ticker")
    for window in [20, 50, 200]:
        df[f"SMA {window}"] = groups.close.transform(lambda s: s.rolling(window).mean())
    df["Volatility"] = groups["return"].transform(lambda s: s.rolling(20).std(ddof=1) * np.sqrt(252))
    differences = groups.close.pct_change(fill_method=None).sub(df["return"]).abs().gt(.1)
    audit = {"Rows": len(df), "Stocks": df.ticker.nunique(), "Trading dates": df.date.nunique(),
             "Duplicate stock/date rows": 0, "Invalid candles hidden": int(invalid_candles.sum()),
             "Price/return differences over 10 percentage points": int(differences.sum())}
    df.attrs["return_column"] = return_column
    df.attrs["price_basis"] = "split-adjusted" if return_column == "RET_1" else "as supplied"
    return df, audit


def sectors(project):
    names = {"Tech": "Technology", "Consumption": "Consumer", "Finance": "Finance",
             "Energy": "Energy", "Utilities": "Utilities"}
    members = {}
    for suffix, name in names.items():
        path = Path(project) / f"data/data_dashboard/data_preML_{suffix}.csv"
        if path.is_file():
            members[name] = sorted(pd.read_csv(path, usecols=["Ticker"]).Ticker.unique())
    return members


def buy_hold(df, members, expected_days, first_date, last_date):
    selected = df[df.ticker.isin(members) & df.date.between(pd.Timestamp(first_date), pd.Timestamp(last_date))]
    prices = selected.pivot(index="date", columns="ticker", values="close")
    if len(prices) != expected_days or set(prices) != set(members) or prices.isna().any().any():
        raise ValueError("Stock dates do not match the saved backtest; benchmark omitted.")
    if prices.index[0] != pd.Timestamp(first_date) or prices.index[-1] != pd.Timestamp(last_date):
        raise ValueError("Benchmark start or end date differs from the saved backtest.")
    wealth = prices.div(prices.iloc[0]).mean(axis=1)
    returns = wealth.pct_change(fill_method=None)
    returns.iloc[0] = 0  # The notebook's benchmark starts at the first observed close.
    return returns


def comparison(df, tickers, start, end, benchmark=True):
    selected = df[df.ticker.isin(tickers) & df.date.between(pd.Timestamp(start), pd.Timestamp(end))]
    returns = selected.pivot(index="date", columns="ticker", values="return")
    prices = selected.pivot(index="date", columns="ticker", values="close")
    if benchmark:
        returns["S&P 500"] = selected.groupby("date").market_return.first()
    return returns, prices


def historical_index(returns):
    periods = returns.copy()
    periods.iloc[0] = 0  # The first date is the starting point, not an earned return.
    return 100 * (1 + periods).cumprod(skipna=False)
