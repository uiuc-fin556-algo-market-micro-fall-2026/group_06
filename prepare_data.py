"""Validate and prepare the FIN 556 daily stock panel and monthly returns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
COLUMN_MAP = {
    "DlyCalDt": "date",
    "PERMNO": "permno",
    "Ticker": "ticker",
    "DlyRet": "return_total",
    "DlyRetx": "return_price",
    "DlyPrc": "price",
    "DlyVol": "volume",
    "DlyCap": "market_cap_thousands",
    "sprtrn": "market_return_price",
    "PERMCO": "permco",
    "HdrCUSIP": "header_cusip",
    "DlyPrcFlg": "price_flag",
    "DlyRetMissFlg": "return_missing_flag",
    "DlyRetDurFlg": "return_duration_flag",
    "DlyOrdDivAmt": "ordinary_dividend",
    "DlyFacPrc": "price_adjustment_factor",
    "DlyClose": "close",
    "DlyLow": "low",
    "DlyHigh": "high",
    "DlyBid": "bid",
    "DlyAsk": "ask",
    "DlyOpen": "open",
    "DlyPrcVol": "price_volume",
    "DisDivAmt": "distribution_dividend",
    "DisFacPr": "distribution_price_factor",
}
TEXT_COLUMNS = {
    "permno", "permco", "ticker", "header_cusip", "price_flag",
    "return_missing_flag", "return_duration_flag",
}
OPTIONAL_NUMERIC_COLUMNS = {"distribution_dividend", "distribution_price_factor"}
RETURN_COLUMNS = ("return_total", "return_price", "market_return_price")


def load_daily(path: Path) -> pd.DataFrame:
    """Read source strings first so the literal CRSP flag NA is preserved."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(set(COLUMN_MAP) - set(raw.columns))
    unexpected = sorted(set(raw.columns) - set(COLUMN_MAP))
    if missing or unexpected:
        raise ValueError(f"Source schema mismatch: missing={missing}, unexpected={unexpected}")
    if raw.empty:
        raise ValueError("The source dataset has no observations.")

    daily = raw.rename(columns=COLUMN_MAP).loc[:, list(COLUMN_MAP.values())].copy()
    for column in daily:
        daily[column] = daily[column].str.strip()
    for column in TEXT_COLUMNS:
        if daily[column].eq("").any():
            raise ValueError(f"Missing required text values in {column}.")
    for column in ("permno", "permco"):
        if not daily[column].str.fullmatch(r"\d+").all():
            raise ValueError(f"Invalid identifier in {column}.")

    if not daily["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must use YYYY-MM-DD format.")
    daily["date"] = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="raise")

    numeric_columns = set(daily.columns) - TEXT_COLUMNS - {"date"}
    for column in sorted(numeric_columns):
        values = daily[column]
        if column in OPTIONAL_NUMERIC_COLUMNS:
            values = values.replace("", np.nan)
        elif values.eq("").any():
            raise ValueError(f"Missing required numeric values in {column}.")
        try:
            daily[column] = pd.to_numeric(values, errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid numeric values in {column}.") from error
        populated = daily[column].dropna()
        if not np.isfinite(populated).all():
            raise ValueError(f"Non-finite numeric values in {column}.")
        if column not in OPTIONAL_NUMERIC_COLUMNS and daily[column].isna().any():
            raise ValueError(f"Missing required numeric values in {column}.")

    if daily.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate PERMNO/date records; resolve duplicates in the source.")
    for column in RETURN_COLUMNS:
        if daily[column].lt(-1).any():
            raise ValueError(f"Returns below -100% in {column}.")
    if daily["volume"].lt(0).any() or daily["volume"].mod(1).ne(0).any():
        raise ValueError("Volume must contain nonnegative integer share counts.")
    daily["volume"] = daily["volume"].astype("int64")
    if daily["market_cap_thousands"].lt(0).any():
        raise ValueError("Market capitalization cannot be negative.")

    if daily.groupby("permno")["ticker"].nunique().gt(1).any():
        raise ValueError("A PERMNO changes ticker; resolve labels before building ticker matrices.")
    if daily.groupby("ticker")["permno"].nunique().gt(1).any():
        raise ValueError("A ticker maps to multiple PERMNOs; ticker matrices would be ambiguous.")
    if daily["ticker"].isin(["date", "month"]).any():
        raise ValueError("Ticker conflicts with a reserved matrix column name.")
    if daily.groupby("date")["market_return_price"].nunique().gt(1).any():
        raise ValueError("Conflicting market returns for the same date.")

    stock_count = daily["permno"].nunique()
    if daily.groupby("date")["permno"].nunique().ne(stock_count).any():
        raise ValueError("Incomplete shared date coverage; missing stock/date observations are not filled.")
    return daily.sort_values(["permno", "date"]).reset_index(drop=True)


def compound_returns(values: pd.Series) -> float:
    """Compound complete simple returns; never sum returns or skip missing days."""
    if values.empty or values.isna().any() or not np.isfinite(values).all():
        raise ValueError("Compounding requires a nonempty series of finite returns.")
    if values.lt(-1).any():
        raise ValueError("A simple return cannot be below -100%.")
    return float(np.prod(1.0 + values.to_numpy(dtype=float)) - 1.0)


def build_market_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Keep one benchmark observation per date, rather than one per stock."""
    return (
        daily.loc[:, ["date", "market_return_price"]]
        .drop_duplicates("date")
        .sort_values("date")
        .reset_index(drop=True)
    )


def build_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound returns, sum volume, and retain last observed prices and caps."""
    frame = daily.sort_values(["permno", "date"]).copy()
    frame["month"] = frame["date"].dt.strftime("%Y-%m")
    monthly = frame.groupby(["permno", "ticker", "month"], as_index=False).agg(
        first_trading_date=("date", "min"),
        last_trading_date=("date", "max"),
        observations=("date", "size"),
        return_total=("return_total", compound_returns),
        return_price=("return_price", compound_returns),
        price_month_end=("price", "last"),
        market_cap_thousands_month_end=("market_cap_thousands", "last"),
        volume_total=("volume", "sum"),
    )
    columns = ["month", "permno", "ticker"] + [
        column for column in monthly if column not in {"month", "permno", "ticker"}
    ]
    return monthly.loc[:, columns].sort_values(["permno", "month"]).reset_index(drop=True)


def build_market_monthly(market_daily: pd.DataFrame) -> pd.DataFrame:
    """Compound the deduplicated price-return benchmark once per month."""
    frame = market_daily.sort_values("date").copy()
    frame["month"] = frame["date"].dt.strftime("%Y-%m")
    return frame.groupby("month", as_index=False).agg(
        first_trading_date=("date", "min"),
        last_trading_date=("date", "max"),
        observations=("date", "size"),
        market_return_price=("market_return_price", compound_returns),
    )


def build_return_matrix(frame: pd.DataFrame, period_column: str = "date") -> pd.DataFrame:
    """Pivot total returns into one column per validated ticker."""
    matrix = frame.pivot(index=period_column, columns="ticker", values="return_total")
    if matrix.isna().any().any():
        raise ValueError("Return matrix contains missing stock/period observations.")
    matrix = matrix.sort_index().sort_index(axis=1)
    matrix.columns.name = None
    return matrix.reset_index()


def source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(input_path: Path, output_dir: Path) -> dict:
    """Validate all transformations before writing deterministic CSV outputs."""
    input_path = input_path.resolve()
    output_dir = output_dir.resolve()
    initial_hash = source_sha256(input_path)
    daily = load_daily(input_path)
    market_daily = build_market_daily(daily)
    monthly = build_monthly(daily)
    outputs = {
        "daily.csv": daily,
        "returns_daily.csv": build_return_matrix(daily),
        "monthly.csv": monthly,
        "returns_monthly.csv": build_return_matrix(monthly, "month"),
        "market_daily.csv": market_daily,
        "market_monthly.csv": build_market_monthly(market_daily),
    }
    if input_path in [(output_dir / name).resolve() for name in outputs]:
        raise ValueError("The output directory would overwrite the source file.")
    if source_sha256(input_path) != initial_hash:
        raise ValueError("The source changed while it was being processed; rerun preparation.")

    report = {
        "source_file": input_path.name,
        "source_sha256": initial_hash,
        "source_unchanged": True,
        "daily_rows": len(daily),
        "securities": int(daily["permno"].nunique()),
        "observed_dates": int(daily["date"].nunique()),
        "observed_months": int(monthly["month"].nunique()),
        "date_start": daily["date"].min().strftime("%Y-%m-%d"),
        "date_end": daily["date"].max().strftime("%Y-%m-%d"),
        "duplicate_security_dates": 0,
        "missing_required_values": 0,
        "shared_dates_aligned": True,
        "exchange_calendar_verified": False,
        "market_return_conflicts": 0,
        "nonunit_daily_price_factors": int(daily["price_adjustment_factor"].ne(1).sum()),
        "return_missing_flags": {
            str(key): int(value)
            for key, value in daily["return_missing_flag"].value_counts().sort_index().items()
        },
        "optional_missing_values": {
            column: int(daily[column].isna().sum()) for column in sorted(OPTIONAL_NUMERIC_COLUMNS)
        },
        "security_mapping": daily[["permno", "ticker"]].drop_duplicates().to_dict("records"),
        "outputs": {
            name: {"rows": len(frame), "columns": len(frame.columns)}
            for name, frame in outputs.items()
        },
        "conventions": {
            "stock_returns": "Total returns including ordinary cash dividends; decimal units.",
            "market_returns": "S&P 500 price returns excluding dividends; decimal units.",
            "market_cap": "Thousands of US dollars.",
            "monthly_coverage": "Observed dates only; complete exchange months are not independently verified.",
            "missing_data": "Optional distribution blanks stay blank; required missing values stop processing.",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(
            output_dir / name, index=False, encoding="utf-8", date_format="%Y-%m-%d",
            float_format="%.15g", na_rep="", lineterminator="\n",
        )
    (output_dir / "quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data.csv", help="Source CSV path.")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data" / "processed", help="Processed output directory."
    )
    args = parser.parse_args()
    try:
        report = prepare(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    print(
        f"Prepared {report['daily_rows']:,} daily observations for {report['securities']} securities "
        f"across {report['observed_dates']:,} dates and {report['observed_months']} months."
    )
    print(f"Outputs: {args.output_dir.resolve()}")
    print(f"Source SHA-256: {report['source_sha256']}")


if __name__ == "__main__":
    main()
