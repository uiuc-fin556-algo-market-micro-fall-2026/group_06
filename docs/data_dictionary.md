# Data Dictionary

## Daily panel

`daily.csv` preserves all 25 source fields. Identifiers and flags are text; dates use
`YYYY-MM-DD`. All other columns are numeric. Optional distribution fields may be blank.
Returns are simple decimal returns, not percentage-point values or log returns.

| Source field | Output field | Meaning and unit |
| --- | --- | --- |
| DlyCalDt | date | Observation date |
| PERMNO | permno | Permanent security identifier; key together with date |
| Ticker | ticker | Stock ticker used for display and matrix columns after mapping validation |
| DlyRet | return_total | Daily total return including ordinary cash dividends, decimal |
| DlyRetx | return_price | Daily return excluding ordinary cash dividends, decimal |
| DlyPrc | price | Source daily price, US dollars per share; not made cumulative-adjusted |
| DlyVol | volume | Daily share volume |
| DlyCap | market_cap_thousands | Daily security market capitalization, thousands of US dollars |
| sprtrn | market_return_price | S&P 500 price-index return excluding dividends, decimal |
| PERMCO | permco | Permanent company identifier; not the security-level key |
| HdrCUSIP | header_cusip | Source header CUSIP identifier, preserved as text |
| DlyPrcFlg | price_flag | Source price flag, preserved as text |
| DlyRetMissFlg | return_missing_flag | Source return availability flag; NA means return available |
| DlyRetDurFlg | return_duration_flag | Source return duration flag; preserved as text |
| DlyOrdDivAmt | ordinary_dividend | Ordinary cash dividend amount, US dollars per share |
| DlyFacPrc | price_adjustment_factor | Daily price adjustment factor; not a cumulative factor |
| DlyClose | close | Source close, US dollars per share |
| DlyLow | low | Source daily low, US dollars per share |
| DlyHigh | high | Source daily high, US dollars per share |
| DlyBid | bid | Source bid, US dollars per share |
| DlyAsk | ask | Source ask, US dollars per share |
| DlyOpen | open | Source open, US dollars per share |
| DlyPrcVol | price_volume | Source price-volume measure, retained without recalculation |
| DisDivAmt | distribution_dividend | Source distribution dividend amount per share; blank retained |
| DisFacPr | distribution_price_factor | Source distribution price factor; blank retained |

`market_daily.csv` contains only `date` and `market_return_price`, with one record per
date. `returns_daily.csv` contains `date` followed by one `return_total` column per ticker.

## Monthly stock panel

`monthly.csv` has one row per security and observed month. Returns include the daily
return assigned to each observation date, including a month's first observed date.

| Field | Definition |
| --- | --- |
| month | Observed month, YYYY-MM |
| permno | Security identifier |
| ticker | Validated ticker label |
| first_trading_date | First observed source date in the month |
| last_trading_date | Last observed source date in the month |
| observations | Number of daily source observations in the month |
| return_total | Product of 1 + daily total returns, minus 1 |
| return_price | Product of 1 + daily price returns, minus 1 |
| price_month_end | Price on last_trading_date, US dollars per share |
| market_cap_thousands_month_end | Market cap on last_trading_date, thousands of US dollars |
| volume_total | Sum of observed daily share volume |

`returns_monthly.csv` contains `month` followed by one monthly total-return column per
ticker. `market_monthly.csv` contains `month`, `first_trading_date`, `last_trading_date`,
`observations`, and compounded `market_return_price` from the deduplicated benchmark.

Month-end labels mean the last observed date, which is recorded explicitly. Neither
stock nor market monthly outputs assert independent exchange-calendar completeness.

## Missing values and units

- Blank distribution fields remain blank, not zero. Required blanks stop processing.
- Literal flags such as NA remain strings. There is no global NA-to-missing conversion.
- Convert market capitalization from thousands of dollars to dollars by multiplying
  by 1,000, or to billions of dollars by dividing by 1,000,000.
- To display decimal returns as percentages, apply percentage formatting; do not
  change the underlying numeric values.
- When importing a CSV into spreadsheet software, explicitly import identifiers as
  text so that the application does not remove leading zeros.

Definitions: [CRSP Stock Database Format 2.0 Guide](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf),
[CRSP Historical Indexes Guide](https://www.crsp.org/crsp_pdf/crsp-historical-indexes-guide/).
