"""Run with: python -m streamlit run app.py"""
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import streamlit as st

import charts
import market
import notebooks
import results

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Dashboard", page_icon="◈", layout="wide")
st.markdown(f"<style>{(ROOT / 'style.css').read_text()}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def stock_data(path, stamp):
    return market.load_stocks(path)


@st.cache_data(show_spinner=False)
def saved_data(folder, stamps):
    return notebooks.read_runs(folder)


@st.cache_data(show_spinner=False)
def sector_data(folder, stamps):
    return market.sectors(folder)


def stamps(folder, pattern):
    return tuple((p.name, market.fingerprint(p)) for p in sorted(Path(folder).glob(pattern)))


def number(value, percent=False):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.2%}" if percent else f"{value:,.2f}"


def cards(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def plot(figure, source=None):
    st.plotly_chart(figure, width="stretch", config={"displaylogo": False})
    if source:
        st.caption(source)


def table(frame):
    percent = ["Total return", "Annual return", "Annual volatility", "Max drawdown", "Win rate"]
    formats = {c: "{:.2%}" for c in percent if c in frame}
    formats.update({c: "{:,.0f}" for c in ["Days", "Periods", "Trades"] if c in frame})
    formats.update({c: "{:,.2f}" for c in ["Final value", "Sharpe"] if c in frame})
    st.table(frame.style.format(formats, na_rep="—"))


def dates(index, key):
    first, last = index.min().date(), index.max().date()
    start = max(first, (pd.Timestamp(last) - pd.DateOffset(years=2)).date())
    left, right = st.columns(2)
    start = left.date_input("Start date", start, min_value=first, max_value=last, key=f"{key}_start")
    end = right.date_input("End date", last, min_value=first, max_value=last, key=f"{key}_end")
    if start > end:
        st.info("Choose a start date before the end date.")
        return None
    return start, end


def benchmark(period):
    if stocks is None or not runs or "Technology" not in sectors:
        return None
    record = runs[0]
    row = record.performance.loc[record.performance.Period.eq(period) & record.performance.Year.eq("ALL")].iloc[0]
    if period == "Test":
        end = record.end
    elif "split" in stocks:
        end = stocks.loc[stocks.split.eq("Validation"), "date"].max()
    else:
        return None
    try:
        returns = market.buy_hold(stocks, sectors["Technology"], int(row.Trading_Days), record.starts[period], end)
    except ValueError:
        return None
    stat = results.metrics(returns)
    stat["Days"] = len(returns)
    stat["Final value"] = row.Initial_Equity_USD * (1 + stat["Total return"])
    return pd.Series(stat)


def overview():
    st.title("Dashboard")
    st.markdown('<p class="muted">Stocks and strategy results.</p>', unsafe_allow_html=True)
    count = stocks.ticker.nunique() if stocks is not None else 0
    coverage = f"{stocks.date.min():%Y}–{stocks.date.max():%Y}" if stocks is not None else "Not loaded"
    cards([("Stocks", str(count)), ("Models", str(len(runs))),
           ("Daily observations", f"{len(stocks):,}" if stocks is not None else "—"), ("Data covers", coverage)])
    st.write("The team is testing whether model-selected trading signals improve on buying and holding stocks. Explore the stock history or review the saved backtests.")
    if runs:
        st.subheader("Latest test results")
        summary = notebooks.summary(runs)
        reference = benchmark("Test")
        if reference is not None:
            summary.loc["Buy and hold"] = reference
        plot(charts.model_returns(summary["Total return"]), "Technology sector · test period starts 2 Jan 2024 and ends 16 Dec 2025.")
        table(summary[["Total return", "Max drawdown", "Sharpe"]])
        st.caption("Model figures come from the saved notebooks. These simulations use zero trading costs." +
                   (" Buy and hold is recomputed from the same nine stocks." if reference is not None else ""))
        st.info("LightGBM allows a 3% entry gap; the other runs use 2.5%. Differences reflect both the model and its run settings.")
    else:
        st.info("Open Data files and choose the team project folder to load its saved notebook results.")
    with st.expander("About this project"):
        st.write("Historical data → features → model-based factor selection → trading signals → backtests. A backtest simulates what those decisions would have earned on past dates.")
        st.write("The current data has 45 stocks in five sectors. The four saved model runs cover nine technology stocks. Training uses 2015–2021, validation uses 2022–2023, and the final test uses 2024–2025.")
        st.write("The notebook rules require five of six selected factors to agree. Entries occur at the next open, with at most three positions. Each validation or test account starts with $100,000.")


def stock_page():
    st.title("Stocks")
    st.write("Choose one stock to see its price, or several to compare their returns.")
    if stocks is None:
        st.info("Choose your stock CSV in Data files to get started.")
        return
    sector = st.selectbox("Sector", ["All stocks", *sorted(sectors)], key="sector")
    options = sorted(stocks.ticker.unique())
    if sector != "All stocks":
        options = [t for t in options if t in sectors[sector]]
    default = [t for t in ["AAPL", "MSFT", "NVDA"] if t in options] or options[:3]
    selected = st.multiselect("Stocks", options, default=default, key=f"stocks_{sector}")
    if not selected:
        st.info("Choose at least one stock.")
        return
    window = dates(pd.DatetimeIndex(stocks.date), "stocks")
    if window is None:
        return
    returns, prices = market.comparison(stocks, selected, *window, benchmark=False)
    if len(returns) < 2:
        st.info("Choose a range with at least two trading dates.")
        return
    if len(selected) == 1:
        ticker = selected[0]
        frame = stocks[stocks.ticker.eq(ticker) & stocks.date.between(pd.Timestamp(window[0]), pd.Timestamp(window[1]))]
        last = frame.iloc[-1]
        cards([("Last close", number(last.close)), ("Last daily return", number(last["return"], True)),
               ("20-day volatility", number(last.Volatility, True))])
        left, right = st.columns(2)
        kind = left.selectbox("Price chart", ["Line", "Candlestick"], key="chart_type")
        averages = right.multiselect("Moving averages", ["SMA 20", "SMA 50", "SMA 200"], default=["SMA 20"])
        plot(charts.price(frame, ticker, kind, averages))
        if st.toggle("Show volume", value=False):
            plot(charts.bars(frame.set_index("date").volume, "Daily trading volume"))
    else:
        if st.checkbox("Include S&P 500", value=True):
            returns, _ = market.comparison(stocks, selected, *window)
        plot(charts.lines(market.historical_index(returns), "Growth from a starting value of 100", height=420))
        st.caption("A line going from 100 to 120 means a 20% gain over the selected dates.")
    stats = pd.DataFrame({name: results.metrics(returns[name].iloc[1:]) for name in returns}).T
    table(stats[["Total return", "Annual volatility", "Max drawdown"]])
    with st.expander("Data and calculations"):
        st.caption(f"Source: {stock_label} · {stocks.date.min():%d %b %Y} to {stocks.date.max():%d %b %Y}. Select earlier dates to explore the full history.")
        if stocks.attrs["return_column"] == "RET_1":
            st.write("Returns use RET_1 from the team's split-adjusted closing prices. Dividends are excluded. The S&P 500 series also excludes dividends.")
        else:
            st.write("Returns use DlyRet, including dividends. S&P 500 returns exclude dividends, so the dividend conventions differ. Share prices are shown as supplied.")
        st.write("Moving averages and volatility use past data only. Volatility uses 20 daily returns and 252 trading days per year. These charts show stock history, not model predictions.")
        st.dataframe(pd.Series(audit, name="Count"), width="stretch")


def daily_results():
    choices = {e.name: e for e in exports}
    names = st.multiselect("Daily experiments", list(choices), default=list(choices), key="daily_runs")
    selected = [choices[name] for name in names]
    if not selected:
        st.info("Choose an experiment.")
        return
    if len({e.ticker for e in selected}) > 1:
        st.info("Compare experiments for the same stock or portfolio.")
        return
    index = selected[0].frame.index
    for e in selected[1:]:
        index = index.union(e.frame.index)
    window = dates(index, "daily")
    if window is None:
        return
    common, omitted = results.shared_returns(selected, *window)
    if len(common) < 2:
        st.info("The experiments need at least two shared return dates.")
        return
    if omitted:
        st.caption(f"Using the longest complete shared date block; {omitted} dates excluded.")
    st.caption("Source: daily CSV exports. Cost assumptions come from each file; risk-free rate is 0% for this comparison.")
    plot(charts.lines(100 * (1 + common).cumprod(), "Growth · pre-period base 100", height=420))
    table(pd.DataFrame({name: results.metrics(common[name]) for name in common}).T)
    with st.expander("Export details"):
        for e in selected:
            st.write(e.name)
            st.write(" ".join(e.notes))
            st.json(e.info)


def backtest_page():
    st.title("Backtests")
    if not runs:
        if exports:
            daily_results()
        else:
            st.info("No saved runs found. Choose the team project folder in Data files.")
        return
    st.write("Choose a model. Its best exit parameters are found automatically.")
    model = st.selectbox("Model", [r.model for r in runs], key="model")
    record = next(r for r in runs if r.model == model)
    import tuning_ui
    tuning_ui.render(project, record)
    with st.expander("Original notebook results"):
        original_results(record)
    if exports:
        with st.expander("Daily CSV results"):
            daily_results()


def original_results(record):
    period = st.radio("Period", ["Test", "Validation"], horizontal=True, key="period")
    years = "2024–2025" if period == "Test" else "2022–2023"
    st.caption(f"{period} {years} · nine technology stocks · simulated results from the saved notebooks.")
    summary = notebooks.summary(runs, period)
    reference = benchmark(period)
    if reference is not None:
        summary.loc["Buy and hold"] = reference
    table(summary)
    model = record.model
    row = summary.loc[model]
    cards([("Total return", number(row["Total return"], True)), ("Max drawdown", number(row["Max drawdown"], True)),
           ("Sharpe", number(row.Sharpe)), ("Trades", f"{int(row.Trades):,}")])
    st.image(record.plots[period][0], width="stretch")
    st.image(record.plots[period][1], width="stretch")
    st.caption("These are the original saved notebook charts. Daily strategy equity CSVs are not in the repository, so date filtering and interactive strategy curves are unavailable for these runs.")
    st.warning("Trading costs are set to zero. Dividends, short borrow and financing are not modeled. Test data ends on 16 Dec 2025.")
    with st.expander("Run settings and source"):
        settings = pd.DataFrame({r.model: {
            "Starting cash (USD)": r.settings["C8_START_CAPITAL"], "Maximum positions": r.settings["C8_MAX_POSITIONS"],
            "Position size (%)": r.settings["C8_POSITION_FRACTION"] * 100,
            "Required votes": r.settings["C8_MIN_VOTES"], "Entry gap limit (%)": r.settings["C8_MAX_ENTRY_GAP"] * 100,
            "Maximum holding days": r.settings["C8_MAX_HOLD_BARS"]} for r in runs}).T
        st.dataframe(settings, width="stretch")
        st.write("LightGBM uses a 3% entry-gap limit; the other runs use 2.5%. Results therefore reflect both the selected factors and the trading settings.")
        st.write("The saved metrics are copied from each notebook's report, including its trade counts and win rate. Sharpe assumes a 0% risk-free rate. Models are not rerun by this app.")
        st.caption(f"Source: pipeline/{record.path.name}")
        st.link_button("View source notebook", "https://github.com/BingqiQue/fin556-project/blob/main/pipeline/" + quote(record.path.name))
        if not record.costs.empty:
            st.write("Saved cost sensitivity: this deducts assumed costs from the existing trades and does not simulate new fills or position sizes.")
            st.dataframe(record.costs, width="stretch")


with st.sidebar:
    st.markdown('<p class="brand">Trading Research</p><p class="muted">University of Illinois</p>', unsafe_allow_html=True)
    page = st.radio("Pages", ["Overview", "Stocks", "Backtests"], label_visibility="collapsed", key="page")
    st.divider()
    with st.expander("Data files"):
        project = Path(st.text_input("Project folder", str(market.project_path(ROOT)), key="project")).expanduser()
        if st.session_state.get("stock_project") != str(project):
            st.session_state.pop("stock_path", None)
            st.session_state["stock_project"] = str(project)
        path = st.text_input("Stock CSV path", os.environ.get("FIN556_STOCKS_PATH", str(market.stock_path(ROOT, project))), key="stock_path")
        uploaded = st.file_uploader("Or choose your stock CSV", type=["csv"])
        st.caption("The project folder contains data/ and pipeline/. Files stay local.")
    if st.button("Refresh", width="stretch"):
        st.cache_data.clear()

stocks, audit = None, None
stock_label = uploaded.name if uploaded is not None else Path(path).name
try:
    if uploaded is not None:
        stocks, audit = stock_data(uploaded.getvalue(), None)
    elif market.fingerprint(path):
        stocks, audit = stock_data(path, market.fingerprint(path))
except ValueError as error:
    st.error(str(error))
sectors = sector_data(str(project), stamps(project / "data/data_dashboard", "data_preML_*.csv"))
runs, errors = saved_data(str(project / "pipeline"), stamps(project / "pipeline", "*.ipynb"))
exports, export_errors = results.read_results(os.environ.get("FIN556_BACKTEST_DIR", str(ROOT / "backtests")))
if errors or export_errors:
    with st.expander("Files to check"):
        for error in errors + export_errors:
            st.warning(error)
with st.sidebar:
    st.caption(f"{stocks.ticker.nunique() if stocks is not None else 0} stocks · {len(runs)} saved model runs")
st.markdown('<div class="course">UIUC / FIN 556</div>', unsafe_allow_html=True)
if page == "Overview":
    overview()
elif page == "Stocks":
    stock_page()
else:
    backtest_page()
st.markdown('<div class="footer">Team data and saved backtests · Local research</div>', unsafe_allow_html=True)
