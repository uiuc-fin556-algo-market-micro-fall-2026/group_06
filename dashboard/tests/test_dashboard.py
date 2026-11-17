"""Small artificial fixtures test calculations and the app. No model results are shipped."""
import json
import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import market
import results
import notebooks

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def stock_csv(tmp_path):
    dates = pd.bdate_range("2022-01-03", periods=300)
    frames = []
    for i, ticker in enumerate(["AAA", "BBB"]):
        close = 100 + np.arange(len(dates)) * (i + 1) / 10
        frames.append(pd.DataFrame({"Ticker": ticker, "DlyCalDt": dates, "DlyClose": close,
                                    "DlyOpen": close, "DlyHigh": close + 1, "DlyLow": close - 1,
                                    "DlyVol": 1000, "DlyRet": np.sin(np.arange(len(dates))) / 100,
                                    "sprtrn": np.cos(np.arange(len(dates))) / 100}))
    path = tmp_path / "stocks.csv"
    pd.concat(frames).to_csv(path, index=False)
    return path


@pytest.fixture
def equity():
    return pd.DataFrame({"timestamp": pd.bdate_range("2023-01-02", periods=5),
                         "ticker": "AAA", "model": "Test model", "equity": [100, 110, 99, 108.9, 110],
                         "split": "test", "timeframe": "daily"})


def test_stock_data_and_trailing_indicators(stock_csv):
    frame, audit = market.load_stocks(stock_csv)
    assert audit["Rows"] == 600 and audit["Stocks"] == 2
    a = frame[frame.ticker.eq("AAA")]
    assert a["SMA 20"].iloc[:19].isna().all()
    assert a["SMA 20"].iloc[19] == pytest.approx(a.close.iloc[:20].mean())
    assert a.Volatility.iloc[19] == pytest.approx(a["return"].iloc[:20].std(ddof=1) * np.sqrt(252))
    # Adding later observations must not change already-computed features.
    raw = pd.read_csv(stock_csv)
    raw = raw[raw.DlyCalDt <= str(a.date.iloc[70].date())]
    raw.to_csv(stock_csv, index=False)
    earlier, _ = market.load_stocks(stock_csv)
    expected = frame[frame.date <= a.date.iloc[70]].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, expected)


def test_uploaded_csv_matches_disk_file(stock_csv):
    disk, _ = market.load_stocks(stock_csv)
    uploaded, _ = market.load_stocks(stock_csv.read_bytes())
    pd.testing.assert_frame_equal(uploaded, disk)


def test_stock_file_lookup(tmp_path):
    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    assert market.stock_path(dashboard, tmp_path) == tmp_path / "data/data_dashboard/data_preML.csv"
    (tmp_path / "data.csv").write_text("repository data")
    assert market.stock_path(dashboard, tmp_path) == tmp_path / "data.csv"
    (dashboard / "data").mkdir()
    (dashboard / "data/stocks.csv").write_text("local data")
    assert market.stock_path(dashboard, tmp_path) == tmp_path / "data.csv"
    current = tmp_path / "data/data_dashboard/data_preML.csv"
    current.parent.mkdir(parents=True)
    current.write_text("current data")
    assert market.stock_path(dashboard, tmp_path) == current


def test_current_stock_schema(stock_csv):
    frame = pd.read_csv(stock_csv).rename(columns={"DlyRet": "RET_1"})
    frame["Split"] = "Train"
    frame.to_csv(stock_csv, index=False)
    loaded, audit = market.load_stocks(stock_csv)
    assert loaded.attrs["return_column"] == "RET_1" and audit["Stocks"] == 2
    assert loaded.split.eq("Train").all()
    assert not any(c.startswith("TARGET") for c in loaded)


def test_fixed_weight_buy_hold_and_coverage():
    dates = pd.bdate_range("2024-01-02", periods=3)
    frame = pd.DataFrame({"date": list(dates) * 2, "ticker": ["AAA"] * 3 + ["BBB"] * 3,
                          "close": [100, 110, 120, 100, 90, 80]})
    returns = market.buy_hold(frame, ["AAA", "BBB"], 3, dates[0], dates[-1])
    assert returns.tolist() == pytest.approx([0, 0, 0])
    with pytest.raises(ValueError, match="dates do not match"):
        market.buy_hold(frame.iloc[1:], ["AAA", "BBB"], 3, dates[0], dates[-1])


@pytest.mark.parametrize("problem", ["duplicate", "date", "return", "benchmark", "coverage"])
def test_invalid_stocks_are_rejected(stock_csv, problem):
    frame = pd.read_csv(stock_csv)
    if problem == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif problem == "date":
        frame.loc[0, "DlyCalDt"] = "bad date"
    elif problem == "return":
        frame.loc[0, "DlyRet"] = np.nan
    elif problem == "benchmark":
        frame.loc[0, "sprtrn"] = .8
    else:
        frame = frame.iloc[1:]
    frame.to_csv(stock_csv, index=False)
    with pytest.raises(ValueError):
        market.load_stocks(stock_csv)


def test_historical_base_date_is_not_an_earned_return():
    assert market.historical_index(pd.Series([.5, .1, -.1])).tolist() == pytest.approx([100, 110, 99])


def test_metrics_compound_and_include_initial_loss():
    stat = results.metrics(pd.Series([-.1, .1]))
    assert stat["Total return"] == pytest.approx(-.01)
    assert stat["Max drawdown"] == pytest.approx(-.1)
    assert np.isnan(stat["Annual return"])
    assert np.isnan(results.metrics(pd.Series([.01] * 10))["Sharpe"])
    r = pd.Series([.01, -.005] * 126)
    stat = results.metrics(r, .04)
    assert stat["Annual return"] == pytest.approx((1 + r).prod() - 1)
    assert stat["Sharpe"] == pytest.approx((r.mean() - (1.04 ** (1 / 252) - 1)) / r.std(ddof=1) * np.sqrt(252))


@pytest.mark.parametrize("values", [[], [.1, np.nan], [-1.5], [float("inf")]])
def test_invalid_metric_inputs(values):
    with pytest.raises(ValueError):
        results.metrics(pd.Series(values, dtype=float))


def test_equity_and_return_schemas(equity):
    frame, _ = results.prepare_result(equity, {})
    assert np.isnan(frame["return"].iloc[0])
    assert frame["return"].iloc[1] == pytest.approx(.1)
    frame, _ = results.prepare_result(equity, {"initial_capital": 125, "equity_convention": "end_of_day"})
    assert frame["return"].iloc[0] == pytest.approx(-.2)
    returns = equity.drop(columns="equity").assign(input_type="returns", strategy_return=.01)
    frame, notes = results.prepare_result(returns, {})
    assert frame.equity.iloc[0] == pytest.approx(101)
    assert any("not a dollar" in note for note in notes)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "training", "intraday", "conflict"])
def test_bad_experiments_do_not_hide_good_ones(tmp_path, equity, problem):
    equity.to_csv(tmp_path / "good.csv", index=False)
    bad = equity.copy()
    if problem == "duplicate":
        bad = pd.concat([bad, bad.iloc[:1]])
    elif problem == "missing":
        bad.loc[0, "equity"] = np.nan
    elif problem == "training":
        bad["split"] = "train"
    elif problem == "intraday":
        bad["timeframe"] = "1m"
    else:
        bad["strategy_return"] = .5
    bad.to_csv(tmp_path / "bad.csv", index=False)
    experiments, errors = results.read_results(tmp_path)
    assert len(experiments) == 1 and errors


def test_comparison_does_not_bridge_missing_dates(tmp_path, equity):
    equity.to_csv(tmp_path / "a.csv", index=False)
    equity.iloc[[0, 1, 3, 4]].to_csv(tmp_path / "b.csv", index=False)
    experiments, _ = results.read_results(tmp_path)
    common, excluded = results.shared_returns(experiments, "2023-01-02", "2023-01-10")
    assert len(common) == 2 and excluded == 3
    assert common.index.min() == pd.Timestamp("2023-01-05")


@pytest.fixture
def app(stock_csv, tmp_path, monkeypatch):
    folder = tmp_path / "backtests"
    folder.mkdir()
    monkeypatch.setenv("FIN556_STOCKS_PATH", str(stock_csv))
    monkeypatch.setenv("FIN556_BACKTEST_DIR", str(folder))
    monkeypatch.setenv("FIN556_PROJECT_PATH", str(tmp_path))
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20), folder


@pytest.mark.parametrize("page", ["Overview", "Stocks", "Backtests"])
def test_all_pages_without_models(app, page):
    at, _ = app
    at.run().radio(key="page").set_value(page).run()
    assert not at.exception and not at.error


def test_candles_and_empty_selection(app):
    at, _ = app
    at.run().radio(key="page").set_value("Stocks").run()
    at.multiselect(key="stocks_All stocks").set_value(["AAA"]).run()
    at.selectbox(key="chart_type").set_value("Candlestick").run()
    assert not at.exception and len(at.get("plotly_chart")) == 1
    at.multiselect(key="stocks_All stocks").set_value([]).run()
    assert not at.exception and at.info


def test_result_pages_with_temporary_fixtures(app, equity):
    at, folder = app
    equity.to_csv(folder / "fixture.csv", index=False)
    (folder / "fixture.json").write_text(json.dumps({"initial_capital": 100, "equity_basis": "net", "costs": "Test fixture only"}))
    at.run().radio(key="page").set_value("Backtests").run()
    assert not at.exception and not at.error
    assert len(at.get("plotly_chart")) == 1


def test_missing_stock_file_keeps_results_page_available(app):
    at, _ = app
    at.run().text_input(key="stock_path").set_value("/no/such/file.csv").run()
    assert not at.error and not at.exception and at.info
    assert len(at.get("file_uploader")) == 1
    at.radio(key="page").set_value("Backtests").run()
    assert not at.exception


@pytest.fixture
def saved_notebook(tmp_path):
    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    metrics = pd.DataFrame({"Period": ["Validation", "Test"], "Year": ["ALL", "ALL"],
        "Initial_Equity_USD": [100, 100], "Ending_Equity_USD": [110, 120], "Total_Return": [.1, .2],
        "Annualized_Return": [.05, .1], "Max_Drawdown": [-.1, -.2], "Sharpe_252": [.7, .9],
        "Trading_Days": [501, 492], "Trades": [5, 6], "Trade_Win_Rate": [.4, .5]})
    initial = pd.DataFrame({"Period": ["Validation", "Test"], "Date": ["2022-01-03", "2024-01-02"], "Equity_USD": [100, 100]})
    source = '''
C8_START_CAPITAL = 100
C8_MAX_POSITIONS = 3
C8_POSITION_FRACTION = .33
C8_MIN_VOTES = 5
C8_MAX_ENTRY_GAP = .025
C8_MAX_HOLD_BARS = 15
C8_ZERO_COSTS = True
def c8_run_stage():
    raise RuntimeError("Notebook code must not run")
cell8_performance_df = None
for _period, _curve in [('Validation', c8_valid_curve), ('Test', c8_test_curve)]:
    pass
'''
    outputs = [{"output_type": "display_data", "data": {"image/png": image}} for _ in range(4)]
    outputs += [{"output_type": "display_data", "data": {"text/html": metrics.to_html()}},
                {"output_type": "display_data", "data": {"text/html": initial.to_html()}},
                {"output_type": "stream", "text": "votes >= 5; next-open gap <= 2.5%; Costs: 0 bps per leg\nTest ends 2025-12-16\nCELL 8 STATUS: COMPLETED"}]
    doc = {"cells": [{"cell_type": "code", "source": source, "outputs": outputs}]}
    path = tmp_path / "pipeline/Data_Elastic Net_Tech.ipynb"
    path.parent.mkdir()
    path.write_text(json.dumps(doc))
    return path


def test_saved_results_keep_periods_separate_without_execution(saved_notebook):
    run = notebooks.read_run(saved_notebook)
    assert notebooks.summary([run], "Test").loc["Elastic Net", "Total return"] == .2
    assert notebooks.summary([run], "Validation").loc["Elastic Net", "Total return"] == .1
    assert len(run.plots["Test"]) == 2 and run.end == "2025-12-16"


@pytest.mark.parametrize("problem", ["failed", "return", "plots", "stale"])
def test_bad_saved_results_are_not_displayed(saved_notebook, problem):
    doc = json.loads(saved_notebook.read_text())
    cell = doc["cells"][0]
    if problem == "failed":
        cell["outputs"].append({"output_type": "error"})
    elif problem == "return":
        cell["outputs"][4]["data"]["text/html"] = cell["outputs"][4]["data"]["text/html"].replace("0.2</td>", "0.9</td>")
    elif problem == "plots":
        cell["outputs"].pop(0)
    else:
        cell["source"] = cell["source"].replace("C8_MIN_VOTES = 5", "C8_MIN_VOTES = 3")
    saved_notebook.write_text(json.dumps(doc))
    runs, errors = notebooks.read_runs(saved_notebook.parent)
    assert not runs and errors


def test_saved_backtest_page(app, saved_notebook, monkeypatch):
    at, _ = app
    monkeypatch.setenv("FIN556_PROJECT_PATH", str(saved_notebook.parent.parent))
    at.run().radio(key="page").set_value("Backtests").run()
    assert not at.exception and not at.error
    assert at.selectbox(key="model").value == "Elastic Net"
    at.radio(key="period").set_value("Validation").run()
    assert not at.exception
