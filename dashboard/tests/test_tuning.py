"""Execution, selection and data-boundary checks using artificial prices."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

import tuning


@pytest.fixture
def stage():
    return tuning.Stage("Validation", pd.bdate_range("2022-01-03", periods=6), ("AAA",),
                        np.tile([[[100., 101., 99., 100.]]], (6, 1, 1)),
                        ([(0, 100.)], [], [], [], [], []), np.array([.1]), 1000., .33, 3, .025)


def test_entry_is_next_open_and_hold_includes_entry_day(stage):
    stage.bars[2, 0] = [100, 111, 99, 110]
    result = tuning.replay(stage, tuning.Settings(hold=2, fee_bps=0))
    trade = result.trades.iloc[0]
    assert trade.signal_date == stage.dates[0] and trade.entry_date == stage.dates[1]
    assert trade.exit_date == stage.dates[2] and trade.bars_held == 2
    assert result.curve.equity.iloc[0] == 1000
    assert result.metrics["Final value"] == 1030
    assert result.trades.net_profit.sum() == 30


def test_both_levels_hit_uses_stop_and_accounts_for_both_fees(stage):
    stage.bars[1, 0] = [100, 130, 80, 110]
    result = tuning.replay(stage, tuning.Settings(fee_bps=10))
    trade = result.trades.iloc[0]
    assert trade.exit_reason == "Both levels: stop first"
    assert trade.exit_price == pytest.approx(93)
    assert trade.net_profit == pytest.approx(-21 - .3 - .279)
    assert result.metrics["Final value"] == pytest.approx(978.421)
    assert result.metrics["Max drawdown"] < 0


def test_gap_rejection_and_gap_stop_cannot_reenter_same_day(stage):
    stage.bars[1, 0] = [104, 105, 103, 104]
    assert tuning.replay(stage, tuning.Settings()).trades.empty
    stage.bars[1, 0] = [100, 101, 99, 100]
    stage.bars[2, 0] = [90, 94, 89, 92]
    stage.candidates = ([(0, 100.)], [(0, 90.)], [], [], [], [])
    result = tuning.replay(stage, tuning.Settings(fee_bps=0))
    assert len(result.trades) == 1
    assert result.trades.iloc[0].exit_price == 90
    assert result.trades.iloc[0].exit_reason == "Stop at open"


def test_cash_limit_includes_entry_fee(stage):
    stage.fraction = 1.
    # The notebook skips an unaffordable order rather than shrinking it.
    assert tuning.replay(stage, tuning.Settings(fee_bps=1)).trades.empty
    free = tuning.replay(stage, tuning.Settings(fee_bps=0))
    assert free.trades.iloc[0].shares == 10
    assert free.curve.cash.min() == 0


def test_capacity_and_signal_priority(stage):
    stage.tickers = ("AAA", "BBB", "CCC")
    stage.bars = np.tile(stage.bars, (1, 3, 1))
    stage.m = np.array([.1, .1, .1])
    stage.max_positions = 2
    stage.candidates = ([(2, 100.), (0, 100.), (1, 100.)], [], [], [], [], [])
    result = tuning.replay(stage, tuning.Settings(fee_bps=0))
    assert result.trades.ticker.tolist() == ["CCC", "AAA"]
    assert result.curve.positions.max() == 2
    assert result.curve.cash.min() >= 0


def test_period_end_closes_positions_and_disallows_last_day_entry(stage):
    result = tuning.replay(stage, tuning.Settings(hold=30, fee_bps=0))
    assert result.trades.iloc[0].exit_reason == "Period end"
    assert result.curve.positions.iloc[-1] == 0
    assert result.curve.cash.iloc[-1] == result.curve.equity.iloc[-1]
    stage.candidates = ([], [], [], [], [(0, 100.)], [])
    assert tuning.replay(stage, tuning.Settings()).trades.empty


def test_future_prices_do_not_change_earlier_decisions(stage):
    original = tuning.replay(stage, tuning.Settings())
    stage.bars[4:, 0] *= 2
    changed = tuning.replay(stage, tuning.Settings())
    pd.testing.assert_frame_equal(original.curve.iloc[:4], changed.curve.iloc[:4])
    assert original.trades.iloc[0].entry_date == changed.trades.iloc[0].entry_date


@pytest.mark.parametrize("kwargs", [{"hold": 0}, {"hold": 2.5}, {"take_profit": np.nan}, {"stop_loss": -1}, {"fee_bps": -1}, {"fee_bps": 101}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        tuning.Settings(**kwargs)


@pytest.fixture
def research(tmp_path):
    features = tuple(f"factor_{n}" for n in range(6))
    rows = []
    for ticker in [f"S{n}" for n in range(9)]:
        for period, start, count in [("Train", "2021-01-04", 80), ("Validation", "2022-01-03", 12), ("Test", "2024-01-02", 12)]:
            for day, date in enumerate(pd.bdate_range(start, periods=count)):
                rows.append({"Ticker": ticker, "DlyCalDt": date, "Split": period,
                             "DlyOpen": 100., "DlyHigh": 102., "DlyLow": 98., "DlyClose": 100.,
                             "TARGET_10": .02 if period == "Train" else np.nan,
                             **{f: -day if period == "Train" else -100 for f in features}})
    path = tmp_path / "tech.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    rules = {"C8_MIN_VOTES": 5, "C8_M_TRAIN_START_YEAR": 2015, "C8_MIN_STOCK_POSITIVE": 1,
             "C8_MIN_SIDE_POSITIVE": 1, "C8_START_CAPITAL": 100000., "C8_POSITION_FRACTION": .33,
             "C8_MAX_POSITIONS": 3, "C8_MAX_ENTRY_GAP": .025}
    profile = tuning.Profile("Artificial", features, (-1,) * 6, np.ones(6) / 6, .8,
                             rules, tuning.Settings(fee_bps=0), {}, {"model": "Artificial"})
    stage = tuning.prepare(path, profile)
    metrics = tuning.replay(stage, profile.baseline).metrics
    profile.expected = {"Ending_Equity_USD": metrics["Final value"], "Trades": metrics["Trades"],
                        "Max_Drawdown": metrics["Max drawdown"], "Sharpe_252": metrics["Sharpe"]}
    return path, profile, stage


def test_validation_does_not_use_test_data_or_future_labels(research):
    path, profile, before = research
    first = tuning.search(before, profile, [5, 15], [2., 2.5], [.7, 1.], min_trades=1)
    raw = pd.read_csv(path)
    test = raw.Split.eq("Test")
    raw.loc[test, [*profile.features, *tuning.OHLC]] *= 7
    raw.loc[raw.Split.ne("Train"), "TARGET_10"] = -999
    # Purged training labels must not affect calibration either.
    for _, block in raw.loc[raw.Split.eq("Train")].groupby("Ticker"):
        raw.loc[block.tail(10).index, "TARGET_10"] = 999
    raw.to_csv(path, index=False)
    after = tuning.prepare(path, profile)
    second = tuning.search(after, profile, [5, 15], [2., 2.5], [.7, 1.], min_trades=1)
    np.testing.assert_equal(before.m, after.m)
    pd.testing.assert_frame_equal(first.trials, second.trials)
    assert first.winner.settings == second.winner.settings


def test_selection_guards_and_baseline_gate(research):
    _, profile, stage = research
    with pytest.raises(ValueError, match="Validation"):
        tuning.search(replace(stage, period="Test"), profile, [15], [2.5], [.7])
    with pytest.raises(ValueError, match="125"):
        tuning.search(stage, profile, list(range(1, 128)), [2.5], [.7])
    with pytest.raises(ValueError, match="No settings"):
        tuning.search(stage, profile, [15], [2.5], [.7], min_trades=10000)
    profile.expected["Ending_Equity_USD"] += 1
    with pytest.raises(ValueError, match="Replay differs"):
        tuning.search(stage, profile, [15], [2.5], [.7])


def test_baseline_is_included_ties_are_stable_and_export_has_no_prices(research):
    _, profile, stage = research
    study = tuning.search(stage, profile, [10], [2.], [.5], objective="Total return", min_trades=1)
    assert len(study.trials) == 2
    assert study.winner.settings in (tuning.Settings(10, 2., .5), tuning.Settings())
    again = tuning.search(stage, profile, [10, 10], [2.], [.5], objective="Total return", min_trades=1)
    pd.testing.assert_frame_equal(study.trials, again.trials)
    payload = json.loads(tuning.report(profile, study, stage))
    assert payload["objective"] == "Total return"
    assert len(payload["trials"]) == 2
    assert "DlyClose" not in json.dumps(payload) and "entry_price" not in json.dumps(payload)


def test_ecdf_ties_and_constant_history():
    assert tuning.favorable(np.array([1, 2, 2, 3]), np.array([2]), 1)[0] == .75
    assert tuning.favorable(np.array([1, 2, 2, 3]), np.array([2]), -1)[0] == .75
    assert tuning.favorable(np.array([2, 2]), np.array([2]), -1)[0] == 0


def test_backtests_searches_on_model_selection_without_setup(research, tmp_path, monkeypatch):
    from io import BytesIO
    from pathlib import Path
    from PIL import Image
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import notebooks

    csv, profile, stage = research
    project = tmp_path / "project"
    target = project / "data/data_dashboard/data_preML_Tech.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(csv.read_bytes())
    profile.rules["C8_MAX_HOLD_BARS"] = 15
    original = tuning.replay(stage, profile.baseline).metrics
    performance = pd.DataFrame([{
        "Period": p, "Year": "ALL", "Initial_Equity_USD": stage.initial,
        "Ending_Equity_USD": original["Final value"], "Total_Return": original["Total return"],
        "Annualized_Return": 0., "Max_Drawdown": original["Max drawdown"],
        "Sharpe_252": original["Sharpe"], "Trading_Days": len(stage.dates),
        "Trades": original["Trades"], "Trade_Win_Rate": original["Win rate"]
    } for p in ("Validation", "Test")])
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "white").save(buffer, format="PNG")
    runs = []
    for model in ("CatBoost", "Elastic Net"):
        notebook = project / "pipeline" / f"{model}.ipynb"
        notebook.parent.mkdir(exist_ok=True)
        notebook.write_text("{}")
        runs.append(notebooks.SavedRun(model, notebook, performance,
                    {p: [buffer.getvalue()] * 2 for p in ("Validation", "Test")}, profile.rules,
                    {"Validation": "2022-01-03", "Test": "2024-01-02"}, "2024-01-17", pd.DataFrame()))
    checked = []
    def frozen_profile(run, path):
        checked.append(run.model)
        return replace(profile, model=run.model, source={"model": run.model,
                       "notebook": run.path.name, "data_file": target.name})
    monkeypatch.setattr(notebooks, "read_runs", lambda folder: (runs, []))
    monkeypatch.setattr(tuning, "read_profile", frozen_profile)
    monkeypatch.setenv("FIN556_PROJECT_PATH", str(project))
    monkeypatch.setenv("FIN556_STOCKS_PATH", str(project / "missing.csv"))
    monkeypatch.setenv("FIN556_BACKTEST_DIR", str(project / "backtests"))
    st.cache_data.clear()
    try:
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
        at.session_state["page"] = "Backtests"
        at.run()
        assert not at.exception and not at.error
        assert checked == ["CatBoost"]
        assert any(h.value == "Best parameters for CatBoost" for h in at.subheader)
        assert any(h.value == "Test · 2024–2025" for h in at.subheader)
        assert any("100 combinations" in message.value for message in at.success)
        assert not at.multiselect and not at.number_input
        assert not any(b.label in ("Find settings", "Check chosen settings on Test") for b in at.button)
        at.selectbox(key="model").set_value("Elastic Net").run()
        assert not at.exception and not at.error
        assert checked == ["CatBoost", "Elastic Net"]
        assert any(h.value == "Best parameters for Elastic Net" for h in at.subheader)
        # Changing an original-report view reuses the completed search.
        at.radio(key="period").set_value("Validation").run()
        assert checked == ["CatBoost", "Elastic Net"]
    finally:
        st.cache_data.clear()
