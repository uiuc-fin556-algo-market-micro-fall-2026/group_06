"""Automatically compare exit parameters when a model is selected."""
from dataclasses import asdict
import json

import pandas as pd
import streamlit as st

import charts
import market
import tuning

GRID = ((5, 10, 15, 20, 30), (1.5, 2.0, 2.5, 3.0, 4.0), (0.5, 0.7, 1.0, 1.5))


@st.cache_data(show_spinner=False)
def automatic_results(csv_path, stamp, run, grid):
    profile = tuning.read_profile(run, csv_path)
    validation = tuning.prepare(csv_path, profile, "Validation")
    study = tuning.search(validation, profile, *grid, fee_bps=1.0, objective="Sharpe", min_trades=20)
    # The winner is fixed before Test is loaded. Test cannot change the ranking.
    try:
        test = tuning.prepare(csv_path, profile, "Test")
        test_results = (tuning.replay(test, study.winner.settings), tuning.replay(test, study.baseline.settings))
        test_error = None
    except (ValueError, OSError, KeyError) as error:
        test_results, test_error = None, str(error)
    return profile, validation, study, test_results, test_error


def comparison(chosen, baseline, label):
    frame = pd.DataFrame({"Chosen parameters": chosen.metrics, "Original parameters": baseline.metrics}).T
    st.table(frame[["Total return", "Max drawdown", "Sharpe", "Trades"]].style.format(
        {"Total return": "{:.2%}", "Max drawdown": "{:.2%}", "Sharpe": "{:.2f}", "Trades": "{:.0f}"}, na_rep="—"))
    equity = pd.DataFrame({"Chosen parameters": chosen.curve.equity, "Original parameters": baseline.curve.equity})
    st.plotly_chart(charts.lines(equity, f"{label} · Account value (USD)", height=360), width="stretch")
    with st.expander(f"{label} drawdown"):
        draw = pd.DataFrame({"Chosen parameters": chosen.curve.drawdown, "Original parameters": baseline.curve.drawdown})
        st.plotly_chart(charts.lines(draw, "Fall from the account's previous high", percent=True, height=280), width="stretch")


def render(project, run):
    csv_path = project / "data/data_dashboard/data_preML_Tech.csv"
    if not csv_path.is_file():
        st.info("Automatic search needs the team's data_preML_Tech.csv. Choose the project folder in Data files. Original notebook results are available below.")
        return
    try:
        with st.spinner(f"Finding the best parameters for {run.model}…"):
            profile, stage, study, test_results, test_error = automatic_results(
                str(csv_path), (market.fingerprint(csv_path), market.fingerprint(run.path)), run, GRID)
    except (ValueError, OSError, KeyError, SyntaxError, TypeError) as error:
        st.error(str(error))
        return
    chosen = study.winner.settings
    st.subheader(f"Best parameters for {run.model}")
    left, middle, right = st.columns(3)
    left.metric("Holding period", f"{chosen.hold} trading days")
    middle.metric("Profit target", f"{chosen.take_profit:g}× training move")
    right.metric("Stop loss", f"{chosen.stop_loss:g}× training move")
    st.success(f"Search complete · {len(study.trials)} combinations compared automatically.")
    st.write("Chosen using 2022–2023 results. The score is Sharpe, which compares returns with their variability. You do not need to enter any parameter values.")
    st.caption(f"For a stock with a 4% training move, these multipliers mean a {chosen.take_profit * 4:g}% profit target and a {chosen.stop_loss * 4:g}% stop below entry. The holding period is a maximum; a profit target or stop can close the trade earlier.")
    st.caption("Nine technology stocks · 1 bp (0.01%) cost per buy or sell for both accounts. Costs can change which trades the account can afford.")
    st.subheader("Validation · 2022–2023")
    comparison(study.winner, study.baseline, "Validation")
    st.subheader("Test · 2024–2025")
    if test_results is not None:
        comparison(*test_results, "Test")
        delta = test_results[0].metrics["Total return"] - test_results[1].metrics["Total return"]
        word = "higher" if delta >= 0 else "lower"
        st.write(f"On Test, the chosen parameters returned {abs(delta) * 100:.2f} percentage points {word} than the original parameters at the same cost.")
    else:
        st.warning(f"The validation search finished, but Test could not be evaluated: {test_error}")
    st.caption("Test is checked automatically after selection and never used to rank parameters. These dates have already been viewed in the project. A validation winner can perform worse on Test.")
    with st.expander("Search details and downloads"):
        st.write("The original zero-cost validation run is verified against the saved notebook before searching. The comparison then replays original and chosen parameters at the same 1 bp cost.")
        st.write(f"Holding days: {', '.join(map(str, GRID[0]))}. Profit multipliers: {', '.join(map(str, GRID[1]))}. Stop multipliers: {', '.join(map(str, GRID[2]))}. At least 20 closed trades are required. Best means highest validation Sharpe among these combinations.")
        st.write("Model factors and the 10-day prediction target stay fixed. Only the three exit parameters change. The training move is the average positive 10-day return on qualifying training signals, with a pooled fallback when stock history is sparse.")
        st.write(f"Training: 2015–2021; the final 10 labels per stock are removed. Five of six factors must agree. Entries use the next open, a {stage.gap:.1%} gap limit, at most {stage.max_positions} positions and {stage.fraction:.0%} per position. Each period starts separately with ${stage.initial:,.0f}.")
        st.write("Stops take priority when both exit levels are hit in a daily bar. Overnight gaps can fill beyond a stop. Positions close at period end. Dividends, slippage and financing are excluded.")
        trials = study.trials.rename(columns={"hold": "Holding days", "take_profit": "Profit target ×", "stop_loss": "Stop loss ×", "fee_bps": "Cost (bps)"})
        st.dataframe(trials, hide_index=True, width="stretch", column_config={
            "Total return": st.column_config.NumberColumn(format="percent"),
            "Max drawdown": st.column_config.NumberColumn(format="percent"),
            "Win rate": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.3f")})
        payload = json.loads(tuning.report(profile, study, stage))
        payload["automatic_search"] = True
        if test_results is not None:
            payload["chosen_test"] = test_results[0].metrics
            payload["original_test"] = test_results[1].metrics
        payload["chosen_parameters"] = asdict(chosen)
        left, right = st.columns(2)
        left.download_button("Download comparison CSV", study.trials.to_csv(index=False), "parameter-comparison.csv", "text/csv")
        right.download_button("Download study details", pd.Series(payload).to_json(indent=2), "parameter-study.json", "application/json")
        st.caption(f"Source: {profile.source['notebook']} · {profile.source['data_file']}. Downloads contain aggregate results and source hashes, with no raw price rows.")
