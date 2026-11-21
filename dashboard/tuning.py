"""Replay the frozen technology signals and compare exit settings on validation."""
import ast
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from notebooks import table

VERSION = 1
WINDOWS = {"Validation": (2022, 2023), "Test": (2024, 2025)}
OHLC = ["DlyOpen", "DlyHigh", "DlyLow", "DlyClose"]


@dataclass(frozen=True)
class Settings:
    hold: int = 15
    take_profit: float = 2.5
    stop_loss: float = 0.7
    fee_bps: float = 1.0

    def __post_init__(self):
        if type(self.hold) is not int or not 1 <= self.hold <= 252:
            raise ValueError("Holding days must be a whole number from 1 to 252.")
        if not all(np.isfinite(v) and v > 0 for v in (self.take_profit, self.stop_loss)):
            raise ValueError("Profit and stop multipliers must be positive.")
        if not np.isfinite(self.fee_bps) or not 0 <= self.fee_bps <= 100:
            raise ValueError("Cost must be between 0 and 100 basis points per trade leg.")


@dataclass
class Profile:
    model: str
    features: tuple
    signs: tuple
    weights: np.ndarray
    quantile: float
    rules: dict
    baseline: Settings
    expected: dict
    source: dict


@dataclass
class Stage:
    period: str
    dates: pd.DatetimeIndex
    tickers: tuple
    bars: np.ndarray
    candidates: tuple
    m: np.ndarray
    initial: float
    fraction: float
    max_positions: int
    gap: float


@dataclass
class Backtest:
    settings: Settings
    curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict


@dataclass
class Search:
    trials: pd.DataFrame
    winner: Backtest
    baseline: Backtest
    objective: str
    min_trades: int


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_profile(run, csv_path):
    document = json.loads(run.path.read_text())
    source = "\n".join("".join(c.get("source", [])) for c in document["cells"] if c["cell_type"] == "code")
    source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("%", "!")))
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    frames = [table("".join(o.get("data", {}).get("text/html", [])))
              for c in document["cells"] for o in c.get("outputs", [])]
    frame = next((f for f in frames if {"Quality_Weights", "Orientation", "Period"}.issubset(f)), None)
    if frame is None:
        raise ValueError("The notebook has no saved factor settings. Search is unavailable.")
    selected = frame.loc[frame.Period.eq("Validation")]
    longs = selected.loc[selected.Direction.eq("Long") & selected.Enabled.eq("True")]
    if len(longs) != 1 or selected.loc[selected.Direction.eq("Short"), "Enabled"].ne("False").any():
        raise ValueError("Search currently supports the saved long-only technology runs.")
    row = longs.iloc[0]
    features = tuple(f.strip() for f in row.Factors.split("|"))
    def pairs(text):
        return dict(part.strip().split(":") for part in text.split("|"))
    weights, signs = pairs(row.Quality_Weights), pairs(row.Orientation)
    rules = run.settings.copy()
    q = constants.get("C5_Q")
    if q != 0.8 or constants.get("HORIZON") != 10 or len(features) != 6:
        raise ValueError("The factor rules changed; review the notebook before searching.")
    expected = run.performance.loc[run.performance.Period.eq("Validation") & run.performance.Year.eq("ALL")].iloc[0].to_dict()
    return Profile(run.model, features, tuple(int(signs[f]) for f in features),
                   np.array([float(weights[f]) for f in features]), q, rules,
                   Settings(rules["C8_MAX_HOLD_BARS"], rules["C8_TP_M_MULT"], rules["C8_SL_M_MULT"], 0.0),
                   expected, {"model": run.model, "notebook": run.path.name,
                              "notebook_sha256": digest(run.path), "data_file": Path(csv_path).name,
                              "data_sha256": digest(csv_path), "engine_version": VERSION})


def read_period(csv_path, columns, period):
    """Discard other periods before any calibration or signal calculation."""
    pieces = []
    for chunk in pd.read_csv(csv_path, usecols=list(dict.fromkeys(["Split", "DlyCalDt", "Ticker", *columns])), chunksize=30000):
        pieces.append(chunk.loc[chunk.Split.eq(period)])
    frame = pd.concat(pieces, ignore_index=True)
    frame["DlyCalDt"] = pd.to_datetime(frame.DlyCalDt, errors="raise")
    if frame.empty or frame.duplicated(["Ticker", "DlyCalDt"]).any():
        raise ValueError(f"Missing or duplicate {period} rows.")
    years = (2015, 2021) if period == "Train" else WINDOWS[period]
    if not frame.DlyCalDt.dt.year.between(*years).all():
        raise ValueError(f"{period} dates disagree with the notebook split.")
    numeric = list(dict.fromkeys(columns))
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"{period} contains invalid features or prices.")
    return frame.sort_values(["Ticker", "DlyCalDt"]).reset_index(drop=True)


def favorable(history, values, sign):
    history = np.sort(history)
    if history[0] == history[-1]:
        return np.zeros(len(values))
    if sign == 1:
        return np.searchsorted(history, values, side="right") / len(history)
    return (len(history) - np.searchsorted(history, values, side="left")) / len(history)


def scores(train, frame, profile):
    return np.column_stack([favorable(train[f].to_numpy(), frame[f].to_numpy(), sign)
                            for f, sign in zip(profile.features, profile.signs)])


def prepare(csv_path, profile, period="Validation"):
    if period not in WINDOWS:
        raise ValueError("Choose Validation or Test.")
    train = read_period(csv_path, [*profile.features, "TARGET_10"], "Train")
    # A 10-day label must finish within training. Match train_fit_idx in the notebook.
    train = train.loc[train.groupby("Ticker").DlyCalDt.shift(-10).notna()]
    stage = read_period(csv_path, [*profile.features, *OHLC], period)
    tickers = tuple(sorted(train.Ticker.unique()))
    if len(tickers) != 9 or set(stage.Ticker) != set(tickers):
        raise ValueError("Expected the same nine technology stocks in training and evaluation.")
    positives, candidates = [], []
    rules = profile.rules
    for ticker in tickers:
        hist, block = train.loc[train.Ticker.eq(ticker)], stage.loc[stage.Ticker.eq(ticker)]
        if len(hist) < 30:
            raise ValueError("Not enough training history.")
        calibration = hist.loc[hist.DlyCalDt.dt.year.ge(rules["C8_M_TRAIN_START_YEAR"])]
        # ECDF calibration uses the same training block as M, as in Cell 8.
        hits = scores(calibration, calibration, profile) >= profile.quantile
        target = calibration.TARGET_10.to_numpy()
        positives.append(target[(hits.sum(axis=1) >= rules["C8_MIN_VOTES"]) & (target > 0)])
        values = scores(hist, block, profile)
        hits = values >= profile.quantile
        votes = hits.sum(axis=1)
        candidate = block[["DlyCalDt", "Ticker", "DlyClose"]].copy()
        candidate["priority"] = (values * hits) @ profile.weights
        candidate["votes"] = votes
        candidate["strength"] = np.divide((values * hits).sum(axis=1), votes, out=np.zeros(len(block)), where=votes > 0)
        candidates.append(candidate.loc[votes >= rules["C8_MIN_VOTES"]])
    pooled = np.concatenate(positives)
    fallback = pooled.mean() if len(pooled) >= rules["C8_MIN_SIDE_POSITIVE"] else np.nan
    m = np.array([p.mean() if len(p) >= rules["C8_MIN_STOCK_POSITIVE"] else fallback for p in positives])
    m[~((m > 0) & (m < 1))] = np.nan
    dates = pd.DatetimeIndex(sorted(stage.DlyCalDt.unique()))
    bars = np.stack([stage.pivot(index="DlyCalDt", columns="Ticker", values=c).reindex(index=dates, columns=tickers).to_numpy() for c in OHLC], axis=-1)
    if not np.isfinite(bars).all() or (bars <= 0).any() or (bars[:, :, 1] < bars[:, :, [0, 2, 3]].max(axis=-1)).any() or (bars[:, :, 2] > bars[:, :, [0, 1, 3]].min(axis=-1)).any():
        raise ValueError("Incomplete daily prices or invalid OHLC bars.")
    ordered = pd.concat(candidates).sort_values(["DlyCalDt", "priority", "votes", "strength", "Ticker"], ascending=[True, False, False, False, True], kind="stable")
    lookup = {d: [(tickers.index(r.Ticker), r.DlyClose) for r in group.itertuples()] for d, group in ordered.groupby("DlyCalDt")}
    return Stage(period, dates, tickers, bars, tuple(lookup.get(d, []) for d in dates), m,
                 rules["C8_START_CAPITAL"], rules["C8_POSITION_FRACTION"], rules["C8_MAX_POSITIONS"], rules["C8_MAX_ENTRY_GAP"])


def exit_price(bar, take_profit, stop_loss, intraday=True):
    op, high, low, _ = bar
    if op <= stop_loss:
        return op, "Stop at open"
    if op >= take_profit:
        return op, "Profit at open"
    if intraday:
        if high >= stop_loss and low <= stop_loss:
            return stop_loss, "Both levels: stop first" if high >= take_profit else "Stop"
        if high >= take_profit:
            return take_profit, "Take profit"
    return None, None


def replay(stage, settings):
    cash, positions, ledger, curve = stage.initial, {}, [], []
    rate = settings.fee_bps / 10000
    def close(stock, price, day, reason):
        nonlocal cash
        p = positions.pop(stock)
        fee = p["shares"] * price * rate
        cash += p["shares"] * price - fee
        pnl = p["shares"] * (price - p["entry_price"]) - p["entry_fee"] - fee
        ledger.append({**p, "ticker": stage.tickers[stock], "exit_date": stage.dates[day],
                       "exit_price": price, "exit_reason": reason, "net_profit": pnl, "exit_fee": fee})
    for day, date in enumerate(stage.dates):
        bars, exited = stage.bars[day], set()
        for stock in list(positions):
            p = positions[stock]
            price, reason = exit_price(bars[stock], p["tp"], p["sl"], False)
            if price is not None:
                close(stock, price, day, reason)
                exited.add(stock)
        if day > 0 and day < len(stage.dates) - 1:
            for stock, signal_close in stage.candidates[day - 1]:
                if len(positions) >= stage.max_positions:
                    break
                if stock in positions or stock in exited or not np.isfinite(stage.m[stock]):
                    continue
                op = bars[stock, 0]
                if abs(op / signal_close - 1) > stage.gap + 1e-12:
                    continue
                equity = cash + sum(p["shares"] * bars[t, 0] for t, p in positions.items())
                shares = int(np.floor(stage.fraction * equity / op))
                fee = shares * op * rate
                tp, sl = op * (1 + settings.take_profit * stage.m[stock]), op * (1 - settings.stop_loss * stage.m[stock])
                if shares < 1 or shares * op + fee > cash + 1e-8 or sl <= 0 or not np.isfinite(tp):
                    continue
                cash -= shares * op + fee
                positions[stock] = {"signal_date": stage.dates[day - 1], "entry_date": date,
                                    "entry_price": op, "shares": shares, "entry_fee": fee,
                                    "tp": tp, "sl": sl, "bars_held": 0}
        for stock in list(positions):
            p = positions[stock]
            p["bars_held"] += 1
            price, reason = exit_price(bars[stock], p["tp"], p["sl"])
            if price is not None:
                close(stock, price, day, reason)
        for stock in list(positions):
            if positions[stock]["bars_held"] >= settings.hold:
                close(stock, bars[stock, 3], day, "Holding limit")
        if day == len(stage.dates) - 1:
            for stock in list(positions):
                close(stock, bars[stock, 3], day, "Period end")
        equity = cash + sum(p["shares"] * bars[t, 3] for t, p in positions.items())
        if cash < -1e-5 or not np.isfinite(equity) or equity <= 0:
            raise ValueError("The simulation exceeded its available cash.")
        curve.append((equity, cash, len(positions)))
    frame = pd.DataFrame(curve, index=stage.dates, columns=["equity", "cash", "positions"])
    eq = frame.equity.to_numpy()
    daily = np.diff(np.r_[stage.initial, eq]) / np.r_[stage.initial, eq][:-1]
    frame["drawdown"] = eq / np.maximum.accumulate(np.r_[stage.initial, eq])[1:] - 1
    profits = np.array([r["net_profit"] for r in ledger])
    if not np.isclose(profits.sum(), eq[-1] - stage.initial, atol=1e-5, rtol=0):
        raise ValueError("The trade ledger does not reconcile to the account.")
    vol = daily.std(ddof=1) if len(daily) >= 2 else 0
    metrics = {"Total return": eq[-1] / stage.initial - 1, "Max drawdown": frame.drawdown.min(),
               "Sharpe": np.sqrt(252) * daily.mean() / vol if len(daily) >= 3 and vol > 0 else np.nan,
               "Trades": len(ledger), "Win rate": (profits > 0).mean() if len(profits) else np.nan,
               "Final value": eq[-1]}
    return Backtest(settings, frame, pd.DataFrame(ledger), metrics)


def check_baseline(stage, profile):
    if stage.period != "Validation":
        raise ValueError("Baseline verification uses Validation only.")
    actual = replay(stage, profile.baseline)
    checks = {"Final value": ("Ending_Equity_USD", 0.01), "Trades": ("Trades", 0),
              "Max drawdown": ("Max_Drawdown", 0.00001), "Sharpe": ("Sharpe_252", 0.00001)}
    if any(abs(actual.metrics[k] - profile.expected[c]) > tol or not np.isfinite(actual.metrics[k]) for k, (c, tol) in checks.items()):
        raise ValueError("Replay differs from the saved validation baseline. Search is paused until the data and rules match.")
    return actual


def search(stage, profile, holds, profits, stops, fee_bps=1.0, objective="Sharpe", min_trades=20, progress=None):
    if stage.period != "Validation":
        raise ValueError("Settings can only be selected on Validation.")
    if objective not in ("Sharpe", "Total return") or type(min_trades) is not int or min_trades < 1:
        raise ValueError("Choose a supported score and a positive minimum trade count.")
    check_baseline(stage, profile)
    base = Settings(profile.baseline.hold, profile.baseline.take_profit, profile.baseline.stop_loss, fee_bps)
    grid = {Settings(h, p, s, fee_bps) for h, p, s in product(holds, profits, stops)} | {base}
    if not holds or not profits or not stops or len(grid) > 125:
        raise ValueError("Choose values for each setting, with at most 125 combinations including the baseline.")
    rows, runs = [], {}
    for n, setting in enumerate(sorted(grid, key=lambda p: (p.hold, p.take_profit, p.stop_loss)), 1):
        result = replay(stage, setting)
        runs[setting] = result
        rows.append({**asdict(setting), **result.metrics, "Eligible": result.metrics["Trades"] >= min_trades and np.isfinite(result.metrics[objective])})
        if progress:
            progress(n / len(grid))
    trials = pd.DataFrame(rows).sort_values(["Eligible", objective, "Max drawdown", "Trades", "hold", "take_profit", "stop_loss"], ascending=[False, False, False, False, True, True, True], kind="stable").reset_index(drop=True)
    if not trials.Eligible.any():
        raise ValueError("No settings met the minimum trade count and score requirements.")
    row = trials.iloc[0]
    winner = Settings(int(row.hold), float(row.take_profit), float(row.stop_loss), fee_bps)
    return Search(trials, runs[winner], runs[base], objective, min_trades)


def report(profile, study, stage):
    """Export aggregate research results, with no price rows or trade records."""
    payload = {**profile.source, "selection_period": [str(stage.dates[0].date()), str(stage.dates[-1].date())],
               "training": "2015–2021; final 10 labels per stock purged", "objective": study.objective,
               "fixed_rules": {"initial_cash": stage.initial, "position_fraction": stage.fraction,
                               "maximum_positions": stage.max_positions, "entry_gap_limit": stage.gap,
                               "minimum_votes": profile.rules["C8_MIN_VOTES"], "factor_quantile": profile.quantile,
                               "features": list(profile.features), "signs": list(profile.signs),
                               "weights": profile.weights.tolist(), "weight_precision": "Saved table: six decimals; validation replay verified"},
               "tie_break": "Score, smaller drawdown, more trades, then ascending holding days, profit and stop multipliers",
               "minimum_trades": study.min_trades, "winner": asdict(study.winner.settings),
               "winner_validation": study.winner.metrics, "baseline_validation": study.baseline.metrics,
               "trials": study.trials.to_dict("records"),
               "assumptions": "Long only; next-open entries; integer shares; stop first on ambiguous bars; fees on each leg; no dividends, slippage or financing. Frozen 10-day target and factor selection. Test is not used to rank settings and has been viewed previously."}
    return json.dumps(json.loads(pd.Series(payload).to_json(force_ascii=False)), indent=2, ensure_ascii=False)
