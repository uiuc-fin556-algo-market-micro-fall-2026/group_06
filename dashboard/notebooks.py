"""Read saved notebook results without running notebook code."""
import ast
import base64
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

MODELS = {"Elastic Net": "Elastic Net", "Cat": "CatBoost", "Light": "LightGBM", "Xgb": "XGBoost"}


class TableReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []

    def handle_data(self, value):
        if self.cell is not None:
            self.cell.append(value)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def table(html):
    reader = TableReader()
    reader.feed(html)
    if len(reader.rows) < 2:
        return pd.DataFrame()
    header, *rows = reader.rows
    if any(len(row) != len(header) for row in rows):
        return pd.DataFrame()
    # Pandas includes its row index as the first HTML column.
    return pd.DataFrame([row[1:] for row in rows], columns=header[1:])


@dataclass
class SavedRun:
    model: str
    path: Path
    performance: pd.DataFrame
    plots: dict
    settings: dict
    starts: dict
    end: str
    costs: pd.DataFrame


def read_run(path):
    path = Path(path)
    document = json.loads(path.read_text())
    candidates = [c for c in document.get("cells", [])
                  if "def c8_run_stage" in "".join(c.get("source", []))
                  and "cell8_performance_df" in "".join(c.get("source", []))]
    if len(candidates) != 1:
        raise ValueError("No single saved portfolio backtest cell found.")
    cell = candidates[0]
    source = "".join(cell["source"])
    outputs = cell.get("outputs", [])
    streams = "\n".join("".join(o.get("text", [])) for o in outputs)
    if any(o.get("output_type") == "error" for o in outputs) or "CELL 8 STATUS: COMPLETED" not in streams:
        raise ValueError("The saved backtest did not finish successfully.")
    frames = [table("".join(o.get("data", {}).get("text/html", []))) for o in outputs]
    performance = next((f for f in frames if {"Period", "Year", "Total_Return"}.issubset(f)), None)
    initial = next((f for f in frames if {"Period", "Date", "Equity_USD"}.issubset(f)), None)
    costs = next((f for f in frames if "Breakeven_Roundtrip_Bps" in f), pd.DataFrame())
    if performance is None or initial is None:
        raise ValueError("Saved performance or initial-account table is missing.")
    required = ["Initial_Equity_USD", "Ending_Equity_USD", "Total_Return", "Annualized_Return",
                "Max_Drawdown", "Sharpe_252", "Trading_Days", "Trades", "Trade_Win_Rate"]
    for column in required:
        performance[column] = pd.to_numeric(performance[column], errors="coerce")
    if performance[required].isna().any().any() or not np.isfinite(performance[required]).all().all():
        raise ValueError("Saved performance contains missing or invalid values.")
    overall = performance[performance.Year.eq("ALL")]
    if len(overall) != 2 or set(overall.Period) != {"Test", "Validation"}:
        raise ValueError("Expected separate Test and Validation summaries.")
    if not np.allclose(performance.Ending_Equity_USD / performance.Initial_Equity_USD - 1,
                       performance.Total_Return, atol=1e-5, rtol=0):
        raise ValueError("Reported returns disagree with account values.")
    if not performance.Max_Drawdown.between(-1, 0).all() or not performance.Trade_Win_Rate.between(0, 1).all():
        raise ValueError("Invalid drawdown or win rate.")
    images = [base64.b64decode("".join(o["data"]["image/png"]), validate=True)
              for o in outputs if "image/png" in o.get("data", {})]
    if len(images) != 4 or any(not data.startswith(b"\x89PNG\r\n\x1a\n") for data in images):
        raise ValueError("Expected four saved PNG charts.")
    # The source plots Validation equity/drawdown, then Test equity/drawdown.
    if "for _period, _curve in [('Validation', c8_valid_curve), ('Test', c8_test_curve)]" not in source:
        raise ValueError("Chart ordering changed; check the notebook before displaying it.")
    settings = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.startswith("C8_"):
                try:
                    settings[name] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    required_settings = {"C8_START_CAPITAL", "C8_MAX_POSITIONS", "C8_POSITION_FRACTION", "C8_MIN_VOTES",
                         "C8_MAX_ENTRY_GAP", "C8_MAX_HOLD_BARS", "C8_ZERO_COSTS"}
    if not required_settings.issubset(settings):
        raise ValueError("Run settings are incomplete.")
    if (f"votes >= {settings['C8_MIN_VOTES']}" not in streams
            or f"next-open gap <= {settings['C8_MAX_ENTRY_GAP']:.1%}" not in streams):
        raise ValueError("Saved run settings disagree with the current code.")
    if not settings["C8_ZERO_COSTS"] or "Costs: 0 bps per leg" not in streams:
        raise ValueError("Cost settings changed; review the run before displaying it.")
    dates = initial.set_index("Period").Date.to_dict()
    end = re.search(r"Test ends (\d{4}-\d{2}-\d{2})", streams)
    if set(dates) != {"Test", "Validation"} or end is None:
        raise ValueError("Saved date coverage is missing.")
    model = next((name for token, name in MODELS.items() if token.lower() in path.stem.lower()), path.stem)
    return SavedRun(model, path, performance, {"Validation": images[:2], "Test": images[2:]},
                    settings, dates, end.group(1), costs)


def read_runs(folder):
    runs, errors = [], []
    for path in sorted(Path(folder).glob("*.ipynb")):
        try:
            runs.append(read_run(path))
        except (OSError, ValueError, TypeError, SyntaxError, KeyError, StopIteration) as error:
            errors.append(f"{path.name}: {error}")
    return runs, errors


def summary(runs, period="Test"):
    rows = {}
    mapping = {"Ending_Equity_USD": "Final value", "Total_Return": "Total return",
               "Annualized_Return": "Annual return", "Max_Drawdown": "Max drawdown",
               "Sharpe_252": "Sharpe", "Trading_Days": "Days", "Trades": "Trades",
               "Trade_Win_Rate": "Win rate"}
    for run in runs:
        row = run.performance.loc[run.performance.Period.eq(period) & run.performance.Year.eq("ALL")].iloc[0]
        rows[run.model] = {label: row[column] for column, label in mapping.items()}
    return pd.DataFrame.from_dict(rows, orient="index")
