# Dashboard

FIN 556 stock charts and saved strategy results. Three pages: Overview, Stocks and Backtests.

## Run

Python 3.11+ required. Put this folder inside `fin556-project`.
On Mac, run `zsh start.command` inside the dashboard folder.

Or, from the repository root on Mac/Linux:

```sh
cd dashboard
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Windows PowerShell:

```powershell
cd dashboard
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. Keep the terminal open.

## Data and results

The app reads `../data/data_dashboard/data_preML.csv` (45 stocks) and the saved
outputs in `../pipeline/*.ipynb`. It does not execute notebooks or train models.
Outside the repository, choose the project folder in **Settings**.

Backtests cover nine technology stocks. Test and validation stay separate.
Saved charts are static because daily equity CSVs are not committed. Runs use
zero trading costs; LightGBM also has a different entry-gap setting.

Optional daily exports go in `backtests/`: `timestamp,ticker,model,equity`.
Matching JSON metadata can supply `initial_capital`, `equity_basis` and `costs`.
Without initial capital, the first equity is a baseline.

Tests: `.venv/bin/python -m pytest -q` (Windows: `.venv\Scripts\python.exe -m pytest -q`).
The ZIP contains code only; datasets and local settings stay out of Git.
