# Dashboard

FIN 556 stock charts, strategy results and parameter search.
Three pages: Overview, Stocks and Backtests.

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
Outside the repository, choose the project folder in **Data files**.

Backtests cover nine technology stocks. Test and validation stay separate.
Saved charts are static because daily equity CSVs are not committed. Runs use
zero trading costs; LightGBM also has a different entry-gap setting.

In **Backtests**, choose a model. The app automatically compares 100 combinations
of holding days, profit targets and stops, shows the best validation Sharpe
(2022–2023), then checks the fixed winner on Test (2024–2025). No search setup is needed.
Search needs `data_preML_Tech.csv` in the same data folder and a matching saved
notebook baseline. Both accounts pay 1 bp per buy or sell. Test is excluded from
selection; its dates have already been viewed in this project. Better validation
results do not guarantee better test results. Downloads include source hashes.

Optional daily exports go in `backtests/`: `timestamp,ticker,model,equity`.
Matching JSON metadata can supply `initial_capital`, `equity_basis` and `costs`.
Without initial capital, the first equity is a baseline.

Tests: `.venv/bin/python -m pytest -q` (Windows: `.venv\Scripts\python.exe -m pytest -q`).
The ZIP contains code only; datasets and local settings stay out of Git.
