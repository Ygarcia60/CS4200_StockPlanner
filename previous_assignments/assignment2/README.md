# The Stock Picker

A complete Python/Tkinter assignment application: load daily stock history, construct six past-only features, split chronologically with a purge, fit a Random Forest, compare against a majority baseline, rank stocks, and export a whole-share goal portfolio.

## Quick start (Python 3.11 or newer)

Extract the ZIP, open a terminal in the `stock_picker` folder, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stock_picker.py
```

Windows activation: `.venv\Scripts\activate` (Command Prompt) or `.venv\Scripts\Activate.ps1` (PowerShell); use `py -3` instead of `python3` to create the environment if needed.

Tkinter is Python's standard GUI toolkit, with no pip dependency. Check it with `python -m tkinter`. If missing, use a Python distribution that bundles Tk (such as the python.org macOS/Windows installers); Debian/Ubuntu users can install `python3-tk` with their system package manager. A desktop session is required for the GUI. The command-line mode works without a display.

1. Click **Try sample data** for a one-click demo, or **Choose a file...** to load your own history.
2. Set **Test starts on** to `2023-01-02`, **Trees** to `200`, **Max depth** to `6`, **Top stocks** to `5`, and **Cash** to `10000`.
3. Click **Run analysis**. File loading, feature construction, training and export run on a background thread. The window remains responsive; the status line shows progress. Settings are captured when a run starts. Changing the entries afterward displays a notice and disables export until another run completes. The previous results remain available to inspect.
4. Review the **Overview**, **Stock ranking**, **Goal portfolio**, **Feature explorer**, and **Run report** tabs.
5. Click **Export results...** and choose a folder. The CSV is written here; no files are written automatically on every GUI run. Existing named result files require an overwrite confirmation.

Command-line equivalent:

```bash
python stock_picker.py --csv demo_history.csv --split 2023-01-02 --trees 200 --depth 6 --picks 5 --cash 10000 --out results
python -m unittest -v
```

CLI `--depth 0` means unlimited depth; the GUI uses an empty depth field. Seed 42 and minimum leaf size 5 are fixed. Results are reproducible in the same dependency environment; minor differences across library versions are possible.

## Updated desktop workspace

The interface has a navy header, a dedicated setup sidebar, a blue primary action, and readable light result panels. The overview shows accuracy cards, paired forest/baseline comparisons, a plain-language interpretation and date ranges. The portfolio shows budget, invested amount and remaining cash together.

- **Try sample data** loads the bundled synthetic dataset and sets its demonstration split.
- **Quick guide** explains the workflow inside the app.
- Tables show percentages and currency, support ticker search and column sorting, and paginate large results. Sorting a table does not change allocations.
- Settings are disabled while a job runs; progress and elapsed time remain visible.
- Invalid settings appear in an inline message. Failed file loads preserve the previous dataset/results.
- After editing settings, rerun before exporting. The run report always records the settings actually used.
- Smaller windows have scrollable settings and overview; Run analysis stays pinned at the bottom. Mouse wheel/trackpad scrolling is supported.
- **Copy report** copies the completed run report to your clipboard.
- Ctrl+O / Command+O opens a file; Ctrl+Enter / Command+Return runs analysis.

Launch remains `python stock_picker.py`. Keep **gui.py** beside **stock_picker.py** and **core.py**. No new pip dependency is needed. This is a source-code desktop application, not a signed installer or brokerage-connected trading product.

## Input formats and cleaning

Preferred UTF-8 CSV (one record per date and ticker):

```csv
date,ticker,price,volume
2023-01-03,AAPL,125.07,112117500
2023-01-03,MSFT,239.58,25740000
```

CSV, tab-delimited and semicolon-delimited text are detected. Column names are case/space/punctuation insensitive. Accepted aliases:

| Meaning | Accepted names, in preference order |
| --- | --- |
| Date | Date, Datetime, Timestamp, TradingDate |
| Ticker | Ticker, Symbol, Stock, StockTicker |
| Price | Price, Close, ClosingPrice, Adj Close, Adjusted Close |
| Volume | Volume, Vol, TradingVolume |

A single-stock file with `Date,Close,Volume` uses its filename as the ticker. Explicit wide pairs such as `Date,AAPL_Close,AAPL_Volume,MSFT_Close,MSFT_Volume` are supported; underscore, space, dot or hyphen separators work. A two-row vendor header or separate bare ticker price matrix must be converted into one of these formats first. Excel files are not accepted; export them as CSV.

Use unambiguous `YYYY-MM-DD` daily dates (timezone-free). Numeric cells may contain thousands separators if correctly CSV-quoted. Missing/invalid dates or tickers are errors. Nonpositive/nonfinite prices, negative/nonfinite volumes and unparsable numeric cells become missing. Zero volume is permitted; a zero volume-window denominator makes the feature unusable.

Identical duplicates are removed with a notice. Conflicting records for the same ticker/date are errors. Missing numeric rows are **retained**, never forward/backward filled or dropped before horizons are computed. Windows touching missing values become incomplete; eligible samples are filtered only after features and labels exist. Short-history stocks are reported and excluded when no complete feature windows exist. There is no imputation or scaling.

Twenty days means **20 observed trading records per stock**, not calendar days. The input cannot reveal omitted trading sessions. Supply complete daily histories; a missing numeric cell preserves a session, while an entirely absent date is an unobserved session. Sparse calendars are supported and the explicit label-end guard still prevents split leakage.

Prices should be on a comparable USD-per-share basis. The program prefers actual Close over adjusted Close. Retrospectively adjusted prices, splits, changing stock universes, delisted stocks and point-in-time data provenance are responsibilities of the input dataset. These source-data issues cannot be detected or cured by shifting features. Adjusted-only input gets a warning: its dollar portfolio is on that adjusted price basis, not necessarily a real executable share quote.

## Timing and leakage contract

For stock observation index `t`, the prediction features are:

| Feature | Exact information used |
| --- | --- |
| 5-session return | `P[t-1] / P[t-6] - 1` |
| 20-session return | `P[t-1] / P[t-21] - 1` |
| Price / MA50 | `P[t-1] / mean(P[t-50:t])` |
| MA20 / MA50 | `mean(P[t-20:t]) / mean(P[t-50:t])` |
| Volume / average volume20 | `V[t-1] / mean(V[t-20:t])` |
| Volatility20 | Sample standard deviation of 20 daily returns ending at `t-1` |

Slices exclude the right endpoint. The last observed day's volume is included in the 20-day average, but neither uses date `t`. This intentionally shifts the assignment's “today/current” wording back one session to satisfy its stricter “before that date” rule. No current-day quote or future label is passed to the forest.

The label is `1` when `P[t+20] > P[t]`, otherwise `0` (ties are 0). Labels with missing endpoints, including each stock's terminal 20 observations, remain missing. Prediction is made with information available before `t`; the historical target is the return from the close on `t` through the close 20 observations later.

All panel rows are sorted by date then ticker. The supplied split date is the first permitted test date. The last **20 unique observed market dates** before that boundary are removed from training. Additionally, every retained training row must have `label_end < split_date`. That second guard is essential for a sparse ticker whose 20 observations span more market dates. The purge is based on the complete input dates before feature filtering. It is not a count of 20 panel rows.

At least 60 unique training dates and 100 training rows must survive the warm-up, missing-value filtering and purge. At least 20 unique labeled test dates must remain. Errors explain how to change the split or history. These are usability safeguards, not sample-size guarantees of statistical validity.

The model is fitted once on training data and frozen for the entire test. Later test features may use earlier test prices, which would be known by then; they never use future observations. There is no refit, test-driven feature selection, shuffled split, or random train/test sampling. Random Forest's internal bootstrap sampling uses only training rows.

## Baseline and honest evaluation

Before fitting, the majority class is chosen using **training labels only** (ties choose UP). Always predicting that class gives the deployable baseline, whose train and test accuracies appear beside the forest's respective accuracies.

The report also shows the **test-period majority accuracy**, a retrospective diagnostic. It is explicitly not a fitted baseline: its class would be unknown at prediction time. It provides a conservative check against a change in class balance. The one-line interpretation compares test accuracy with this benchmark, which is at least as high as either constant-class test accuracy:

- No improvement: no demonstrated advantage.
- Improvement of at most 2 percentage points: barely above baseline, almost no evidence of learning.
- Larger improvement: beats this holdout baseline, without claiming statistical significance.

The train-minus-test gap is shown in percentage points to expose possible overfitting. Accuracy pools all eligible stock/date rows (stocks with more valid rows have more weight). Adjacent 20-session labels overlap and stocks can be correlated, so row counts do not equal independent observations. Accuracy alone does not measure trading profit. Do not repeatedly tune on the same test set and then call it untouched. For a stronger study, reserve another final holdout and use purged walk-forward validation.

The included synthetic series deliberately contain persistent cyclical trends. With the tested environment (Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0), the default demo produced approximately 87.99% train and 85.88% test accuracy, versus 47.83% fixed-class test baseline and 52.17% hindsight test majority. This is a software demonstration, not evidence of real-market predictive skill. Real data may fail to beat baseline; the program will say so.

## Ranking and goal portfolio

Ranking uses the **final labeled test date**, not the latest input date. For the demo this is `2023-12-01`; later data through `2023-12-29` supply the 20-session outcomes. All stocks on the ranking date with valid features are scored, even if their own label is unavailable. This avoids selecting stocks based on whether their outcome is known. Missing-date stocks are not given stale observations.

The ranking is sorted by `P(UP)` descending; ties use ticker alphabetically. These Random Forest outputs are uncalibrated confidence scores, not guaranteed probabilities. A one-class training set is handled and visibly reported. No model or portfolio rule uses realized future returns to choose picks.

The top `min(N, available ranked stocks)` each receives an equal dollar cap. Shares are floored to whole shares. No redistribution occurs: unused caps, including caps too small to buy one share, remain cash. If a top-ranked stock has no valid current quote, its cap remains cash; it is not replaced. There is no minimum probability threshold. An empty portfolio is valid when cash cannot buy any of the selected stocks.

Portfolio costs use the ranking-date **closing quote** and assume execution at exactly that quote with no fees/slippage. That quote is valuation/execution data, never an input feature. The result is a historical target portfolio; actual fills can differ. Decimal arithmetic ensures total quoted cost never exceeds the cash amount (cash is rounded down to cents). Sub-cent quotes are preserved, so exact totals can have more than two decimal places.

## Output contract for Assignment 1

No Assignment 1 schema was supplied, so the adapter boundary is intentionally simple. `goal_portfolio.csv` has exactly these columns, with one row per positive holding:

```csv
ticker,shares,price,dollar_amount
AAPL,10,125.07,1250.70
```

- `shares`: desired total whole shares, not an incremental buy order.
- `price`: assumed dollar quote per share.
- `dollar_amount`: exact shares times quote.
- Cash is reported separately in `evaluation.txt`, not as a fictitious stock row.
- A zero-holding portfolio exports the header only.

To match a planner that accepts only `ticker,shares`, modify the export line in `core.export_results` to select those columns. If the planner accepts target values instead, map `dollar_amount`. No holdings/account access or trade submission is performed.

Each export writes:

- `goal_portfolio.csv`: target holdings for the planner.
- `ranking.csv`: full confidence ranking, prediction date, quote and last feature date.
- `features_and_labels.csv`: full audit table, including label end dates and `train`, `test`, or `excluded_or_unlabeled` partition markers. The Feature explorer supports ticker search, column sorting and 100-row pages across the full table.
- `evaluation.txt`: settings, ranges, counts, baselines, accuracies, interpretation, budget and warnings.

`example_results/` contains the default demo's completed exports.

## Screenshots for submission

Run the GUI with the demo settings above, or your assignment dataset. Wait until the status reads **Completed**. Use the screenshots from your own completed run:

1. **Overview and Run report:** maximize the window and capture the filename/data summary, settings, date ranges, purge, baseline/forest accuracies, gap and interpretation. Scroll and take a second image if the report does not fit.
2. **Stock ranking:** show the ranking tab with the date, tickers and `probability_up` scores.
3. **Goal portfolio:** show the holdings tab with whole shares and dollar amounts. Capture the portfolio budget panel too if cash/leftover is not already in the first screenshot.
4. Optional: **Feature explorer** tab, then inspect the exported full table to show nonmissing features, `feature_asof < date`, and training `label_end < split_date`.

macOS: Shift–Command–4, then drag over the app (or Space to capture its window). Windows: Win–Shift–S. Clearly identify synthetic-demo screenshots as synthetic; use your actual history for any required market-performance claim.

## Source layout and verification

- `stock_picker.py`: launch entry point and CLI.
- `gui.py`: styled Tkinter workspace, dashboard, tables and queue-based background jobs.
- `test_gui.py`: five real-widget integration tests (skip automatically if no display is available).
- `core.py`: separate loading, feature, split, baseline, training, evaluation, ranking, portfolio and export functions.
- `make_demo.py`: reproducible synthetic-data generator.
- `test_core.py`: regression tests for future-mutation invariance, prefix equivalence, exact formulas, sparse-calendar purge, training isolation, missing values, loaders, one-class forests, reproducibility and budgets.

All 19 tests passed: 14 core regression tests and 5 GUI integration tests. The GUI was exercised on a Linux virtual display, including loading, training, errors, empty portfolios, search, sorting, pagination, export and smaller-window controls. Overview, ranking and portfolio screens were visually inspected at 1320×900; the smaller layout was checked at 1040×760. Native macOS/Windows appearance has not been separately verified. Included screenshots show a real run on synthetic demo data, not a mockup. Take your own completed-run screenshots on your computer for submission.

API references used during implementation:
- https://docs.python.org/3/library/tkinter.ttk.html
- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html
- https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.shift.html
