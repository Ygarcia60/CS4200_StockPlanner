# StockLab — CS 4200.02, Assignment 3

A runnable Tkinter desktop application. Python owns market data, features, dates,
models, ranking, share counts, fees and planning. The optional LLM supplies
headline sentiment and chooses wording for a verified plan.

## Run

Python 3.11 or newer recommended. Extract this folder, open a terminal in it:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Windows: use `py -m venv .venv` and `.venv\Scripts\activate` instead.
Tkinter is part of most Python installations; test with `python -m tkinter`.
On Debian/Ubuntu install `python3-tk` if missing. On macOS, the Python.org
installer includes Tk. No plotting library or GPU is required.

Click **Use bundled offline demo**, leave LLM disabled, then **Run complete
pipeline**. The sidebar scrolls to reveal cash, fees and LLM settings. All seven
tabs show stages. Export completed run saves audit tables and the finished plan.
Changing settings requires a rerun before export.

Command-line smoke run (no desktop or network required):

```sh
python app.py --demo --epochs 60 --out results
python -m unittest discover -s tests -v
```

The bundled demo contains eight **synthetic** stocks, not real market quotes.
Its default split dates work immediately. `make_demo.py` regenerates it using a
fixed seed. `example_results/` contains a completed offline run. Its forest
slightly beats the neural network on test RMSE; this is reported honestly.

## Inputs and settings

Price history: UTF-8 CSV, long format, one row per stock per session:

```csv
date,ticker,price,volume
2023-01-03,ABC,125.50,1200000
2023-01-04,ABC,126.10,1130000
```

Use enough history for the moving windows and all three splits, usually multiple
years. Prices must be positive and volumes nonnegative. Header aliases include
symbol/stock, close/adjclose and vol. If both close and adjclose exist, close is
selected; use an explicit `price` column to choose. Comma/semicolon/tab separators
are detected. Conflicting duplicate ticker/date rows are rejected. Invalid numeric
cells remain missing, affected windows are excluded, and warnings are shown;
there is no backfill or future-informed imputation. Wide-format files must first
be reshaped into the documented long layout.

News CSV:

```csv
published_at,ticker,headline
2023-01-03T14:00:00Z,ABC,Company announces expansion
```

Aliases date/datetime/timestamp and title/news are accepted. Naive timestamps are
interpreted as UTC. Empty news with valid headers works with neutral sentiment.
An input news file is required even with LLM off, for source auditing.

Optional current holdings CSV:

```csv
ticker,shares
ABC,10
```

Omitting holdings starts with cash only. Available cash is **free cash**, in
addition to existing holdings. Shares are nonnegative integers; fee is a flat
USD charge per executed ticker order. Every existing holding requires a price on
the ranking date. All prices must use one currency and a consistent share basis.
The app does not fetch quotes or adjust splits/dividends. Do not mix adjusted
historical price units with unadjusted current holdings. Point-in-time data and a
historically appropriate stock universe are needed for a defensible backtest.

Validation starts and test starts are inclusive YYYY-MM-DD dates. Defaults fit the
demo. Hidden layers are comma-separated (e.g. 32,16), learning rate defaults to
0.001, epochs to 60, sentiment weight to 0.2, top N to 5, cash to 10000 and fee to
2.00. Validation messages explain invalid input or insufficient history.

## Leakage and model audit

- `features.py`: all six features at date t use only observations strictly before
  t, grouped by ticker. Price and volume are shifted one observation before
  rolling calculations. The label is P[t+20]/P[t]-1. Twenty means observed sessions
  per ticker, not calendar days. Missing observations are not invented.
- `split_dates`: chronological train/validation/test. The last twenty observed
  market dates on the earlier side of **each** boundary are purged. Additionally,
  every training label ends before validation starts and every validation label
  ends before test starts, including sparse stock histories. Warm-up and unknown
  terminal labels are excluded. Minimum labeled date counts are 60/20/20.
- `model.py`: StandardScaler is fit on training features only. Displayed means,
  population standard deviations and actual divisors make the transform auditable.
  Target scaling also uses only train statistics and is exported. All loss and
  comparison metrics are converted back to original fractional return units.
- The MLP uses fixed seed 42, Adam, no shuffle and one partial_fit call per epoch.
  Live training/validation MSE is plotted. The checkpoint with lowest validation
  MSE is restored. Test data never select an epoch or fit a scaler.
- A training-mean baseline, reference random forest regressor and MLP are compared
  on identical test rows using RMSE, MAE, R-squared and direction accuracy.
  Lower RMSE/MAE is better. Metrics are descriptive holdout results, not evidence
  of statistical significance or profitability. Repeated tuning against test
  results would invalidate its role as an untouched holdout.
- Ranking uses the final **labeled test date**, not the last raw CSV date. Its
  execution quotes are that date's prices, used only by deterministic allocation
  and planning; they are not input features. This is a historical plan, not a live
  recommendation. News is restricted to the prior seven calendar days, strictly
  before midnight UTC of the ranking date, with at most five headlines per stock.

## LLM boundary: structurally constrained

LLM off is the default and makes **zero network calls**. Sentiment is zero and
explanation is skipped. Missing configuration, malformed responses and API errors
produce visible neutral/skip warnings without stopping the numerical pipeline.

`llm.py` is the only HTTP boundary. Use an OpenAI-compatible `/chat/completions`
provider supporting JSON-object responses. Supply the base URL, model and key in
the GUI, or set `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` before launch. Base URL
defaults to `https://api.openai.com/v1`; model and key have no hard-coded defaults.
HTTPS is required except for localhost. Keys are masked and excluded from exports.
Calls are sequential with a timeout. Live provider authentication was not tested;
provider behavior is covered with deterministic mock responses and failure tests.

Sentiment receives only the ticker and eligible headlines with numeric strings
redacted. It never receives prices, model outputs, portfolio data or parameters.
Response schema is exactly `{"sentiment": 0.5, "reason": "Positive business news"}`.
Finite numeric scores are clamped to [-1,1]; invalid types, duplicate JSON keys,
nonfinite values, bad schema or a nonqualitative reason fall back to neutral.
The score is the sole permitted LLM-produced numeric signal. Reasons have length
and content restrictions and are display-only; no number is extracted from them.

**The explanation intentionally does not accept free-form generated prose.**
`explanation.py` builds alternative approved sentences with placeholders from the
validated plan. The LLM sees the finished plan, exact facts and sentence choices,
and returns only a JSON list of sentence IDs, one choice per required group.
Python rejects unknown/extra/duplicate/missing choices, fixes the execution order
and inserts all quantities, dates, prices, fees and cash from verified facts.
Thus the model chooses wording but cannot supply a financial value. This is a
restricted language-generation implementation of the assignment's numerical
firewall. The GUI shows both the resulting paragraph and exact system/user prompt;
exports include sentiment prompts too. Failed explanation responses are skipped.
No LLM output can alter the model, ranking rule, cash, goal or trade plan.

## Allocation and Assignment 1/2 replacement adapters

`allocation.py` computes:

```
final_score = (1 - weight) * predicted_return + weight * 0.05 * sentiment
```

Returns are fractions; 0.05 maps maximum sentiment to a five-percentage-point
signal. This fixed scale is an explicit heuristic, not a learned return estimate.
Rank descending, ticker breaks ties, select top N even if all scores are negative.
Equal-dollar caps use current equity (cash plus holdings), minus a conservative
fee reserve of `(number of current positions + number of selected stocks) * fee`.
Whole shares are rounded down. Unused caps and excess reserve stay as cash; tiny
budgets may buy no shares. The final actual cash and fees come from the planner.

Your original Assignment 1 and 2 source and walkthrough were not attached. The
following **working reference adapters**, not empty stubs, are in `adapters.py`:

```python
train_forest(X_train, y_train, seed=42)  # fitted object with predict(X) -> returns
plan_trades(current, goal, fee, prices, cash)  # validated plan dictionary
```

The forest is a regression adaptation of Assignment 2 because all three models
must predict the same continuous return target. If your earlier forest is a
classifier, adapt it to regression rather than treating class probability as a
return. It must fit only the supplied training inputs.

Current/goal map tickers to integer shares; prices map tickers to quotes. Fee/cash
are decimal-compatible strings. `planner.py` documents and returns the exact plan
schema, with orders (step, side, ticker, shares, price, gross, fee, cash_after),
cash_initial, cash_final, fee_total, current, goal and cost_model. Decimal arithmetic
prevents budget overspending from binary rounding. An independent validator replays
the returned orders and checks the goal, cash, fees, quotes and cost optimality.

Reference assumptions: fixed prices during execution, unlimited liquidity, no
shorting, flat fee per ticker order, and no taxes/spread/slippage. One net order per
changed ticker attains the lower bound on fees. Sells fund buys; larger net sale
proceeds come first to fund small positions whose fees exceed proceeds. If no
cash-feasible sequence exists under this model, the run reports an error. A more
complex Assignment 1 fee model requires adapting allocation's fee reserve and the
validator/cost model as well as replacing the planner.

`portfolio.csv` is the goal-portfolio interchange file (ticker, whole shares and
other documented columns). `trades.csv` and `plan.json` contain execution details.
Inspect the headers before adapting to your Assignment 1's actual input format.

## Files, checks and submission screenshots

Modules: data, features, model, llm, sentiment, allocation, planner, explanation,
pipeline, adapters and gui. Background workers communicate through a queue; Tk is
updated only on the GUI thread. Dependencies are in requirements.txt. Tests cover
future-data invariance, both embargoes, train-only scaling, headline cutoffs,
neutral fallbacks, explanation rejection, allocation and exact fee reconciliation.
The desktop workflow was also exercised with a virtual display: demo load,
background training, comparison, plan display, export, invalid input and minimum
window size.

For a submission, include the source folder, requirements.txt, README, your input
CSVs and an exported completed run. Take screenshots of Data & splits, Training
(scaler and losses), Compare, Signals, Portfolio and Trades. If demonstrating the
optional LLM, include Explanation with its raw prompt, and the sentiment reasons.
Do not include API keys. Screenshots of LLM-off runs should plainly show that the
explanation was skipped; do not present mocked text as a live API response.

This README describes the supplied brief; follow any additional instructor upload
or walkthrough requirements when you receive them.
