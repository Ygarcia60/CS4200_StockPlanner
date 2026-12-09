# StockLab — CS 4200.02 integrated class project

This revision integrates the submitted Assignment 1 and Assignment 2 code and
follows Project-Walkthrough.html. Start with [DEMO_GUIDE.md](DEMO_GUIDE.md) for
recording. See [INTEGRATION.md](INTEGRATION.md) for exact reuse and adaptations.

## Run

Use Python 3.11 or 3.12 with Tkinter. In this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Windows PowerShell (no activation needed):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Tkinter test: `python -m tkinter`. Python.org installers for Windows/macOS include
Tk; Linux may need `python3-tk`. Startup prints a message while importing numerical
libraries. The terminal stays occupied until you close the GUI.

## Offline mode — no API key required

Leave **Enable LLM API calls** unchecked. Click **Use bundled offline demo**, then
**Run complete pipeline**. Sentiment is zero, both ANN variants run, and the
explanation is explicitly skipped. The bundled stock histories/headlines are
**synthetic**, not real market data or evidence of investment performance.

Defaults: validation starts 2022-01-03; test starts 2023-01-02; hidden layers 32,16;
learning rate .001; at most 60 epochs per ANN; patience 10; sentiment weight 1;
top five; cash $10000; fee $2 **per lot trade**. Scroll the sidebar to see all inputs.

CLI and tests:

```sh
python app.py --demo --epochs 30 --out results
python -m unittest discover -s tests -v
```

`example_results/` contains a real completed offline run, not a mocked LLM run.

## Supply an API key / online mode

Scroll to the LLM settings in the GUI. Enter the **API base URL**, **model**, and
**API key**, enable the checkbox, and rerun. Alternatively set these environment
variables before launching (the GUI reads them; a .env file is NOT auto-loaded):

```sh
export LLM_BASE_URL='https://api.openai.com/v1'
export LLM_MODEL='YOUR_JSON_CAPABLE_MODEL'
export LLM_API_KEY='YOUR_API_KEY'
python app.py
```

PowerShell uses `$env:LLM_MODEL = 'YOUR_JSON_CAPABLE_MODEL'` and analogous assignments.
Use your provider's actual model identifier; no default model/key is embedded.
`llm.py` uses an OpenAI-compatible `/chat/completions` endpoint with JSON-object
responses. HTTPS is required except localhost. Keys are masked, never exported,
and must not be committed or included in recordings. API calls can incur charges.
No live paid API was used in development; live response handling is tested with mocks.

Historical sentiment is computed for every eligible stock/date, **before model
training**, using only news strictly before that date. Identical ticker/headline
prompts are cached within the run. The GUI's maximum sentiment calls defaults to
500; after that limit, previously cached responses remain usable and unseen prompts
use neutral scores. One additional call explains the finished plan. Raise the limit
if your dataset needs full coverage, allowing for API cost and runtime. There is no
cross-run response cache. Provider errors activate a circuit breaker; malformed
individual responses fall back to neutral without disabling later valid prompts.
Check Data & splits and `sentiment_coverage.json` before interpreting an experiment.
Partial coverage or all-neutral scores must be disclosed, not presented as successful
full sentiment evaluation. LLM text can vary across runs despite temperature zero.

## Input files

Prices: CSV/TSV/semicolon, one row per stock per observed session:

```csv
date,ticker,price,volume
2023-01-03,ABC,125.50,1200000
```

Assignment 2's loader accepts symbol/close aliases, a single-stock file, or wide
pairs such as `Date,AAPL_Close,AAPL_Volume`. Prices must be positive, volumes
nonnegative. Conflicting duplicates are rejected; missing numeric cells remain
missing and affected feature windows are excluded, never filled with future data.
Use daily timezone-free dates. All values must use consistent USD/share units.

News:

```csv
published_at,ticker,headline
2023-01-02T14:00:00Z,ABC,Company announces expansion
```

Naive timestamps are UTC. A header-only news file is allowed. For each prediction
date, use at most five headlines from the prior seven calendar days, strictly
before that date's midnight UTC. Same-day/future news cannot enter the prompt.

Optional holdings:

```csv
ticker,shares
ABC,10
```

Omitting holdings means cash only. Available cash is free cash **in addition to**
existing positions. Positive holdings require a quote on the decision date.
The decision date is the last **labeled test date**, not the last CSV observation.
This is a historical plan. Execution quotes round half-up to cents to match
Assignment 1. Raw prices still drive model features/labels. Supply a consistent
price/holdings basis: the app does not adjust corporate actions, fetch prices or
repair survivorship bias in the input universe.

## Pipeline and grading audit

1. Load sources and show row counts, date ranges, tickers and counts per ticker.
2. Call Assignment 2's past-only feature builder. Six features at t use data no
   later than t-1. Add continuous label `P[t+20]/P[t]-1` for the neural networks;
   twenty means observed sessions per ticker. Unknown terminal labels stay missing.
3. Split chronologically; purge the last 20 observed market dates on the earlier
   side of BOTH boundaries. Also enforce `label_end < next_boundary`, protecting
   sparse calendars. Require at least 60 train, 20 validation and 20 test dates.
4. Score date-safe historical headlines. Join one raw sentiment value per row.
5. Fit normalization on TRAIN ONLY, including sentiment. Display means, population
   standard deviations and divisors. Scale the seventh input, then multiply it by
   the user weight. Weight zero disables it; weight one uses its full scaled value.
   Target scaling also uses training data only and is exported.
6. Train two identically configured seven-input ANNs: actual sentiment versus raw
   sentiment zeroed before scaler fitting. Same seed (42), chronological order,
   ReLU/linear output/Adam/MSE. Validation selects checkpoints; patience stops
   training; test never selects an epoch. Both histories are exported. The chart
   shows train/validation loss for the currently training or last trained variant.
7. Call the original Assignment 2 `RandomForestClassifier` on training rows only
   (200 trees, depth 6, minimum leaf 5, seed 42). Compare its directional accuracy
   with both ANNs and a majority class chosen from TRAIN BEFORE fitting. Display
   train/test gap and baseline alongside each result. Classifiers have N/A return
   error: probabilities are not returns. A training-mean return baseline supplies
   an additional RMSE/MAE/R-squared comparator. Report sentiment-minus-zero accuracy
   and explicitly state when predictions are identical. Scores are not guarantees
   or significance tests; overlapping forward labels are correlated.
8. Rank by the sentiment ANN's expected return, ticker breaking ties. **No second
   post-prediction sentiment blend.** Call Assignment 2's equal-dollar allocation
   with a conservative reserve for Assignment 1's lot fees. Floor to whole shares,
   retain unused caps/reserve as cash. Even negative predictions can be top picks.
9. Call the submitted Assignment 1 planner's `solve('astar')` via a documented
   subclass. Preserve legal transitions and lots 1/10/100, fee on every trade,
   no negative cash/shorting, exact goal (zero tolerance), fixed cent quotes and
   original position bounds. Search minimizes trade count and therefore flat fees.
   Independently replay every trade and verify all totals. Node/share limits produce
   explicit errors; they never silently return an unproven or partial plan.
10. Optionally explain the verified plan and show the exact raw prompt.

## Structural LLM boundary

Only `llm.py` can send HTTP requests. Sentiment prompts contain eligible headlines
(with numeric strings redacted) and ticker, never model predictions, prices, cash,
fees or share counts. The response must contain exactly `sentiment` and `reason`;
finite numeric score is clamped to [-1,1]. Reasons are one line, at most twelve
words, and reject numeric/currency/date language. They are display-only. Invalid
JSON/types/extra keys/nonfinite values fall back to neutral with visible warnings.
The sentiment score is the only LLM-origin numerical signal.

The explanation is deliberately constrained: the LLM receives the validated plan
and approved alternative sentences with placeholders. It returns **sentence IDs**,
not free financial prose. Python validates selections, enforces trade order and
inserts only verified plan facts. Unknown/duplicate/missing choices fail closed.
This restricts language freedom so numerical correctness is enforced by code,
not just a prompt. The output is a paragraph; raw system/user prompts are shown
alongside it and exported. Explanation API failure skips text with a warning.

Exports include features with partitions and dated sentiment, normalization,
comparison, both loss histories, ranking, portfolio, trades, verified plan JSON,
ablation result, sentiment coverage, prompt/response audit and explanation prompt.
`portfolio.csv` uses ticker,shares,price,dollar_amount. Preserve exports from the
run you actually record. Do not include credentials or .venv in the submission.
