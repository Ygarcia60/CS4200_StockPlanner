# Classmate setup and recording guide

## Get the project

Use this integrated ZIP, or a repository updated with its contents. An older
repository checkout will still contain the previous reference implementations.

Install Python 3.11 or 3.12 with Tkinter. Then either download GitHub's Code →
Download ZIP and extract it, or clone:

```sh
git clone https://github.com/Ygarcia60/CS4200_StockPlanner.git
cd CS4200_StockPlanner
```

Open a terminal in the extracted/cloned folder (the one containing app.py).

**macOS / Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

**Windows PowerShell** (activation is not required)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

If Tkinter is missing, see README.md. The Python.org Windows/macOS installers
usually include it. Do a full rehearsal before recording.

## Run and record

1. Click **Use bundled offline demo**. The bundled CSVs contain synthetic prices,
   dated headlines and holdings; no download or market API is needed.
2. Keep default split dates, hidden layers 32,16, learning rate 0.001, maximum 60 epochs and patience 10.
   Scroll the sidebar to show cash, fee, number of picks and the LLM toggle.
3. Leave **Enable LLM API calls** off for the initial rehearsal. Click **Run
   complete pipeline**. Training runs in the background.
4. Show **Data & splits**: input counts, chronological ranges, and purges at both
   boundaries. Explain that features use only previous observations.
5. Show **Training**: training-only normalization statistics, train/validation
   loss curves, and the chosen validation checkpoint.
6. Show **Compare**: training-majority baseline, your Assignment 2 forest, and both ANN variants (sentiment versus zeroed) metrics. Describe
   the actual winner; do not claim the network must be best.
7. Show **Signals**: predicted continuous returns, neutral sentiment in offline
   mode, and expected-return ranking. Sentiment is the seventh network input.
8. Show **Portfolio** and **Trades**: whole-share goals, trades, fees and leftover
   cash. Your Assignment 1 A* planner minimizes fees with lots of 1, 10 or 100 shares. Each lot is a separate fee-bearing trade.
9. Show **Explanation**: offline mode explicitly skips it. Click **Export
   completed run** and choose a new folder to show the audit outputs.

## Optional live LLM demonstration

To demonstrate actual sentiment and explanation, enter an OpenAI-compatible API
base URL, model and API key in the sidebar, enable the toggle and rerun. Make sure
the account supports JSON responses and has sufficient API access. Calls may incur
provider charges. Keep credentials out of recordings and Git commits.

Show sentiment reasons and the final explanation beside its exact prompt. Explain
that the LLM chooses approved sentence wording; Python supplies all verified plan
numbers. Malformed responses/API failures give visible neutral or skipped results.
Do not describe an offline run as a live LLM demonstration.

## Getting updates

For a cloned copy, run `git pull` before the next recording, then reinstall
requirements if they changed. For a ZIP copy, download and extract the new ZIP.
Save your own inputs and exported runs separately so updates do not overwrite them.

Both previous assignments are now integrated. See INTEGRATION.md for provenance
and adapters. Source files are preserved under previous_assignments/.

The sentiment-enabled run automatically trains and evaluates a matching network
with sentiment zeroed, using identical date partitions and settings. Show both
results and describe the actual difference. If identical, say so. Historical
scoring requires API calls; identical prompts are cached within the run. The call
limit is visible in the sidebar. Check the coverage/warnings before recording.
Do not show a fallback or limited-coverage run as a fully successful LLM experiment.
