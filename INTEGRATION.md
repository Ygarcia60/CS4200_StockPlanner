# Reuse of the submitted assignments

## Source provenance

- `previous_assignments/trade_planner.py`: byte-for-byte copy of the uploaded
  Assignment 1 file.
- `previous_assignments/assignment2/stock_picker.py`: matches the uploaded
  Assignment 2 launcher byte-for-byte.
- That launcher imports `core.py` and `gui.py`, which were not in the upload.
  These are recovered, unchanged, from the saved `stock_picker.zip` dated
  November 4. Its launcher exactly matches the newly uploaded file. If you
  edited core.py after that saved version, replace it with your submitted version
  and rerun the integration tests before submission.
- `source_manifest.json` contains SHA-256 hashes for the preserved source files.

## Actual calls, not merely copied files

| Project stage | Original function/class used |
|---|---|
| Price input | Assignment 2 `core.load_history` |
| Six price/volume features | Assignment 2 `core.build_features` |
| Majority comparator | Assignment 2 `core.compute_baseline` |
| Random forest classifier | Assignment 2 `core.train_forest` |
| Equal-dollar goal allocation | Assignment 2 `core.build_portfolio` |
| Trade planning | Assignment 1 `TradePlanner.solve('astar')` inherited by `IntegratedPlanner` |
| Legal trades and cash constraints | Assignment 1 `_neighbors`, `_is_goal`, `_compute_quantity_bounds` |
| Trade reconstruction/results | Assignment 1 `_reconstruct`, `_result`, `_failure` |

## Necessary adapters

The class project supplies train/validation/test partitions rather than invoking
the whole old two-way pipeline. Its ANN learns continuous returns; the forest
keeps the original up/down labels and is compared on direction accuracy. No
classifier probabilities are mislabeled as expected returns.

Allocation first reserves cash for a feasible monotonic 1/10/100-lot liquidation
and repurchase, then calls the original equal-dollar allocator. The reserve is
conservative; the original allocator did not include fees. For a maximum target
q, `q // 100 + 18` bounds the number of monotonic decimal lots for ANY smaller
target. Actual A* fees can be lower and unspent reserve remains cash.

The planner subclass retains the original legal state space and inherited solve
entry point. It replaces only the A* heuristic and frontier tie breaking: shortest
lot distances in a cash-relaxed per-stock graph form a consistent lower bound;
-g favors deeper states when f ties, avoiding huge numbers of equivalent trade
interleavings. This changes search speed, not the optimum in the original bounded
state space. Eight deterministic small cases compare adapted A* to original BFS.
The GUI reports search nodes/time through exports. The search stops visibly at
100000 expanded nodes or 100000 total bounded shares to limit interactive resource
use. No minimum-final-cash, tolerance or sell-only UI is exposed in this class
project; exact goals and sell_only=False are supplied to the original planner.

An optimal lot plan may sell a few shares of a stock it later buys. For example,
a gap of nine shares can sometimes be reached by selling one then buying ten,
using fewer fee-bearing actions than nine one-share buys, if bounds and cash
permit. Do not replace this sequence with a single nine-share order: nine is not
an allowed lot in Assignment 1. Cash is checked after every action.

## Verification

`python -m unittest discover -s tests -v` exercises original-function calls,
original BFS equivalence, fee/cash reconciliation, both embargoes, future-data
invariance, train-only normalization, seventh-input sentiment, real early stopping,
paired ablation, historical headline filtering/caching, API fallbacks, and the
explanation number firewall. GUI smoke validation separately exercises demo load,
training, the five comparison rows, trade display, export and invalid settings.

LLM tests use clearly identified mock responses; example_results is an actual
LLM-off run. Neither is evidence of a live provider response.
