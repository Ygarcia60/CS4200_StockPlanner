"""
The Trade Planner

A complete Tkinter program for planning the cheapest sequence of stock trades.

Assumptions:
- Cash and prices are represented internally as integer cents.
- Every trade deducts the flat fee from cash. A buy also deducts the share cost.
  Therefore cash must cover both the purchase and the fee before a buy is legal.
- Selling receives the share proceeds and then deducts the fee.
- End cash is unconstrained by default. The GUI also offers an optional
  "minimum final cash" field for scenarios where cash is part of the goal.
- Any current holding not listed in the goal table is treated as a goal of
  zero shares, because the requested transformation is into the goal portfolio.
"""

from __future__ import annotations

import heapq
import math
import queue
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


LOT_SIZES = (1, 10, 100)


@dataclass(frozen=True)
class StockSpec:
    symbol: str
    price_cents: int
    sell_only: bool = False


@dataclass(frozen=True)
class GoalSpec:
    target_qty: int
    tolerance_percent: float = 0.0

    @property
    def lower(self) -> int:
        if self.target_qty == 0:
            return 0
        return max(0, math.ceil(self.target_qty * (1.0 - self.tolerance_percent / 100.0)))

    @property
    def upper(self) -> int:
        if self.target_qty == 0:
            return 0
        return math.floor(self.target_qty * (1.0 + self.tolerance_percent / 100.0))


@dataclass(frozen=True)
class Trade:
    side: str
    symbol: str
    lot: int
    price_cents: int

    @property
    def share_value_cents(self) -> int:
        return self.lot * self.price_cents


@dataclass
class SearchResult:
    algorithm: str
    success: bool
    status: str
    trades: List[Trade]
    final_holdings: Dict[str, int]
    final_cash_cents: int
    total_fees_cents: int
    nodes_expanded: int
    runtime_seconds: float

    @property
    def total_trades(self) -> int:
        return len(self.trades)


class TradePlanner:
    """Search-only planner. This class deliberately has no Tkinter imports."""

    def __init__(
        self,
        start_holdings: Dict[str, int],
        start_cash_cents: int,
        stocks: Dict[str, StockSpec],
        goals: Dict[str, GoalSpec],
        fee_cents: int,
        lot_sizes: Sequence[int] = LOT_SIZES,
        min_final_cash_cents: Optional[int] = None,
        node_limit: int = 200_000,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        if start_cash_cents < 0:
            raise ValueError("Starting cash cannot be negative.")
        if fee_cents < 0:
            raise ValueError("Fee cannot be negative.")
        if not lot_sizes:
            raise ValueError("At least one lot size is required.")

        self.symbols = tuple(sorted(set(start_holdings) | set(stocks) | set(goals)))
        self.index = {symbol: i for i, symbol in enumerate(self.symbols)}
        self.start_holdings = {
            symbol: int(start_holdings.get(symbol, 0)) for symbol in self.symbols
        }
        self.stocks = stocks
        self.goals = {
            symbol: goals.get(symbol, GoalSpec(0, 0.0)) for symbol in self.symbols
        }
        self.start_cash_cents = start_cash_cents
        self.fee_cents = fee_cents
        self.lot_sizes = tuple(sorted({int(lot) for lot in lot_sizes if int(lot) > 0}, reverse=True))
        self.max_lot = max(self.lot_sizes)
        self.min_final_cash_cents = min_final_cash_cents
        self.node_limit = node_limit
        self.progress_callback = progress_callback
        self.max_qty = self._compute_quantity_bounds()

        for symbol in self.symbols:
            if symbol not in self.stocks:
                raise ValueError(f"Missing price for {symbol}.")
            if self.stocks[symbol].price_cents <= 0:
                raise ValueError(f"Price for {symbol} must be greater than zero.")
            if self.start_holdings[symbol] < 0:
                raise ValueError(f"Quantity for {symbol} cannot be negative.")

    def _compute_quantity_bounds(self) -> Dict[str, int]:
        bounds: Dict[str, int] = {}
        for symbol in self.symbols:
            goal = self.goals.get(symbol, GoalSpec(0, 0.0))
            # Because lot size 1 is available, an optimal legal plan never needs
            # to buy beyond the goal upper bound or the starting holding.
            bounds[symbol] = max(self.start_holdings.get(symbol, 0), goal.upper)
        return bounds

    def _start_state(self) -> Tuple[Tuple[int, ...], int]:
        holdings = tuple(self.start_holdings[symbol] for symbol in self.symbols)
        return holdings, self.start_cash_cents

    def _holdings_dict(self, holdings: Tuple[int, ...]) -> Dict[str, int]:
        return {symbol: holdings[self.index[symbol]] for symbol in self.symbols}

    def _is_goal(self, state: Tuple[Tuple[int, ...], int]) -> bool:
        holdings, cash = state
        if self.min_final_cash_cents is not None and cash < self.min_final_cash_cents:
            return False
        for symbol in self.symbols:
            qty = holdings[self.index[symbol]]
            goal = self.goals[symbol]
            if qty < goal.lower or qty > goal.upper:
                return False
        return True

    def _heuristic(self, state: Tuple[Tuple[int, ...], int]) -> int:
        """Consistent lower bound: at least ceil(share gap / largest lot) per stock.

        This ignores cash and sell-only restrictions, so it can only be optimistic.
        A single trade changes one stock by at most max_lot shares, so the estimate
        can fall by no more than one after any legal action, making it consistent.
        """
        holdings, _cash = state
        remaining_trades = 0
        for symbol in self.symbols:
            qty = holdings[self.index[symbol]]
            goal = self.goals[symbol]
            if qty < goal.lower:
                gap = goal.lower - qty
            elif qty > goal.upper:
                gap = qty - goal.upper
            else:
                gap = 0
            remaining_trades += math.ceil(gap / self.max_lot)
        return remaining_trades

    def _neighbors(self, state: Tuple[Tuple[int, ...], int]) -> Iterable[Tuple[Tuple[Tuple[int, ...], int], Trade]]:
        holdings, cash = state
        for symbol in self.symbols:
            i = self.index[symbol]
            spec = self.stocks[symbol]
            qty = holdings[i]

            for lot in self.lot_sizes:
                if qty >= lot:
                    next_holdings = list(holdings)
                    next_holdings[i] -= lot
                    next_cash = cash + spec.price_cents * lot - self.fee_cents
                    if next_cash >= 0:
                        yield (tuple(next_holdings), next_cash), Trade("SELL", symbol, lot, spec.price_cents)

            if not spec.sell_only:
                for lot in self.lot_sizes:
                    if qty + lot <= self.max_qty[symbol]:
                        cost = spec.price_cents * lot + self.fee_cents
                        if cash >= cost:
                            next_holdings = list(holdings)
                            next_holdings[i] += lot
                            yield (tuple(next_holdings), cash - cost), Trade("BUY", symbol, lot, spec.price_cents)

    def solve(self, algorithm: str = "astar") -> SearchResult:
        algorithm = algorithm.lower()
        if algorithm not in {"astar", "bfs"}:
            raise ValueError("Algorithm must be 'astar' or 'bfs'.")
        started = time.perf_counter()
        start = self._start_state()

        if self._is_goal(start):
            return self._result(
                algorithm=algorithm,
                status="Start state already satisfies the goal.",
                success=True,
                state=start,
                trades=[],
                nodes_expanded=0,
                started=started,
            )

        if algorithm == "bfs":
            return self._solve_bfs(start, started)
        return self._solve_astar(start, started)

    def _solve_bfs(self, start: Tuple[Tuple[int, ...], int], started: float) -> SearchResult:
        frontier = deque([start])
        parent: Dict[Tuple[Tuple[int, ...], int], Tuple[Tuple[Tuple[int, ...], int], Trade]] = {}
        visited = {start}
        nodes_expanded = 0

        while frontier:
            state = frontier.popleft()
            nodes_expanded += 1
            if nodes_expanded > self.node_limit:
                return self._failure("bfs", "Node limit reached before a plan was found.", nodes_expanded, started)
            if nodes_expanded % 5000 == 0 and self.progress_callback:
                self.progress_callback(f"BFS expanded {nodes_expanded:,} nodes...")

            for next_state, trade in self._neighbors(state):
                if next_state in visited:
                    continue
                visited.add(next_state)
                parent[next_state] = (state, trade)
                if self._is_goal(next_state):
                    return self._result(
                        algorithm="bfs",
                        status="Optimal plan found.",
                        success=True,
                        state=next_state,
                        trades=self._reconstruct(parent, next_state),
                        nodes_expanded=nodes_expanded,
                        started=started,
                    )
                frontier.append(next_state)

        return self._failure("bfs", "No legal plan exists within the finite search space.", nodes_expanded, started)

    def _solve_astar(self, start: Tuple[Tuple[int, ...], int], started: float) -> SearchResult:
        counter = 0
        frontier: List[Tuple[int, int, int, Tuple[Tuple[int, ...], int]]] = []
        heapq.heappush(frontier, (self._heuristic(start), 0, counter, start))
        best_g = {start: 0}
        parent: Dict[Tuple[Tuple[int, ...], int], Tuple[Tuple[Tuple[int, ...], int], Trade]] = {}
        nodes_expanded = 0

        while frontier:
            _f, g, _counter, state = heapq.heappop(frontier)
            if g != best_g.get(state):
                continue
            nodes_expanded += 1
            if nodes_expanded > self.node_limit:
                return self._failure("astar", "Node limit reached before a plan was found.", nodes_expanded, started)
            if nodes_expanded % 5000 == 0 and self.progress_callback:
                self.progress_callback(f"A* expanded {nodes_expanded:,} nodes...")
            if self._is_goal(state):
                return self._result(
                    algorithm="astar",
                    status="Optimal plan found.",
                    success=True,
                    state=state,
                    trades=self._reconstruct(parent, state),
                    nodes_expanded=nodes_expanded,
                    started=started,
                )

            for next_state, trade in self._neighbors(state):
                next_g = g + 1
                if next_g < best_g.get(next_state, math.inf):
                    best_g[next_state] = next_g
                    parent[next_state] = (state, trade)
                    counter += 1
                    heapq.heappush(
                        frontier,
                        (next_g + self._heuristic(next_state), next_g, counter, next_state),
                    )

        return self._failure("astar", "No legal plan exists within the finite search space.", nodes_expanded, started)

    def _reconstruct(
        self,
        parent: Dict[Tuple[Tuple[int, ...], int], Tuple[Tuple[Tuple[int, ...], int], Trade]],
        state: Tuple[Tuple[int, ...], int],
    ) -> List[Trade]:
        trades: List[Trade] = []
        while state in parent:
            state, trade = parent[state]
            trades.append(trade)
        trades.reverse()
        return trades

    def _result(
        self,
        algorithm: str,
        status: str,
        success: bool,
        state: Tuple[Tuple[int, ...], int],
        trades: List[Trade],
        nodes_expanded: int,
        started: float,
    ) -> SearchResult:
        holdings, cash = state
        return SearchResult(
            algorithm=algorithm.upper() if algorithm == "bfs" else "A*",
            success=success,
            status=status,
            trades=trades,
            final_holdings=self._holdings_dict(holdings),
            final_cash_cents=cash,
            total_fees_cents=len(trades) * self.fee_cents,
            nodes_expanded=nodes_expanded,
            runtime_seconds=time.perf_counter() - started,
        )

    def _failure(self, algorithm: str, status: str, nodes_expanded: int, started: float) -> SearchResult:
        start_holdings, start_cash = self._start_state()
        return SearchResult(
            algorithm=algorithm.upper() if algorithm == "bfs" else "A*",
            success=False,
            status=status,
            trades=[],
            final_holdings=self._holdings_dict(start_holdings),
            final_cash_cents=start_cash,
            total_fees_cents=0,
            nodes_expanded=nodes_expanded,
            runtime_seconds=time.perf_counter() - started,
        )


def cents(value: str) -> int:
    return int(round(float(value) * 100))


def money(cents_value: int) -> str:
    sign = "-" if cents_value < 0 else ""
    cents_value = abs(cents_value)
    return f"{sign}${cents_value // 100:,}.{cents_value % 100:02d}"


def normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper()


class ScrollableRows(ttk.Frame):
    def __init__(self, master: tk.Widget, columns: Sequence[str]) -> None:
        super().__init__(master)
        self.columns = columns
        self.rows: List[Dict[str, object]] = []

        self.canvas = tk.Canvas(self, highlightthickness=0, height=170)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind(
            "<Configure>",
            lambda event: self.canvas.itemconfigure(self.canvas_window, width=event.width),
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        for col, label in enumerate(columns):
            ttk.Label(self.inner, text=label, font=("", 10, "bold")).grid(
                row=0, column=col, sticky="w", padx=4, pady=(0, 4)
            )
            self.inner.columnconfigure(col, weight=1)

    def clear(self) -> None:
        for child in self.inner.winfo_children():
            info = child.grid_info()
            if int(info.get("row", 0)) > 0:
                child.destroy()
        self.rows.clear()

    def add_row(
        self,
        symbol: str = "",
        qty: str = "",
        price: str = "",
        sell_only: bool = False,
        tolerance: str = "",
    ) -> None:
        row_index = len(self.rows) + 1
        row: Dict[str, object] = {
            "symbol": tk.StringVar(value=symbol),
            "qty": tk.StringVar(value=qty),
            "price": tk.StringVar(value=price),
            "sell_only": tk.BooleanVar(value=sell_only),
            "tolerance": tk.StringVar(value=tolerance),
        }

        ttk.Entry(self.inner, textvariable=row["symbol"], width=10).grid(row=row_index, column=0, sticky="ew", padx=4, pady=2)
        ttk.Entry(self.inner, textvariable=row["qty"], width=10).grid(row=row_index, column=1, sticky="ew", padx=4, pady=2)
        ttk.Entry(self.inner, textvariable=row["price"], width=10).grid(row=row_index, column=2, sticky="ew", padx=4, pady=2)
        ttk.Checkbutton(self.inner, variable=row["sell_only"]).grid(row=row_index, column=3, sticky="w", padx=4, pady=2)

        if "Tolerance" in self.columns:
            ttk.Entry(self.inner, textvariable=row["tolerance"], width=10).grid(row=row_index, column=4, sticky="ew", padx=4, pady=2)
            remove_col = 5
        else:
            remove_col = 4

        ttk.Button(self.inner, text="Remove", command=lambda r=row: self.remove_row(r)).grid(
            row=row_index, column=remove_col, sticky="ew", padx=4, pady=2
        )
        self.rows.append(row)

    def remove_row(self, row: Dict[str, object]) -> None:
        values = []
        for current in self.rows:
            if current is row:
                continue
            values.append(
                (
                    current["symbol"].get(),
                    current["qty"].get(),
                    current["price"].get(),
                    current["sell_only"].get(),
                    current["tolerance"].get(),
                )
            )
        self.clear()
        for value in values:
            self.add_row(*value)


class TradePlannerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("The Trade Planner")
        self.geometry("1240x820")
        self.minsize(1050, 720)

        self.result_queue: "queue.Queue[object]" = queue.Queue()
        self.worker: Optional[threading.Thread] = None

        self.cash_var = tk.StringVar(value="50.00")
        self.fee_var = tk.StringVar(value="5.00")
        self.algorithm_var = tk.StringVar(value="Compare both")
        self.global_tolerance_var = tk.StringVar(value="0")
        self.min_cash_var = tk.StringVar(value="")
        self.node_limit_var = tk.StringVar(value="200000")
        self.status_var = tk.StringVar(value="Load the example or enter a portfolio, then click Plan.")

        self._configure_style()
        self._build_ui()
        self.load_example()

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        self.configure(bg="#f5f7fb")
        style.configure("TFrame", background="#f5f7fb")
        style.configure("TLabelframe", background="#f5f7fb", padding=8)
        style.configure("TLabelframe.Label", background="#f5f7fb", font=("", 12, "bold"))
        style.configure("TLabel", background="#f5f7fb")
        style.configure("Title.TLabel", font=("", 22, "bold"), foreground="#1f2937")
        style.configure("Subtitle.TLabel", font=("", 11), foreground="#4b5563")
        style.configure("Hint.TLabel", font=("", 10), foreground="#6b7280")
        style.configure("Status.TLabel", font=("", 10, "bold"), foreground="#374151")
        style.configure("Accent.TButton", font=("", 11, "bold"), padding=(12, 8))
        style.configure("TButton", padding=(8, 5))
        style.configure("TEntry", padding=3)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="The Trade Planner", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="Find the minimum-fee sequence of legal buys and sells from your current portfolio to your goal portfolio.",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        controls = ttk.LabelFrame(self, text="3. Search settings")
        controls.grid(row=1, column=0, sticky="ew", padx=16, pady=8)
        for i in range(12):
            controls.columnconfigure(i, weight=1)

        ttk.Label(controls, text="Cash on hand ($)").grid(row=0, column=0, sticky="w", padx=6, pady=(4, 0))
        ttk.Entry(controls, textvariable=self.cash_var, width=12).grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(controls, text="Fee per trade ($)").grid(row=0, column=1, sticky="w", padx=6, pady=(4, 0))
        ttk.Entry(controls, textvariable=self.fee_var, width=12).grid(row=1, column=1, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(controls, text="Algorithm").grid(row=0, column=2, sticky="w", padx=6, pady=(4, 0))
        ttk.Combobox(
            controls,
            textvariable=self.algorithm_var,
            values=("A*", "BFS", "Compare both"),
            state="readonly",
            width=14,
        ).grid(row=1, column=2, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(controls, text="Default tolerance (%)").grid(row=0, column=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Entry(controls, textvariable=self.global_tolerance_var, width=10).grid(row=1, column=3, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(controls, text="Minimum final cash ($)").grid(row=0, column=4, sticky="w", padx=6, pady=(4, 0))
        ttk.Entry(controls, textvariable=self.min_cash_var, width=12).grid(row=1, column=4, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(controls, text="Node limit").grid(row=0, column=5, sticky="w", padx=6, pady=(4, 0))
        ttk.Entry(controls, textvariable=self.node_limit_var, width=11).grid(row=1, column=5, sticky="ew", padx=6, pady=(0, 6))
        ttk.Button(controls, text="Load example", command=self.load_example).grid(row=1, column=6, sticky="ew", padx=6, pady=(0, 6))
        ttk.Button(controls, text="Clear", command=self.clear_inputs).grid(row=1, column=7, sticky="ew", padx=6, pady=(0, 6))
        self.plan_button = ttk.Button(controls, text="Find cheapest plan", command=self.plan, style="Accent.TButton")
        self.plan_button.grid(row=1, column=8, columnspan=4, sticky="ew", padx=6, pady=(0, 6))
        ttk.Label(
            controls,
            text="Blank per-stock tolerance uses the default. Leave minimum final cash blank when cash does not matter at the end.",
            style="Hint.TLabel",
        ).grid(row=2, column=0, columnspan=12, sticky="w", padx=6, pady=(0, 4))

        panes = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        panes.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 8))

        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=2)
        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        current_frame = ttk.LabelFrame(left, text="1. Current portfolio")
        current_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        current_frame.columnconfigure(0, weight=1)
        current_frame.rowconfigure(1, weight=1)
        ttk.Label(
            current_frame,
            text="Enter what you own now. Check sell-only for stocks that may be sold but not bought.",
            style="Hint.TLabel",
        ).grid(row=0, column=0, sticky="w", padx=6, pady=(0, 4))
        self.current_rows = ScrollableRows(current_frame, ("Symbol", "Quantity", "Price", "Sell-only", ""))
        self.current_rows.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        ttk.Button(current_frame, text="Add stock you own", command=self.current_rows.add_row).grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 6))

        goal_frame = ttk.LabelFrame(left, text="2. Goal portfolio")
        goal_frame.grid(row=1, column=0, sticky="nsew")
        goal_frame.columnconfigure(0, weight=1)
        goal_frame.rowconfigure(1, weight=1)
        ttk.Label(
            goal_frame,
            text="Enter desired quantities. Stocks omitted here are treated as a target of 0 shares.",
            style="Hint.TLabel",
        ).grid(row=0, column=0, sticky="w", padx=6, pady=(0, 4))
        self.goal_rows = ScrollableRows(goal_frame, ("Symbol", "Target Qty", "Price", "Sell-only", "Tolerance %", ""))
        self.goal_rows.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        ttk.Button(goal_frame, text="Add target stock", command=self.goal_rows.add_row).grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 6))

        summary_frame = ttk.LabelFrame(right, text="Results summary")
        summary_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        summary_frame.columnconfigure(0, weight=1)
        self.summary_text = tk.Text(summary_frame, height=8, wrap="word", relief="flat", padx=10, pady=8)
        self.summary_text.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        self.summary_text.tag_configure("heading", font=("", 12, "bold"), foreground="#111827")
        self.summary_text.tag_configure("success", foreground="#047857")
        self.summary_text.tag_configure("warning", foreground="#b45309")
        self.summary_text.tag_configure("muted", foreground="#6b7280")

        plan_frame = ttk.LabelFrame(right, text="Ordered trade plan")
        plan_frame.grid(row=1, column=0, sticky="nsew")
        plan_frame.rowconfigure(0, weight=1)
        plan_frame.columnconfigure(0, weight=1)
        self.plan_text = tk.Text(plan_frame, wrap="none", relief="flat", padx=10, pady=8)
        self.plan_text.tag_configure("heading", font=("", 11, "bold"), foreground="#111827")
        self.plan_text.tag_configure("buy", foreground="#1d4ed8")
        self.plan_text.tag_configure("sell", foreground="#b91c1c")
        self.plan_text.tag_configure("muted", foreground="#6b7280")
        yscroll = ttk.Scrollbar(plan_frame, orient="vertical", command=self.plan_text.yview)
        xscroll = ttk.Scrollbar(plan_frame, orient="horizontal", command=self.plan_text.xview)
        self.plan_text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.plan_text.grid(row=0, column=0, sticky="nsew", padx=(6, 0), pady=(6, 0))
        yscroll.grid(row=0, column=1, sticky="ns", pady=(6, 0))
        xscroll.grid(row=1, column=0, sticky="ew", padx=(6, 0), pady=(0, 6))

        status = ttk.Label(self, textvariable=self.status_var, anchor="w", style="Status.TLabel")
        status.grid(row=3, column=0, sticky="ew", padx=16, pady=(0, 10))

    def clear_inputs(self) -> None:
        self.current_rows.clear()
        self.goal_rows.clear()
        self.cash_var.set("0.00")
        self.fee_var.set("5.00")
        self.algorithm_var.set("A*")
        self.global_tolerance_var.set("0")
        self.min_cash_var.set("")
        self.node_limit_var.set("200000")
        self.summary_text.delete("1.0", tk.END)
        self.plan_text.delete("1.0", tk.END)
        self.status_var.set("Cleared. Add the stocks you own, then add your target portfolio.")

    def load_example(self) -> None:
        self.cash_var.set("50.00")
        self.fee_var.set("5.00")
        self.algorithm_var.set("Compare both")
        self.global_tolerance_var.set("0")
        self.min_cash_var.set("")
        self.node_limit_var.set("200000")

        self.current_rows.clear()
        self.goal_rows.clear()

        self.current_rows.add_row("OLD", "60", "10.00", True)
        self.current_rows.add_row("AAPL", "12", "8.00", False)
        self.current_rows.add_row("MSFT", "0", "20.00", False)

        self.goal_rows.add_row("OLD", "0", "10.00", True, "0")
        self.goal_rows.add_row("AAPL", "95", "8.00", False, "5")
        self.goal_rows.add_row("MSFT", "20", "20.00", False, "0")

        self.status_var.set(
            "Example loaded: OLD must be sold first to fund buys; AAPL's 5% tolerance avoids one exact finishing trade."
        )

    def plan(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Planner busy", "A search is already running.")
            return
        try:
            args = self._read_inputs()
        except ValueError as exc:
            messagebox.showerror("Input problem", str(exc))
            return

        self.summary_text.delete("1.0", tk.END)
        self.plan_text.delete("1.0", tk.END)
        self.status_var.set("Searching...")
        self.plan_button.configure(state="disabled")
        self.worker = threading.Thread(target=self._run_search, args=(args,), daemon=True)
        self.worker.start()
        self.after(100, self._poll_results)

    def _read_inputs(self) -> dict:
        start_cash = self._money_field(self.cash_var.get(), "Cash on hand")
        fee = self._money_field(self.fee_var.get(), "Fee")
        if fee < 0:
            raise ValueError("Fee cannot be negative.")
        global_tolerance = self._float_field(self.global_tolerance_var.get(), "Global tolerance %", allow_blank=False)
        if global_tolerance < 0:
            raise ValueError("Global tolerance cannot be negative.")
        node_limit = self._int_field(self.node_limit_var.get(), "Node limit")
        if node_limit <= 0:
            raise ValueError("Node limit must be positive.")
        min_cash = None
        if self.min_cash_var.get().strip():
            min_cash = self._money_field(self.min_cash_var.get(), "Minimum final cash")

        start_holdings: Dict[str, int] = {}
        stocks: Dict[str, StockSpec] = {}
        current_seen = set()
        for row in self.current_rows.rows:
            symbol = normalize_symbol(row["symbol"].get())
            if not symbol and not row["qty"].get().strip() and not row["price"].get().strip():
                continue
            if not symbol:
                raise ValueError("Every current portfolio row needs a symbol.")
            if symbol in current_seen:
                raise ValueError(f"Duplicate current symbol: {symbol}.")
            current_seen.add(symbol)
            qty = self._int_field(row["qty"].get(), f"Current quantity for {symbol}")
            price = self._money_field(row["price"].get(), f"Current price for {symbol}")
            if qty < 0:
                raise ValueError(f"Current quantity for {symbol} cannot be negative.")
            if price <= 0:
                raise ValueError(f"Price for {symbol} must be greater than zero.")
            start_holdings[symbol] = qty
            stocks[symbol] = StockSpec(symbol, price, bool(row["sell_only"].get()))

        goals: Dict[str, GoalSpec] = {}
        goal_seen = set()
        for row in self.goal_rows.rows:
            symbol = normalize_symbol(row["symbol"].get())
            if not symbol and not row["qty"].get().strip() and not row["price"].get().strip():
                continue
            if not symbol:
                raise ValueError("Every goal row needs a symbol.")
            if symbol in goal_seen:
                raise ValueError(f"Duplicate goal symbol: {symbol}.")
            goal_seen.add(symbol)
            qty = self._int_field(row["qty"].get(), f"Goal quantity for {symbol}")
            price = self._money_field(row["price"].get(), f"Goal price for {symbol}")
            tolerance_text = row["tolerance"].get().strip()
            tolerance = global_tolerance if not tolerance_text else self._float_field(tolerance_text, f"Tolerance for {symbol}", allow_blank=False)
            if qty < 0:
                raise ValueError(f"Goal quantity for {symbol} cannot be negative.")
            if price <= 0:
                raise ValueError(f"Price for {symbol} must be greater than zero.")
            if tolerance < 0:
                raise ValueError(f"Tolerance for {symbol} cannot be negative.")
            goals[symbol] = GoalSpec(qty, tolerance)

            sell_only = bool(row["sell_only"].get())
            if symbol in stocks:
                existing = stocks[symbol]
                if existing.price_cents != price:
                    raise ValueError(f"{symbol} has different prices in current and goal tables.")
                stocks[symbol] = StockSpec(symbol, price, existing.sell_only or sell_only)
            else:
                stocks[symbol] = StockSpec(symbol, price, sell_only)
                start_holdings[symbol] = 0

        if not stocks:
            raise ValueError("Enter at least one current or goal stock.")

        return {
            "start_holdings": start_holdings,
            "start_cash_cents": start_cash,
            "stocks": stocks,
            "goals": goals,
            "fee_cents": fee,
            "min_final_cash_cents": min_cash,
            "node_limit": node_limit,
            "algorithm": self.algorithm_var.get(),
        }

    def _money_field(self, text: str, name: str) -> int:
        try:
            value = cents(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number.") from exc
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")
        return value

    def _int_field(self, text: str, name: str) -> int:
        try:
            return int(text.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a whole number.") from exc

    def _float_field(self, text: str, name: str, allow_blank: bool) -> float:
        if allow_blank and not text.strip():
            return 0.0
        try:
            return float(text.strip())
        except ValueError as exc:
            raise ValueError(f"{name} must be a number.") from exc

    def _run_search(self, args: dict) -> None:
        try:
            algorithms = ["astar", "bfs"] if args["algorithm"] == "Compare both" else [args["algorithm"].lower().replace("*", "star")]

            results: List[SearchResult] = []
            for algorithm in algorithms:
                planner = TradePlanner(
                    args["start_holdings"],
                    args["start_cash_cents"],
                    args["stocks"],
                    args["goals"],
                    args["fee_cents"],
                    min_final_cash_cents=args["min_final_cash_cents"],
                    node_limit=args["node_limit"],
                    progress_callback=lambda msg: self.result_queue.put(("progress", msg)),
                )
                results.append(planner.solve(algorithm))
            self.result_queue.put(("done", results, args))
        except Exception as exc:  # Keeps worker failures visible in the GUI.
            self.result_queue.put(("error", str(exc)))

    def _poll_results(self) -> None:
        try:
            while True:
                item = self.result_queue.get_nowait()
                if item[0] == "progress":
                    self.status_var.set(item[1])
                elif item[0] == "error":
                    self.plan_button.configure(state="normal")
                    self.status_var.set("Search stopped.")
                    messagebox.showerror("Search problem", item[1])
                    return
                elif item[0] == "done":
                    self.plan_button.configure(state="normal")
                    self._show_results(item[1], item[2])
                    return
        except queue.Empty:
            pass
        if self.worker and self.worker.is_alive():
            self.after(100, self._poll_results)
        else:
            self.plan_button.configure(state="normal")

    def _show_results(self, results: List[SearchResult], args: dict) -> None:
        self.summary_text.delete("1.0", tk.END)
        self.plan_text.delete("1.0", tk.END)

        self.summary_text.insert(tk.END, "Search report\n", "heading")
        for result in results:
            tag = "success" if result.success else "warning"
            self.summary_text.insert(tk.END, f"{result.algorithm}: {result.status}\n", tag)
            self.summary_text.insert(
                tk.END,
                f"  Trades: {result.total_trades}    Total fees: {money(result.total_fees_cents)}    "
                f"Nodes expanded: {result.nodes_expanded:,}    Runtime: {result.runtime_seconds:.4f}s\n",
            )
        if len(results) == 2 and results[0].success and results[1].success:
            same = results[0].total_trades == results[1].total_trades
            tag = "success" if same else "warning"
            self.summary_text.insert(
                tk.END,
                f"\nOptimality check: A* and BFS returned the same trade count: {same}.\n",
                tag,
            )
        self.summary_text.insert(
            tk.END,
            "\nRules used: each trade deducts the fee from cash; final cash is unconstrained unless the minimum final cash box is filled.",
            "muted",
        )

        preferred = next((r for r in results if r.success), results[0])
        self._render_plan(preferred, args)
        if preferred.success:
            self.status_var.set(f"{preferred.algorithm} found an optimal {preferred.total_trades}-trade plan.")
        else:
            self.status_var.set(preferred.status)

    def _render_plan(self, result: SearchResult, args: dict) -> None:
        start_holdings = {symbol: args["start_holdings"].get(symbol, 0) for symbol in sorted(args["stocks"])}
        cash = args["start_cash_cents"]
        holdings = dict(start_holdings)
        self.plan_text.insert(tk.END, f"Showing plan from {result.algorithm}\n", "heading")
        self.plan_text.insert(tk.END, f"Start cash: {money(cash)} | holdings: {self._format_holdings(holdings)}\n\n", "muted")

        if not result.success:
            self.plan_text.insert(tk.END, result.status)
            return

        header = f"{'Step':>4}  {'Side':<4}  {'Symbol':<8} {'Lot':>5} {'Price':>10} {'Running Cash':>14}  Holdings\n"
        self.plan_text.insert(tk.END, header)
        self.plan_text.insert(tk.END, "-" * (len(header) + 50) + "\n")
        for step, trade in enumerate(result.trades, start=1):
            if trade.side == "BUY":
                cash -= trade.share_value_cents + args["fee_cents"]
                holdings[trade.symbol] = holdings.get(trade.symbol, 0) + trade.lot
            else:
                cash += trade.share_value_cents - args["fee_cents"]
                holdings[trade.symbol] = holdings.get(trade.symbol, 0) - trade.lot
            line = (
                f"{step:>4}  {trade.side:<4}  {trade.symbol:<8} {trade.lot:>5} "
                f"{money(trade.price_cents):>10} {money(cash):>14}  {self._format_holdings(holdings)}\n"
            )
            self.plan_text.insert(tk.END, line, "buy" if trade.side == "BUY" else "sell")

        self.plan_text.insert(tk.END, "\nFinal portfolio\n", "heading")
        self.plan_text.insert(tk.END, f"Cash: {money(result.final_cash_cents)}\n")
        self.plan_text.insert(tk.END, f"Holdings: {self._format_holdings(result.final_holdings)}\n")
        self.plan_text.insert(tk.END, f"Total trades: {result.total_trades}\n")
        self.plan_text.insert(tk.END, f"Total fees: {money(result.total_fees_cents)}\n")

    def _format_holdings(self, holdings: Dict[str, int]) -> str:
        return ", ".join(f"{symbol}:{qty}" for symbol, qty in sorted(holdings.items()))


def build_planner_for_tests(
    start: Dict[str, int],
    cash_dollars: str,
    prices: Dict[str, str],
    goals: Dict[str, Tuple[int, float]],
    sell_only: Optional[Iterable[str]] = None,
    fee_dollars: str = "5.00",
    min_cash_dollars: Optional[str] = None,
    node_limit: int = 100_000,
) -> TradePlanner:
    sell_only_set = set(sell_only or [])
    all_symbols = set(start) | set(prices) | set(goals)
    stocks = {
        symbol: StockSpec(symbol, cents(prices[symbol]), symbol in sell_only_set)
        for symbol in all_symbols
    }
    goal_specs = {symbol: GoalSpec(qty, tol) for symbol, (qty, tol) in goals.items()}
    min_cash = cents(min_cash_dollars) if min_cash_dollars is not None else None
    return TradePlanner(
        start,
        cents(cash_dollars),
        stocks,
        goal_specs,
        cents(fee_dollars),
        min_final_cash_cents=min_cash,
        node_limit=node_limit,
    )


def run_tests() -> None:
    exact = build_planner_for_tests(
        {"A": 0},
        "100.00",
        {"A": "1.00"},
        {"A": (12, 0.0)},
    )
    r = exact.solve("astar")
    assert r.success and r.total_trades == 3 and r.final_holdings["A"] == 12

    sell_first = build_planner_for_tests(
        {"OLD": 10, "NEW": 0},
        "0.00",
        {"OLD": "10.00", "NEW": "10.00"},
        {"OLD": (0, 0.0), "NEW": (5, 0.0)},
    )
    r = sell_first.solve("astar")
    assert r.success and r.trades[0].side == "SELL" and r.trades[0].symbol == "OLD"

    sell_only = build_planner_for_tests(
        {"X": 0},
        "100.00",
        {"X": "1.00"},
        {"X": (1, 0.0)},
        sell_only={"X"},
    )
    r = sell_only.solve("bfs")
    assert not r.success

    exact_goal = build_planner_for_tests(
        {"A": 0},
        "500.00",
        {"A": "1.00"},
        {"A": (95, 0.0)},
    ).solve("astar")
    tolerant_goal = build_planner_for_tests(
        {"A": 0},
        "500.00",
        {"A": "1.00"},
        {"A": (95, 5.0)},
    ).solve("astar")
    assert exact_goal.success and tolerant_goal.success
    assert tolerant_goal.total_trades < exact_goal.total_trades

    infeasible = build_planner_for_tests(
        {"A": 0},
        "0.00",
        {"A": "10.00"},
        {"A": (1, 0.0)},
    ).solve("astar")
    assert not infeasible.success

    compare = build_planner_for_tests(
        {"OLD": 20, "B": 0},
        "0.00",
        {"OLD": "5.00", "B": "2.00"},
        {"OLD": (0, 0.0), "B": (10, 0.0)},
    )
    a = compare.solve("astar")
    b = compare.solve("bfs")
    assert a.success and b.success and a.total_trades == b.total_trades
    print("All tests passed.")


if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        run_tests()
    else:
        app = TradePlannerApp()
        app.mainloop()
