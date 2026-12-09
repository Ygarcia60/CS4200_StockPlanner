"""Desktop presentation only. All model/portfolio calculations remain in core.py.
Tk is accessed only on the main thread; workers communicate through a queue.
"""
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font
from tkinter.scrolledtext import ScrolledText

import pandas as pd
from core import Config, FEATURES, load_history, run_pipeline, export_results

BG = '#f3f5f9'
WHITE = '#ffffff'
NAVY = '#14243c'
INK = '#1c2d46'
MUTED = '#586b83'
LINE = '#dce3ed'
BLUE = '#245eea'
TEAL = '#087f75'
AMBER = '#975d0b'
UI_FONT = 'Helvetica'


def money(value):
    return f'${float(value):,.2f}'


def label(parent, text='', size=10, color=INK, bold=False, bg=None, **kw):
    return tk.Label(parent, text=text, font=(UI_FONT, size, 'bold' if bold else 'normal'),
                    bg=bg or parent.cget('bg'), fg=color, anchor='w', **kw)


def panel(parent, **kw):
    return tk.Frame(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1, **kw)


class DataTable(tk.Frame):
    """Formatted, sortable, searchable table with bounded page rendering."""
    def __init__(self, parent, columns, empty, page_size=100):
        super().__init__(parent, bg=WHITE)
        self.spec = columns  # key, readable title, width, formatting function
        self.data = pd.DataFrame(columns=[c[0] for c in columns])
        self.page_size, self.page = page_size, 0
        self.sort_key, self.desc = None, False
        toolbar = tk.Frame(self, bg=WHITE)
        toolbar.pack(fill='x', pady=(0, 12))
        label(toolbar, 'Find a stock', color=MUTED).pack(side='left', padx=(0, 10))
        self.query = tk.StringVar()
        ttk.Entry(toolbar, textvariable=self.query, width=22).pack(side='left')
        self.count = tk.StringVar(value='No results yet')
        label(toolbar, textvariable=self.count, color=MUTED).pack(side='right')
        self.query.trace_add('write', lambda *_: self.refresh(reset=True))
        box = tk.Frame(self, bg=WHITE)
        box.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(box, columns=[c[0] for c in columns], show='headings', selectmode='browse', height=5)
        for key, title, width, formatter in columns:
            self.tree.heading(key, text=title, command=lambda k=key: self.sort(k))
            self.tree.column(key, width=width, minwidth=80,
                             anchor='e' if key in ['shares', 'price', 'dollar_amount', 'probability_up'] else 'w')
        vs = ttk.Scrollbar(box, orient='vertical', command=self.tree.yview)
        hs = ttk.Scrollbar(box, orient='horizontal', command=self.tree.xview)
        self.tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        vs.grid(row=0, column=1, sticky='ns')
        hs.grid(row=1, column=0, sticky='ew')
        box.rowconfigure(0, weight=1)
        box.columnconfigure(0, weight=1)
        self.tree.tag_configure('stripe', background='#f7f9fc')
        self.empty_label = label(box, empty, size=12, color=MUTED, bg=WHITE, justify='center', wraplength=500)
        self.empty_label.place(relx=.5, rely=.42, anchor='center')
        self.empty_text = empty
        footer = tk.Frame(self, bg=WHITE)
        footer.pack(fill='x', pady=(12, 0), side='bottom', before=box)
        label(footer, 'Click a column heading to sort.', size=9, color=MUTED).pack(side='left')
        self.next = ttk.Button(footer, text='Next >', command=lambda: self.move(1), width=9)
        self.next.pack(side='right')
        self.prev = ttk.Button(footer, text='< Previous', command=lambda: self.move(-1), width=11)
        self.prev.pack(side='right', padx=6)
        self.refresh()

    def set_data(self, data):
        self.data = data.copy()
        self.page = 0
        self.sort_key = None
        self.query.set('')
        self.refresh()

    def sort(self, key):
        self.desc = not self.desc if self.sort_key == key else key == 'probability_up'
        self.sort_key = key
        self.refresh(reset=True)

    def move(self, amount):
        self.page += amount
        self.refresh()

    def refresh(self, reset=False):
        if reset:
            self.page = 0
        data = self.data
        query = self.query.get().strip()
        if query and 'ticker' in data:
            data = data.loc[data.ticker.astype(str).str.contains(query, case=False, regex=False)]
        if self.sort_key and self.sort_key in data:
            data = data.sort_values(self.sort_key, ascending=not self.desc, kind='stable', na_position='last')
        pages = max(1, (len(data) + self.page_size - 1) // self.page_size)
        self.page = max(0, min(self.page, pages-1))
        part = data.iloc[self.page*self.page_size:(self.page+1)*self.page_size]
        self.tree.delete(*self.tree.get_children())
        for i, (_, row) in enumerate(part.iterrows()):
            values = []
            for key, _, _, formatter in self.spec:
                value = row.get(key)
                values.append('--' if pd.isna(value) else formatter(value))
            self.tree.insert('', 'end', values=values, tags=('stripe',) if i % 2 else ())
        for key, title, _, _ in self.spec:
            arrow = (' v' if self.desc else ' ^') if self.sort_key == key else ''
            self.tree.heading(key, text=title+arrow)
        self.count.set(f'{len(data):,} rows  |  Page {self.page+1} of {pages}')
        self.prev.configure(state='normal' if self.page > 0 else 'disabled')
        self.next.configure(state='normal' if self.page < pages-1 else 'disabled')
        if data.empty:
            self.empty_label.configure(text='No stocks match your search.' if query else self.empty_text)
            self.empty_label.place(relx=.5, rely=.42, anchor='center')
        else:
            self.empty_label.place_forget()


class StockPickerApp:
    def __init__(self, root):
        self.root = root
        self.history = self.result = None
        self.notes, self.controls = [], []
        self.scroll_canvases = []
        self.events = queue.Queue()
        self.busy, self.dirty, self.suppress_changes = False, False, False
        self.closed = False
        self.started = 0
        self.phase = 'Ready'
        root.title('Stock Picker -- Research workspace')
        root.geometry('1320x900')
        root.minsize(1040, 760)
        root.configure(bg=BG)
        self.style()
        self.build_header()
        body = tk.Frame(root, bg=BG)
        body.pack(fill='both', expand=True, padx=22, pady=(20, 12))
        self.build_sidebar(body)
        main = tk.Frame(body, bg=BG)
        main.pack(side='left', fill='both', expand=True, padx=(20, 0))
        self.banner = label(main, 'Start with a sample dataset, or load your own daily price history.',
                            size=10, color=MUTED, bg='#eaf0fc', padx=14, pady=12, wraplength=800, justify='left')
        self.banner.pack(fill='x', pady=(0, 14))
        main.bind('<Configure>', lambda e: self.banner.configure(wraplength=max(400, e.width-32)))
        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill='both', expand=True)
        self.build_overview()
        self.build_tables()
        self.build_audit()
        footer = tk.Frame(root, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        footer.pack(fill='x', side='bottom', before=body)
        self.status = tk.StringVar(value='Ready  |  Load a dataset to begin')
        label(footer, textvariable=self.status, size=9, color=MUTED, padx=20, pady=9).pack(side='left')
        label(footer, 'LOCAL WORKSPACE  /  No trades placed', size=9, color=MUTED, padx=20).pack(side='right')
        root.protocol('WM_DELETE_WINDOW', self.close)
        mod = 'Command' if sys.platform == 'darwin' else 'Control'
        root.bind(f'<{mod}-o>', lambda e: self.load_dialog())
        root.bind(f'<{mod}-Return>', lambda e: self.run())
        root.bind_all('<MouseWheel>', self.scroll_wheel, add='+')
        root.bind_all('<Button-4>', self.scroll_wheel, add='+')
        root.bind_all('<Button-5>', self.scroll_wheel, add='+')
        self.poll_id = root.after(100, self.poll)

    def style(self):
        global UI_FONT
        family = 'Helvetica Neue' if sys.platform == 'darwin' else ('Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans')
        families = set(font.families(self.root))
        if family not in families:
            family = next((f for f in ['Helvetica', 'helvetica', 'Arial', 'DejaVu Sans'] if f in families), 'sans-serif')
        UI_FONT = family
        font.nametofont('TkDefaultFont').configure(family=family, size=10)
        font.nametofont('TkTextFont').configure(family=family, size=10)
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('.', font=(family, 10), foreground=INK)
        style.configure('TButton', padding=(12, 9), background=WHITE, bordercolor=LINE, relief='flat')
        style.map('TButton', background=[('active', '#e9eef8'), ('disabled', '#f0f2f6')], foreground=[('disabled', '#94a0b2')])
        style.configure('Primary.TButton', background=BLUE, foreground=WHITE, bordercolor=BLUE, font=(family, 10, 'bold'))
        style.map('Primary.TButton', background=[('disabled', '#bdcae8'), ('active', '#184bc6')], foreground=[('disabled', WHITE)])
        style.configure('TEntry', padding=8, fieldbackground=WHITE, bordercolor=LINE)
        style.map('TEntry', bordercolor=[('focus', BLUE)], fieldbackground=[('disabled', '#f1f4f8')])
        style.configure('TNotebook', background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure('TNotebook.Tab', padding=(18, 12), background=BG, foreground=MUTED)
        style.map('TNotebook.Tab', background=[('selected', WHITE)], foreground=[('selected', BLUE)])
        style.configure('Treeview', rowheight=38, background=WHITE, fieldbackground=WHITE, borderwidth=0)
        style.configure('Treeview.Heading', padding=(10, 12), background='#edf2f8', foreground=MUTED, relief='flat', font=(family, 9, 'bold'))
        style.map('Treeview', background=[('selected', '#dce8ff')], foreground=[('selected', INK)])
        style.configure('Horizontal.TProgressbar', background=BLUE, troughcolor='#e7edf5', borderwidth=0)

    def build_header(self):
        header = tk.Frame(self.root, bg=NAVY)
        header.pack(fill='x')
        brand = tk.Frame(header, bg=NAVY)
        brand.pack(side='left', padx=24, pady=19)
        label(brand, 'STOCK PICKER', size=19, bold=True, color=WHITE).pack(anchor='w')
        label(brand, 'Research signals. Build a target portfolio.', size=10, color='#acbdd6').pack(anchor='w', pady=(4, 0))
        actions = tk.Frame(header, bg=NAVY)
        actions.pack(side='right', padx=24)
        self.export_btn = ttk.Button(actions, text='Export results...', style='Primary.TButton', command=self.export, state='disabled')
        self.export_btn.pack(side='right')
        ttk.Button(actions, text='Quick guide', command=self.help).pack(side='right', padx=10)

    def build_sidebar(self, parent):
        side = panel(parent, width=280)
        side.pack(side='left', fill='y')
        side.pack_propagate(False)
        run_area = tk.Frame(side, bg=WHITE, padx=16, pady=14)
        run_area.pack(side='bottom', fill='x')
        # Scrolling keeps settings reachable on smaller screens/high DPI.
        canvas = tk.Canvas(side, bg=WHITE, highlightthickness=0, width=262)
        scroll = ttk.Scrollbar(side, orient='vertical', command=canvas.yview)
        scroll.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        canvas.configure(yscrollcommand=scroll.set)
        self.scroll_canvases.append(canvas)
        form = tk.Frame(canvas, bg=WHITE, padx=18, pady=18)
        window = canvas.create_window((0, 0), window=form, anchor='nw')
        form.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
        label(form, '01  DATA SOURCE', size=9, color=MUTED, bold=True).pack(anchor='w')
        self.dataset_title = label(form, 'No dataset selected', size=12, bold=True, wraplength=210, justify='left')
        self.dataset_title.pack(anchor='w', pady=(12, 4))
        self.dataset_meta = label(form, 'CSV or TSV | daily prices & volume', size=9, color=MUTED, wraplength=210, justify='left')
        self.dataset_meta.pack(anchor='w', pady=(0, 12))
        load = ttk.Button(form, text='Choose a file...', command=self.load_dialog)
        load.pack(fill='x')
        demo = ttk.Button(form, text='Try sample data', command=self.load_demo)
        demo.pack(fill='x', pady=(8, 16))
        self.controls += [load, demo]
        ttk.Separator(form).pack(fill='x', pady=(0, 18))
        label(form, '02  MODEL & PORTFOLIO', size=9, color=MUTED, bold=True).pack(anchor='w')
        self.values = {}
        self.entries = {}
        fields = [('split', 'Test starts on', '2023-01-02', 'YYYY-MM-DD; earlier data is used for training'),
                  ('trees', 'Trees', '200', ''), ('depth', 'Max depth', '6', ''),
                  ('picks', 'Top stocks', '5', ''), ('cash', 'Cash ($)', '10000', '')]
        model_row = portfolio_row = None
        for key, title, default, hint in fields:
            if key == 'trees':
                model_row = tk.Frame(form, bg=WHITE)
                model_row.pack(fill='x', pady=(12, 0))
            if key == 'picks':
                portfolio_row = tk.Frame(form, bg=WHITE)
                portfolio_row.pack(fill='x', pady=(12, 0))
            parent = form
            if key in ('trees', 'depth', 'picks', 'cash'):
                row = model_row if key in ('trees', 'depth') else portfolio_row
                parent = tk.Frame(row, bg=WHITE)
                col = 0 if key in ('trees', 'picks') else 1
                row.columnconfigure(col, weight=1, uniform='settings')
                parent.grid(row=0, column=col, sticky='ew', padx=(0, 8) if col == 0 else (0, 0))
            label(parent, title, bold=True, size=10).pack(anchor='w', pady=(12 if key == 'split' else 0, 5))
            var = tk.StringVar(value=default)
            entry = ttk.Entry(parent, textvariable=var, width=8)
            entry.pack(fill='x')
            if hint:
                label(parent, hint, size=8, color=MUTED, wraplength=210, justify='left').pack(anchor='w', pady=(4, 0))
            self.values[key], self.entries[key] = var, entry
            self.controls.append(entry)
            var.trace_add('write', self.settings_changed)
        label(form, 'Blank depth = unlimited. More trees take longer. Cash is divided across your top picks.',
              size=9, color=MUTED, wraplength=210, justify='left').pack(anchor='w', pady=(12, 0))
        self.run_btn = ttk.Button(run_area, text='Run analysis >', style='Primary.TButton', command=self.run, state='disabled')
        self.run_btn.pack(fill='x', pady=(0, 8))
        self.progress = ttk.Progressbar(run_area, mode='indeterminate')
        self.progress.pack(fill='x')
        label(run_area, 'Past-only features | 20-session purge', size=9, color=MUTED,
              justify='left', wraplength=220).pack(anchor='w', pady=(10, 0))

    def new_tab(self, title):
        frame = tk.Frame(self.tabs, bg=WHITE, padx=22, pady=22)
        self.tabs.add(frame, text=title)
        return frame

    def build_overview(self):
        self.overview_tab = self.new_tab('Overview')
        canvas = tk.Canvas(self.overview_tab, bg=WHITE, highlightthickness=0)
        scroll = ttk.Scrollbar(self.overview_tab, orient='vertical', command=canvas.yview)
        scroll.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        canvas.configure(yscrollcommand=scroll.set)
        self.scroll_canvases.append(canvas)
        self.overview = tk.Frame(canvas, bg=WHITE)
        item = canvas.create_window((0, 0), anchor='nw', window=self.overview)
        self.overview.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))
        label(self.overview, 'Your research, at a glance', size=19, bold=True).pack(anchor='w')
        self.subtitle = label(self.overview, 'Run an analysis to compare the model with a simple baseline.', color=MUTED, wraplength=800, justify='left')
        self.subtitle.pack(anchor='w', pady=(5, 22))
        cards = tk.Frame(self.overview, bg=WHITE)
        cards.pack(fill='x')
        self.metrics = {}
        for i, (key, title, hint) in enumerate([
            ('test', 'TEST ACCURACY', 'Performance on newer dates'),
            ('baseline', 'BASELINE', 'Training-selected constant class'),
            ('train', 'TRAIN ACCURACY', 'Performance on older dates'),
            ('gap', 'TRAIN - TEST', 'Accuracy gap in percentage points')]):
            card = panel(cards, padx=12, pady=14)
            card.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 8, 0))
            cards.columnconfigure(i, weight=1, uniform='cards')
            label(card, title, size=8, color=MUTED, bold=True).pack(anchor='w')
            number = label(card, '--', size=24, bold=True, color=BLUE)
            number.pack(anchor='w', pady=(10, 6))
            hint_label = label(card, hint, size=8, color=MUTED, wraplength=105, justify='left')
            hint_label.pack(anchor='w')
            self.metrics[key] = number
        self.verdict = label(self.overview, 'Results will appear here after training.', size=11,
                             bg='#edf2f8', color=MUTED, padx=16, pady=15, wraplength=760, justify='left')
        self.verdict.pack(fill='x', pady=(18, 18))
        label(self.overview, 'ACCURACY COMPARISON', size=9, bold=True, color=MUTED).pack(anchor='w')
        self.chart = tk.Canvas(self.overview, bg=WHITE, height=128, highlightthickness=0)
        self.chart.pack(fill='x', pady=(8, 16))
        self.chart.bind('<Configure>', lambda e: self.draw_chart())
        self.ranges = label(self.overview, 'Training period  --\nTest period  --', size=10, color=MUTED, justify='left')
        self.ranges.pack(anchor='w')
        self.overview.bind('<Configure>', self.resize_overview, add='+')

    def resize_overview(self, event):
        width = max(400, event.width-50)
        self.verdict.configure(wraplength=width-32)
        self.subtitle.configure(wraplength=width)

    def build_tables(self):
        date = lambda v: str(v)[:10]
        rank_tab = self.new_tab('Stock ranking')
        label(rank_tab, 'The strongest signals', size=19, bold=True).pack(anchor='w')
        self.rank_note = label(rank_tab, 'Ranked by predicted probability of going up over 20 sessions.', color=MUTED, wraplength=780, justify='left')
        self.rank_note.pack(anchor='w', pady=(6, 18))
        self.rank_table = DataTable(rank_tab, [('rank', 'Rank', 65, lambda v: str(int(v))),
            ('ticker', 'Stock', 100, str), ('probability_up', 'Up probability', 145, lambda v: f'{v:.1%}'),
            ('price', 'Price / share', 125, money), ('date', 'Ranking date', 120, date),
            ('selected', 'Allocation', 135, str)], 'Run an analysis to see ranked stocks.')
        self.rank_table.pack(fill='both', expand=True)
        portfolio_tab = self.new_tab('Goal portfolio')
        label(portfolio_tab, 'Your target holdings', size=19, bold=True).pack(anchor='w')
        label(portfolio_tab, 'Equal dollar caps | whole shares | unused cash retained', color=MUTED).pack(anchor='w', pady=(6, 16))
        self.budget = label(portfolio_tab, 'Budget  --     Invested  --     Cash remaining  --', bg='#eaf5f3',
                            color=TEAL, size=12, bold=True, padx=14, pady=16, wraplength=780, justify='left')
        self.budget.pack(fill='x', pady=(0, 16))
        self.portfolio_table = DataTable(portfolio_tab, [('ticker', 'Stock', 130, str),
            ('shares', 'Whole shares', 130, lambda v: f'{int(v):,}'),
            ('price', 'Price / share', 150, money), ('dollar_amount', 'Position value', 170, money)],
            'Run an analysis to build your target portfolio.')
        self.portfolio_table.pack(fill='both', expand=True)
        label(portfolio_tab, 'Historical closing quotes; no fees or slippage. Display rounded to cents; exports preserve exact amounts.',
              size=9, color=MUTED, wraplength=780, justify='left').pack(anchor='w', pady=(14, 0), side='bottom', before=self.portfolio_table)
        feature_tab = self.new_tab('Feature explorer')
        label(feature_tab, 'Inspect the data behind the model', size=19, bold=True).pack(anchor='w')
        label(feature_tab, 'Search by ticker and page through every row. Missing values are shown as --.',
              color=MUTED).pack(anchor='w', pady=(6, 18))
        columns = [('date', 'Date', 105, date), ('ticker', 'Stock', 85, str),
                   ('partition', 'Partition', 155, str), ('feature_asof', 'Features through', 130, date),
                   ('label_end', 'Label ends', 110, date), ('label', 'Up label', 85, lambda v: str(int(v)))]
        columns += [(f, title, 125, lambda v: f'{v:.5f}') for f, title in zip(FEATURES,
                    ['Return 5d', 'Return 20d', 'Price / MA50', 'MA20 / MA50', 'Volume ratio', 'Volatility 20d'])]
        self.feature_table = DataTable(feature_tab, columns, 'Features and labels will appear after analysis.', page_size=100)
        self.feature_table.pack(fill='both', expand=True)

    def build_audit(self):
        tab = self.new_tab('Run report')
        top = tk.Frame(tab, bg=WHITE)
        top.pack(fill='x', pady=(0, 14))
        label(top, 'Complete run report', size=19, bold=True).pack(side='left')
        self.copy_btn = ttk.Button(top, text='Copy report', command=self.copy_report, state='disabled')
        self.copy_btn.pack(side='right')
        self.report = ScrolledText(tab, bg='#f7f9fc', fg=INK, font=('TkFixedFont', 10),
                                   wrap='word', relief='flat', padx=16, pady=16)
        self.report.pack(fill='both', expand=True)
        self.set_report('No completed run yet.\n\nLoad a file or try the sample data, then select Run analysis.\n\n'
                        'This report includes all settings, baseline comparisons, data warnings and cash totals.')

    def set_report(self, text):
        self.report.configure(state='normal')
        self.report.delete('1.0', 'end')
        self.report.insert('1.0', text)
        self.report.configure(state='disabled')

    def settings_changed(self, *_):
        if self.suppress_changes or not self.result:
            return
        self.dirty = True
        self.export_btn.configure(state='disabled')
        self.notice('Settings changed. Run analysis again to update the results and enable export.', 'warning')

    def notice(self, text, kind='info'):
        colors = {'info': ('#eaf0fc', '#254b86'), 'success': ('#eaf5f3', TEAL),
                  'warning': ('#fff4e2', AMBER), 'error': ('#fceceb', '#a43232')}
        bg, fg = colors[kind]
        self.banner.configure(text=text, bg=bg, fg=fg)

    def load_dialog(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(title='Choose daily price history', filetypes=[('History files', '*.csv *.tsv *.txt'), ('All files', '*')])
        if path:
            self.load_path(path)

    def load_demo(self):
        if not self.busy:
            self.load_path(Path(__file__).with_name('demo_history.csv'), demo=True)

    def load_path(self, path, demo=False):
        if self.busy:
            return
        self.start_job('Loading daily price history', lambda: ('loaded', (str(path), *load_history(path), demo)))

    def read_config(self):
        v = {k: val.get().strip() for k, val in self.values.items()}
        for key, name in [('trees', 'Number of trees'), ('depth', 'Maximum depth'), ('picks', 'Stocks to include')]:
            if key == 'depth' and not v[key]:
                continue
            try:
                int(v[key])
            except ValueError as exc:
                self.entries[key].focus_set()
                raise ValueError(f'{name} must be a whole number.') from exc
        config = Config(v['split'], int(v['trees']), int(v['depth']) if v['depth'] else None, int(v['picks']), v['cash'])
        config.validate()
        return config

    def run(self):
        if self.busy or self.history is None:
            return
        try:
            config = self.read_config()
        except ValueError as exc:
            self.notice(str(exc), 'error')
            return
        self.start_job('Building past-only features', lambda: ('result', run_pipeline(
            self.history, config, self.notes.copy(), lambda msg: self.events.put(('progress', msg)))))

    def start_job(self, phase, task):
        self.busy = True
        self.started = time.monotonic()
        self.phase = phase
        for widget in self.controls + [self.run_btn, self.export_btn]:
            widget.configure(state='disabled')
        self.run_btn.configure(text='Working...')
        self.progress.start(12)
        self.notice(phase + '... You can continue browsing the workspace.')
        def worker():
            try:
                self.events.put(task())
            except Exception as exc:
                traceback.print_exc()
                self.events.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def finish_job(self):
        self.busy = False
        self.progress.stop()
        self.progress['value'] = 0
        for widget in self.controls:
            widget.configure(state='normal')
        self.run_btn.configure(text='Run analysis >', state='normal' if self.history is not None else 'disabled')
        self.export_btn.configure(state='normal' if self.result is not None and not self.dirty else 'disabled')

    def clear_results(self):
        self.result = None
        self.dirty = False
        self.export_btn.configure(state='disabled')
        self.copy_btn.configure(state='disabled')
        for number in self.metrics.values():
            number.configure(text='--')
        for table in [self.rank_table, self.portfolio_table, self.feature_table]:
            table.set_data(pd.DataFrame(columns=[c[0] for c in table.spec]))
        self.budget.configure(text='Budget  --     Invested  --     Cash remaining  --')
        self.verdict.configure(text='Dataset ready. Run analysis to evaluate the model.', bg='#edf2f8', fg=MUTED)
        self.ranges.configure(text='Training period  --\nTest period  --')
        self.subtitle.configure(text='Choose your settings and run an analysis.')
        self.rank_note.configure(text='Ranked by predicted probability of going up over 20 sessions.')
        self.draw_chart()

    def display_result(self, result):
        self.result, self.dirty = result, False
        scores, baseline = result['scores'], result['baseline']
        for key, value in [('test', f'{scores["test"]:.1%}'), ('baseline', f'{baseline["test"]:.1%}'),
                           ('train', f'{scores["train"]:.1%}'), ('gap', f'{scores["gap"]*100:+.1f} pp')]:
            self.metrics[key].configure(text=value)
        config = result['config']
        self.subtitle.configure(text=f'{Path(self.path).name}  |  {config.trees} trees  |  Depth {config.depth or "unlimited"}  |  '
                                f'Top {config.picks}  |  Ranking date {result["test"].date.max().date()}')
        improvement = scores['improvement']
        self.verdict.configure(text=scores['interpretation'], fg=TEAL if improvement > .02 else AMBER,
                               bg='#eaf5f3' if improvement > .02 else '#fff4e2')
        train, test = result['train'], result['test']
        self.ranges.configure(text=f'TRAIN  {train.date.min().date()} -- {train.date.max().date()}  |  {len(train):,} rows\n'
                              f'TEST    {test.date.min().date()} -- {test.date.max().date()}  |  {len(test):,} rows\n'
                              f'PURGE  {result["purge"]["purged_valid_rows"]:,} eligible rows removed at boundary')
        ranking = result['ranking'].copy()
        ranking.insert(0, 'rank', range(1, len(ranking)+1))
        selected = set(ranking.head(config.picks).ticker)
        held = set(result['portfolio'].ticker)
        ranking['selected'] = ranking.ticker.map(lambda t: 'In portfolio' if t in held else ('Cash retained' if t in selected else '--'))
        self.rank_table.set_data(ranking)
        self.rank_note.configure(text=f'{len(ranking)} stocks on {test.date.max().date()} | Probability scores are uncalibrated. '
                                 'Sorting this table does not change the portfolio.')
        budget = result['budget']
        self.budget.configure(text=f'Budget  {money(budget["cash"])}     Invested  {money(budget["spent"])}\n'
                              f'Cash remaining  {money(budget["leftover"])}')
        self.portfolio_table.empty_text = 'No whole shares could be purchased.\nYour budget remains in cash; see the Run report for details.'
        holdings = result['portfolio'].copy()
        # Numeric display/sort only: exact Decimal-based exported strings remain untouched.
        for key in ['price', 'dollar_amount']:
            holdings[key] = pd.to_numeric(holdings[key])
        self.portfolio_table.set_data(holdings)
        features = result['table'].copy()
        features['partition'] = 'Excluded / unlabeled'
        features.loc[train.index, 'partition'] = 'Train'
        features.loc[test.index, 'partition'] = 'Test'
        self.feature_table.set_data(features)
        self.set_report(result['report'])
        self.copy_btn.configure(state='normal')
        self.export_btn.configure(state='normal')
        self.tabs.select(self.overview_tab)
        self.draw_chart()
        notes = len(result['notes']) + len(budget['notes'])
        demo = ' Sample data is synthetic; these results do not demonstrate real-market performance.' if self.demo else ''
        self.notice(f'Analysis complete.{demo}' + (f' {notes} data/allocation notices in Run report.' if notes else ''), 'success')

    def draw_chart(self):
        self.chart.delete('all')
        if not self.result:
            self.chart.create_text(8, 35, anchor='w', fill=MUTED, text='Baseline and model comparisons will appear here.', font=(UI_FONT, 10))
            return
        s, b = self.result['scores'], self.result['baseline']
        rows = [('Train: forest / baseline', s['train'], b['train']),
                ('Test: forest / baseline', s['test'], b['test']),
                ('Test majority benchmark', b['test_majority'], None)]
        width = max(100, self.chart.winfo_width()-330)
        for i, (title, score, baseline) in enumerate(rows):
            y = 12 + i*39
            self.chart.create_text(0, y+8, text=title, fill=MUTED, anchor='w', font=(UI_FONT, 9))
            self.chart.create_rectangle(195, y, 195+width, y+16, fill='#eef2f7', outline='')
            self.chart.create_rectangle(195, y, 195+score*width, y+16, fill=BLUE if i < 2 else '#8c9bb1', outline='')
            if baseline is not None:
                x = 195+baseline*width
                self.chart.create_line(x, y-3, x, y+19, fill=NAVY, width=2)
            text = f'{score:.1%}' + (f' / {baseline:.1%}' if baseline is not None else '')
            self.chart.create_text(205+width, y+8, text=text, fill=INK, anchor='w', font=(UI_FONT, 9, 'bold'))

    def export(self):
        if self.busy or self.result is None or self.dirty:
            return
        folder = filedialog.askdirectory(title='Export portfolio, ranking, features and run report')
        if not folder:
            return
        names = ['goal_portfolio.csv', 'ranking.csv', 'features_and_labels.csv', 'evaluation.txt']
        if any((Path(folder)/name).exists() for name in names):
            if not messagebox.askyesno('Replace previous results?', 'This folder already contains exported results. Replace the four named result files?'):
                return
        result = self.result
        def task():
            export_results(result, folder)
            return ('exported', folder)
        self.start_job('Exporting results', task)

    def copy_report(self):
        if self.result:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.result['report'])
            self.status.set('Run report copied to clipboard')

    def help(self):
        window = tk.Toplevel(self.root)
        window.title('Stock Picker | Quick guide')
        window.geometry('650x580')
        window.configure(bg=WHITE)
        label(window, 'From history to a goal portfolio', size=20, bold=True, padx=24, pady=24).pack(anchor='w')
        text = ScrolledText(window, wrap='word', relief='flat', bg=WHITE, fg=INK, padx=24, pady=10, font=(UI_FONT, 11))
        text.pack(fill='both', expand=True)
        text.insert('1.0', '1. Choose your data\nLoad a CSV/TSV with date, ticker, price and volume columns, or click Try sample data.\n\n'
                    '2. Set the experiment\nTest starts on separates older training dates from newer test dates. '
                    'Try 200 trees, depth 6, 5 stocks and $10,000.\n\n'
                    '3. Run and compare\nTest accuracy matters more than training accuracy. Compare with the constant-class baseline '
                    'and the hindsight test-majority benchmark. A large train-test gap can indicate overfitting.\n\n'
                    '4. Review and export\nInspect stock rankings and whole-share allocations. Export writes a portfolio CSV, ranking CSV, '
                    'full feature table and evaluation report. Cash that cannot buy whole shares stays unallocated.\n\n'
                    'Keep the evaluation honest\nFeatures use only earlier observations. The 20-session purge keeps training labels '
                    'out of the test period. Repeatedly tuning on the test set weakens the evidence. Synthetic sample '
                    'performance is not real-market evidence.\n\n'
                    'Keyboard shortcuts\nCtrl+O (Command+O on Mac): open history\nCtrl+Enter (Command+Return on Mac): run analysis\n\n'
                    'See README.md for input formats, screenshots, assumptions and Assignment 1 integration.')
        text.configure(state='disabled')
        ttk.Button(window, text='Got it', command=window.destroy).pack(anchor='e', padx=24, pady=18)

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'progress':
                    self.phase = 'Training random forest' if 'Training forest' in value else 'Building past-only features'
                    continue
                self.finish_job()
                if kind == 'loaded':
                    self.path, self.history, self.notes, self.demo = value
                    self.clear_results()
                    h = self.history
                    self.dataset_title.configure(text=Path(self.path).name)
                    self.dataset_meta.configure(text=f'{h.ticker.nunique()} stocks  |  {len(h):,} rows\n'
                                                f'{h.date.min().date()} -- {h.date.max().date()}' + ('\nSYNTHETIC SAMPLE' if self.demo else ''))
                    dates = sorted(h.date.unique())
                    self.suppress_changes = True
                    self.values['split'].set('2023-01-02' if self.demo else str(dates[int(.8*(len(dates)-1))])[:10])
                    self.suppress_changes = False
                    self.run_btn.configure(state='normal')
                    self.set_report('Dataset loaded.\n\n' + ('\n'.join(self.notes) or 'No loader warnings.') + '\n\nRun analysis to generate the evaluation report.')
                    self.notice('Sample data loaded. Select Run analysis to try the full workflow.' if self.demo else 'Data loaded. Review the split date, then run analysis.', 'success')
                    self.status.set('Dataset ready')
                elif kind == 'result':
                    self.display_result(value)
                    self.status.set(f'Completed in {time.monotonic()-self.started:.1f}s  |  Results ready to export')
                elif kind == 'exported':
                    self.notice(f'Export complete -- four files saved to {value}', 'success')
                    self.status.set('Export complete')
                elif kind == 'error':
                    self.notice(value + (' Previous results remain visible.' if self.result else ''), 'error')
                    self.status.set('Action could not be completed. Review the message above.')
        except queue.Empty:
            pass
        if self.busy:
            self.status.set(f'{self.phase}...  {int(time.monotonic()-self.started)}s elapsed')
        self.poll_id = self.root.after(100, self.poll)

    def scroll_wheel(self, event):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        ancestors = []
        while widget is not None:
            ancestors.append(widget)
            widget = getattr(widget, 'master', None)
        for canvas in self.scroll_canvases:
            if canvas in ancestors:
                number = getattr(event, 'num', None)
                delta = getattr(event, 'delta', 0)
                units = -1 if number == 4 or delta > 0 else 1
                canvas.yview_scroll(units * 3, 'units')
                return 'break'
        return None

    def close(self):
        if self.busy and not messagebox.askyesno('Analysis in progress', 'Close the application and stop the current operation?'):
            return
        self.closed = True
        self.root.after_cancel(self.poll_id)
        self.root.destroy()


def launch():
    root = tk.Tk()
    StockPickerApp(root)
    root.mainloop()
