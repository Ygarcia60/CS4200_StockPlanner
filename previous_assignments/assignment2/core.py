"""Leakage-safe stock classification. Dates mean observed trading sessions per ticker.
Input prices must be comparable, positive, USD per whole share, and usable as
execution quotes. No fees/slippage. Supply point-in-time data; retrospective
adjustments and survivorship in the source cannot be repaired by this program.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURES = ['return_5', 'return_20', 'price_ma50', 'ma20_ma50',
            'volume_ratio20', 'volatility20']
SEED = 42
HORIZON = 20


@dataclass(frozen=True)
class Config:
    split: str
    trees: int = 200
    depth: int | None = 6
    picks: int = 5
    cash: str = '10000'

    def validate(self):
        if not 1 <= self.trees <= 5000:
            raise ValueError('Trees must be between 1 and 5000.')
        if self.depth is not None and not 1 <= self.depth <= 100:
            raise ValueError('Depth must be 1–100, or blank for unlimited.')
        if self.picks < 1:
            raise ValueError('Number of picks must be at least 1.')
        parse_cash(self.cash)
        try:
            date = pd.Timestamp(self.split)
            if pd.isna(date) or date.tz is not None or date != date.normalize():
                raise ValueError()
        except Exception as exc:
            raise ValueError('Split must be a date such as 2023-01-02.') from exc


def parse_cash(value):
    try:
        cash = Decimal(str(value).replace(',', '').replace('$', '').strip())
        if not cash.is_finite() or cash < 0 or cash > Decimal('1e15'):
            raise ValueError()
        return cash.quantize(Decimal('.01'), rounding=ROUND_FLOOR)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('Cash must be a finite, nonnegative dollar amount up to 1e15.') from exc


def load_history(path):
    """Read CSV/TSV/semicolon long data, or Date,AAPL_Close,AAPL_Volume,... .
    Aliases are case/space insensitive. Single-stock files without a ticker use
    the filename stem. Reject ambiguous duplicates; retain missing numeric rows
    so rolling windows and 20-observation horizons never silently compress.
    """
    try:
        raw = pd.read_csv(path, sep=None, engine='python', encoding='utf-8-sig')
    except Exception as exc:
        raise ValueError(f'Cannot read CSV/TSV: {exc}') from exc
    if raw.empty:
        raise ValueError('The input file is empty.')
    key = lambda x: re.sub(r'[^a-z0-9]', '', str(x).lower())
    names = {key(c): c for c in raw.columns}
    if len(names) != len(raw.columns):
        raise ValueError('Column names are duplicated after normalization.')
    def column(aliases):
        return next((names[a] for a in aliases if a in names), None)
    dc = column(['date', 'datetime', 'timestamp', 'tradingdate'])
    pc = column(['price', 'close', 'closingprice', 'adjclose', 'adjustedclose'])
    vc = column(['volume', 'vol', 'tradingvolume'])
    tc = column(['ticker', 'symbol', 'stock', 'stockticker'])
    notes = []
    if dc is None:
        raise ValueError('Missing Date column. Expected date,ticker,price,volume.')
    if pc is not None and vc is not None:
        data = pd.DataFrame({'date': raw[dc], 'price': raw[pc], 'volume': raw[vc]})
        data['ticker'] = raw[tc] if tc else Path(path).stem.upper()
        if not tc:
            notes.append('No ticker column: using the filename as a single ticker.')
        if key(pc) in ('adjclose', 'adjustedclose'):
            notes.append('Adjusted close supplied: portfolio dollars use this price basis; '
                         'replace with actual comparable execution quotes for real holdings.')
    else:
        # Explicit wide pairs only; no guessing a bare ticker column is a volume.
        pairs = {}
        for c in raw.columns:
            m = re.match(r'^(.+?)[_ .-](price|close|volume|vol)$', str(c), re.I)
            if m:
                ticker, field = m.groups()
                field = 'volume' if field.lower() in ('volume', 'vol') else 'price'
                group = pairs.setdefault(ticker.upper(), {})
                if field in group:
                    raise ValueError(f'Ambiguous wide {field} columns for {ticker}.')
                group[field] = c
        if not pairs or any(set(p) != {'price', 'volume'} for p in pairs.values()):
            raise ValueError('Expected date,ticker,price,volume (Close/Symbol aliases accepted), '
                             'or Date,AAPL_Close,AAPL_Volume,MSFT_Close,MSFT_Volume.')
        data = pd.concat([pd.DataFrame({'date': raw[dc], 'ticker': t,
                           'price': raw[p['price']], 'volume': raw[p['volume']]})
                          for t, p in pairs.items()], ignore_index=True)
    parsed = pd.to_datetime(data.date.astype(str), errors='coerce', format='mixed')
    try:
        if parsed.dt.tz is not None:
            raise ValueError('Use timezone-free daily dates.')
        data['date'] = parsed.dt.normalize()
    except AttributeError as exc:
        raise ValueError('Use timezone-free daily dates, preferably YYYY-MM-DD.') from exc
    data['ticker'] = data.ticker.astype('string').str.strip().str.upper()
    if data.date.isna().any() or data.ticker.isna().any() or data.ticker.eq('').any():
        raise ValueError('Missing/invalid date or ticker. Correct these rows before loading.')
    for c in ['price', 'volume']:
        data[c] = pd.to_numeric(data[c].astype(str).str.replace(',', '', regex=False)
                                .str.replace('$', '', regex=False), errors='coerce')
        bad = ~np.isfinite(data[c]) | (data[c] <= 0 if c == 'price' else data[c] < 0)
        if bad.any():
            notes.append(f'{bad.sum()} missing/invalid {c} cells retained as missing; no imputation.')
            data.loc[bad, c] = np.nan
    before = len(data)
    data = data.drop_duplicates()
    if before != len(data):
        notes.append(f'Removed {before-len(data)} identical duplicate rows.')
    if data.duplicated(['date', 'ticker']).any():
        raise ValueError('Conflicting duplicate date/ticker rows. Supply one daily record per stock.')
    data = data.sort_values(['date', 'ticker']).reset_index(drop=True)
    if not data.price.notna().any():
        raise ValueError('No valid positive prices found.')
    return data, notes


def build_features(history):
    """At row t ALL predictors use observations <= t-1. Labels alone use t+20.
    No filling, scaling on all data, or label-derived predictor is permitted.
    """
    groups = []
    for _, stock in history.groupby('ticker', sort=True):
        g = stock.sort_values('date').copy()
        p, v = g.price, g.volume
        past = p.shift(1)
        ma20 = past.rolling(20, min_periods=20).mean()
        ma50 = past.rolling(50, min_periods=50).mean()
        g['feature_asof'] = g.date.shift(1)
        g['return_5'] = past / p.shift(6) - 1
        g['return_20'] = past / p.shift(21) - 1
        g['price_ma50'] = past / ma50
        g['ma20_ma50'] = ma20 / ma50
        g['volume_ratio20'] = v.shift(1) / v.shift(1).rolling(20, min_periods=20).mean()
        g['volatility20'] = p.pct_change(fill_method=None).shift(1).rolling(20, min_periods=20).std()
        future = p.shift(-HORIZON)
        g['label_end'] = g.date.shift(-HORIZON)
        g['label'] = (future > p).astype(float).where(future.notna() & p.notna())
        # Missing terminal labels MUST remain NaN, never silently become class 0.
        groups.append(g)
    if not groups:
        raise ValueError('No stock rows available.')
    table = pd.concat(groups).sort_values(['date', 'ticker']).reset_index(drop=True)
    table[FEATURES] = table[FEATURES].replace([np.inf, -np.inf], np.nan)
    return table


def split_by_date(table, split):
    boundary = pd.Timestamp(split)
    # Purge last 20 unique observed market dates BEFORE split, not 20 panel rows.
    dates = sorted(table.loc[table.date < boundary, 'date'].unique())
    if len(dates) <= HORIZON:
        raise ValueError('Split leaves fewer than 21 pre-test dates; choose a later split.')
    purge_start = pd.Timestamp(dates[-HORIZON])
    valid = table[FEATURES].notna().all(axis=1) & table.label.notna()
    candidate = table.loc[valid & (table.date < boundary)]
    # Additional end-date check protects sparse/nonaligned ticker calendars.
    train = candidate.loc[(candidate.date < purge_start) & (candidate.label_end < boundary)].copy()
    test = table.loc[valid & (table.date >= boundary)].copy()
    if train.date.nunique() < 60 or len(train) < 100:
        raise ValueError('Too little training data after warm-up/purge: need 60 dates and 100 rows. '
                         'Use more history or a later split.')
    if test.date.nunique() < 20:
        raise ValueError('Need at least 20 labeled test dates (plus 20 later observations for labels). '
                         'Choose an earlier split or load more history.')
    assert train.label_end.max() < boundary
    assert train.date.max() < test.date.min()
    assert (train.feature_asof < train.date).all()
    return train, test, {'purge_start': str(purge_start.date()),
                         'purged_valid_rows': len(candidate) - len(train)}


def compute_baseline(train, test):
    # Class selection uses training labels ONLY, before fitting the forest.
    majority = int(train.label.mean() >= .5)  # ties explicitly choose UP
    return {'class': majority,
            'train': float((train.label == majority).mean()),
            'test': float((test.label == majority).mean()),
            # Retrospective comparator is disclosed, never used in model fitting.
            'test_majority': float(max(test.label.mean(), 1-test.label.mean()))}


def train_forest(train, config):
    model = RandomForestClassifier(n_estimators=config.trees, max_depth=config.depth,
                                   min_samples_leaf=5, random_state=SEED, n_jobs=-1)
    model.fit(train[FEATURES], train.label.astype(int))
    return model


def evaluate(model, train, test, baseline):
    train_acc = float(accuracy_score(train.label, model.predict(train[FEATURES])))
    test_acc = float(accuracy_score(test.label, model.predict(test[FEATURES])))
    improvement = test_acc - baseline['test_majority']
    if improvement <= 0:
        verdict = 'No demonstrated advantage: test accuracy does not beat the test majority benchmark.'
    elif improvement <= .02 + 1e-12:
        verdict = 'Barely above baseline (at most 2 percentage points): almost no evidence of learning.'
    else:
        verdict = 'Beats the baseline on this holdout; overlapping labels prevent a claim of statistical significance.'
    return {'train': train_acc, 'test': test_acc, 'gap': train_acc-test_acc,
            'improvement': improvement, 'interpretation': verdict}


def rank_stocks(model, table, test):
    # Historical final LABELED test date; rank all feature-valid stocks on that
    # date, even if their own label is missing. No filtering on realized returns.
    final = test.date.max()
    ranked = table.loc[(table.date == final) & table[FEATURES].notna().all(axis=1)].copy()
    probs = model.predict_proba(ranked[FEATURES])
    indices = np.flatnonzero(model.classes_ == 1)
    ranked['probability_up'] = probs[:, indices[0]] if len(indices) else 0.0
    # Single-class forests work: if only UP, its sole column correctly equals 1.
    ranked = ranked.sort_values(['probability_up', 'ticker'], ascending=[False, True])
    return ranked[['date', 'ticker', 'probability_up', 'price', 'feature_asof']].reset_index(drop=True)


def build_portfolio(ranking, picks, cash):
    """Equal dollar caps across top N; floor to whole shares, no redistribution.
    Reserve unused caps as cash. Execution assumption: quoted close on ranking
    date, zero fees/slippage. Today's quote NEVER enters prediction features.
    Missing quotes are skipped (no replacement by lower-ranked candidates).
    CSV contract for Assignment 1 adaptation: ticker,shares,price,dollar_amount.
    Only positive holdings exported. Decimal arithmetic enforces cash constraint.
    """
    cash = parse_cash(cash)
    if picks < 1:
        raise ValueError('Picks must be positive.')
    selected = ranking.head(picks)
    budget = cash / max(len(selected), 1)
    rows, notes = [], []
    spent = Decimal('0')
    for row in selected.itertuples():
        if pd.isna(row.price) or not np.isfinite(row.price) or row.price <= 0:
            notes.append(f'{row.ticker}: no valid execution quote; cap held as cash.')
            continue
        price = Decimal(str(row.price))
        shares = int((budget / price).to_integral_value(rounding=ROUND_FLOOR))
        if shares == 0:
            notes.append(f'{row.ticker}: equal-dollar cap cannot buy one share; cap held as cash.')
            continue
        amount = price * shares
        spent += amount
        rows.append({'ticker': row.ticker, 'shares': shares,
                     'price': str(price), 'dollar_amount': str(amount)})
    assert spent <= cash
    result = pd.DataFrame(rows, columns=['ticker', 'shares', 'price', 'dollar_amount'])
    return result, {'cash': str(cash), 'spent': str(spent), 'leftover': str(cash-spent),
                    'cap_per_pick': str(budget), 'notes': notes}


def run_pipeline(history, config, notes=None, progress=lambda text: None):
    config.validate()
    progress('Building strictly past-only features…')
    table = build_features(history)
    train, test, purge = split_by_date(table, config.split)
    baseline = compute_baseline(train, test)
    progress(f'Baseline fixed before training: class {baseline["class"]}; '
             f'test accuracy {baseline["test"]:.1%}. Training forest…')
    model = train_forest(train, config)
    scores = evaluate(model, train, test, baseline)
    ranking = rank_stocks(model, table, test)
    portfolio, budget = build_portfolio(ranking, config.picks, config.cash)
    result = dict(table=table, train=train, test=test, baseline=baseline, scores=scores,
                  ranking=ranking, portfolio=portfolio, budget=budget, config=config,
                  purge=purge, notes=list(notes or []))
    skipped = sorted(set(history.ticker) - set(table.loc[table[FEATURES].notna().all(axis=1), 'ticker']))
    if skipped:
        result['notes'].append('No complete feature windows for: ' + ', '.join(skipped))
    if train.label.nunique() == 1:
        result['notes'].append('Training has only one class: forest cannot learn class discrimination.')
    result['report'] = make_report(history, result)
    return result


def make_report(history, r):
    b, s, c = r['baseline'], r['scores'], r['config']
    lines = ['THE STOCK PICKER — HOLDOUT EVALUATION',
             f'Input: {history.ticker.nunique()} stocks | {len(history):,} rows | '
             f'{history.date.min().date()} to {history.date.max().date()}',
             f'Split: {c.split} | trees={c.trees} | depth={c.depth} | picks={c.picks} | seed={SEED} | min leaf=5',
             'Six predictors use only observations strictly BEFORE each row date.',
             'Label: price[t+20] > price[t]; 20 observed sessions per ticker; ties = DOWN.',
             f'Purge starts {r["purge"]["purge_start"]}; removed {r["purge"]["purged_valid_rows"]:,} eligible rows.',
             'All retained training label end dates precede the requested test boundary.']
    for name in ['train', 'test']:
        f = r[name]
        lines.append(f'{name.title()}: {f.date.min().date()} to {f.date.max().date()} | '
                     f'{len(f):,} rows, {f.date.nunique()} dates | UP {f.label.mean():.1%}')
    lines += [f'Baseline class chosen on TRAIN ONLY: {"UP" if b["class"] else "DOWN"}',
              f'TRAIN forest {s["train"]:.2%} | fixed majority baseline {b["train"]:.2%}',
              f'TEST  forest {s["test"]:.2%} | fixed majority baseline {b["test"]:.2%}',
              f'TEST hindsight majority benchmark {b["test_majority"]:.2%} (diagnostic, not fitted)',
              f'Train minus test gap: {100*s["gap"]:+.2f} percentage points.',
              f'Test minus hindsight majority: {100*s["improvement"]:+.2f} percentage points.',
              s['interpretation'],
              f'Ranking date: {r["test"].date.max().date()} (final labeled test date, not latest input date).',
              f'Ranking includes {len(r["ranking"])} feature-valid stocks; probabilities are uncalibrated scores.',
              'Portfolio: equal-dollar caps on top N, whole shares, unused caps retained as cash.',
              'Valuation: ranking-date close; assumes execution at that quote, no fees/slippage.',
              f'Cash ${r["budget"]["cash"]} | spent ${r["budget"]["spent"]} | leftover ${r["budget"]["leftover"]}',
              'Repeated tuning on this test set invalidates its status as an untouched holdout.',
              'Synthetic demo performance is not evidence about real stock prediction.']
    lines += ['NOTE: ' + n for n in r['notes'] + r['budget']['notes']]
    return '\n'.join(lines)


def export_results(result, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result['portfolio'].to_csv(folder / 'goal_portfolio.csv', index=False)
    result['ranking'].to_csv(folder / 'ranking.csv', index=False)
    table = result['table'].copy()
    table['partition'] = 'excluded_or_unlabeled'
    table.loc[result['train'].index, 'partition'] = 'train'
    table.loc[result['test'].index, 'partition'] = 'test'
    table.to_csv(folder / 'features_and_labels.csv', index=False)
    (folder / 'evaluation.txt').write_text(result['report'] + '\n', encoding='utf-8')
