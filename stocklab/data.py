"""File boundaries: daily price CSV; dated headline CSV; optional holdings CSV."""
from pathlib import Path
import re
import numpy as np
import pandas as pd


def read_csv(path):
    try:
        return pd.read_csv(path, sep=None, engine='python', encoding='utf-8-sig')
    except Exception as exc:
        raise ValueError(f'Cannot read {Path(path).name}: {exc}') from exc


def canonical(frame, aliases):
    normalized = {re.sub(r'[^a-z0-9]', '', str(c).lower()): c for c in frame}
    rename = {}
    for target, choices in aliases.items():
        source = next((normalized[x] for x in choices if x in normalized), None)
        if source is None:
            raise ValueError(f'Missing {target} column. Expected: {", ".join(aliases)}')
        rename[source] = target
    return frame.rename(columns=rename)[list(aliases)].copy()


def load_prices(path):
    f = canonical(read_csv(path), {'date':['date','datetime','timestamp'],
        'ticker':['ticker','symbol','stock'], 'price':['price','close','adjclose'], 'volume':['volume','vol']})
    if f.empty:
        raise ValueError('Price history is empty.')
    f['date'] = pd.to_datetime(f.date, errors='coerce', format='mixed', utc=True).dt.tz_convert(None).dt.normalize()
    f['ticker'] = f.ticker.astype('string').str.strip().str.upper()
    if f.date.isna().any() or f.ticker.isna().any() or f.ticker.eq('').any():
        raise ValueError('Missing or invalid date/ticker in prices.')
    warnings = []
    for col in ['price','volume']:
        f[col] = pd.to_numeric(f[col].astype(str).str.replace(',', '', regex=False), errors='coerce')
        bad = ~np.isfinite(f[col]) | (f[col] <= 0 if col == 'price' else f[col] < 0)
        if bad.any():
            warnings.append(f'{int(bad.sum())} invalid {col} cells kept as missing; no imputation.')
            f.loc[bad,col] = np.nan
    n = len(f)
    f = f.drop_duplicates()
    if n != len(f): warnings.append(f'{n-len(f)} identical duplicates removed.')
    if f.duplicated(['date','ticker']).any():
        raise ValueError('Conflicting duplicate ticker/date prices.')
    return f.sort_values(['date','ticker']).reset_index(drop=True), warnings


def load_news(path):
    f = canonical(read_csv(path), {'published_at':['publishedat','date','datetime','timestamp'],
        'ticker':['ticker','symbol'], 'headline':['headline','title','news']})
    f['published_at'] = pd.to_datetime(f.published_at, errors='coerce', format='mixed', utc=True)
    f['ticker'] = f.ticker.astype('string').str.strip().str.upper()
    f['headline'] = f.headline.astype('string').str.strip()
    if f.isna().any().any() or f.ticker.eq('').any() or f.headline.eq('').any():
        raise ValueError('News needs valid published_at, ticker and nonempty headline on every row.')
    return f.drop_duplicates().sort_values('published_at').reset_index(drop=True)


def load_holdings(path):
    if not path: return {}
    f = canonical(read_csv(path), {'ticker':['ticker','symbol'], 'shares':['shares','quantity']})
    f['ticker'] = f.ticker.astype('string').str.strip().str.upper()
    q = pd.to_numeric(f.shares, errors='coerce')
    if f.ticker.isna().any() or f.ticker.eq('').any() or q.isna().any() or not np.isfinite(q).all() or (q<0).any() or (q % 1 != 0).any():
        raise ValueError('Holdings require ticker and nonnegative whole shares.')
    if f.ticker.duplicated().any(): raise ValueError('Holdings contain duplicate tickers.')
    return {t:int(s) for t,s in zip(f.ticker,q) if s>0}


def info(frame, date_col):
    return {'rows':len(frame), 'tickers':int(frame.ticker.nunique()),
            'first_date':str(frame[date_col].min()), 'last_date':str(frame[date_col].max())}
