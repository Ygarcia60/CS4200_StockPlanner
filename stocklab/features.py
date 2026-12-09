"""All features at t use observations strictly before t, independently per ticker."""
import numpy as np
import pandas as pd

FEATURES=['return_5','return_20','price_ma50','ma20_ma50','volume_ratio20','volatility20']
HORIZON=20


def build_features(history):
    parts=[]
    for _, stock in history.groupby('ticker', sort=True):
        g=stock.sort_values('date').copy()
        p,v=g.price,g.volume
        past=p.shift(1)
        ma20=past.rolling(20).mean(); ma50=past.rolling(50).mean()
        g['feature_asof']=g.date.shift(1)
        g['return_5']=past/p.shift(6)-1
        g['return_20']=past/p.shift(21)-1
        g['price_ma50']=past/ma50
        g['ma20_ma50']=ma20/ma50
        g['volume_ratio20']=v.shift(1)/v.shift(1).rolling(20).mean()
        g['volatility20']=p.pct_change(fill_method=None).shift(1).rolling(20).std()
        g['label_end']=g.date.shift(-HORIZON)
        g['forward_return']=p.shift(-HORIZON)/p-1
        parts.append(g)
    if not parts: raise ValueError('No stock data.')
    f=pd.concat(parts).sort_values(['date','ticker']).reset_index(drop=True)
    f[FEATURES+['forward_return']]=f[FEATURES+['forward_return']].replace([np.inf,-np.inf],np.nan)
    return f


def split_dates(table, validation_start, test_start):
    va,te=pd.Timestamp(validation_start),pd.Timestamp(test_start)
    if not va < te: raise ValueError('Validation start must be before test start.')
    # Purge the last 20 observed market dates on the EARLIER side of each boundary.
    # Also require each label to end strictly before its next boundary; this
    # catches sparse ticker calendars spanning more than 20 market sessions.
    def cut(boundary):
        days=sorted(table.loc[table.date<boundary,'date'].unique())
        if len(days)<=HORIZON: raise ValueError('Too few dates before a split boundary.')
        return pd.Timestamp(days[-HORIZON])
    ca,cb=cut(va),cut(te)
    valid=table[FEATURES+['forward_return']].notna().all(axis=1)
    train=table.loc[valid & (table.date<ca) & (table.label_end<va)].copy()
    val=table.loc[valid & (table.date>=va) & (table.date<cb) & (table.label_end<te)].copy()
    test=table.loc[valid & (table.date>=te)].copy()
    for name,f,minimum in [('train',train,60),('validation',val,20),('test',test,20)]:
        if f.date.nunique()<minimum:
            raise ValueError(f'Too little {name} data after warm-up/purge. Need {minimum} distinct labeled dates.')
    assert train.label_end.max()<va and val.label_end.max()<te
    assert train.date.max()<val.date.min()<test.date.min()
    audit=[]
    for name,f in [('train',train),('validation',val),('test',test)]:
        audit.append({'split':name,'start':str(f.date.min().date()),'end':str(f.date.max().date()),
            'rows':len(f),'dates':f.date.nunique(),'latest_label_end':str(f.label_end.max().date())})
    return train,val,test,pd.DataFrame(audit)
