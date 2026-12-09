from decimal import Decimal, ROUND_FLOOR
import numpy as np
import pandas as pd
from .planner import decimal,money_input


def rank_candidates(candidates,predicted_returns,sentiments,weight):
    if not 0<=weight<=1: raise ValueError('Sentiment weight must be between zero and one.')
    f=candidates[['date','ticker','price']].copy()
    f['predicted_return']=predicted_returns
    f=f.merge(sentiments,on='ticker',how='left',validate='one_to_one')
    if not np.isfinite(f[['predicted_return','sentiment']]).all().all(): raise ValueError('Nonfinite score.')
    # Deterministic scale: sentiment [-1,1] becomes a +/-5 percentage-point
    # return-equivalent signal. w=0 uses only NN; w=1 uses only sentiment.
    f['final_score']=(1-weight)*f.predicted_return+weight*.05*f.sentiment
    return f.sort_values(['final_score','ticker'],ascending=[False,True]).reset_index(drop=True)


def allocate(ranking,current,prices,cash,fee,top_n):
    cash=money_input(cash); fee=money_input(fee)
    selected=ranking.head(top_n)
    equity=cash+sum((decimal(prices[t])*q for t,q in current.items()),Decimal(0))
    # Conservative reserve: at most len(current)+len(selected) nonzero orders.
    # Exact planner fees can be smaller; unused reserve stays cash.
    reserve=fee*(len(current)+len(selected))
    budget=max(Decimal(0),equity-reserve)
    cap=budget/max(1,len(selected))
    rows=[]; goal={}
    for r in selected.itertuples():
        price=decimal(prices[r.ticker])
        qty=int((cap/price).to_integral_value(rounding=ROUND_FLOOR))
        if qty:
            goal[r.ticker]=qty
            rows.append({'ticker':r.ticker,'shares':qty,'price':str(price),'dollar_amount':str(price*qty)})
    portfolio=pd.DataFrame(rows,columns=['ticker','shares','price','dollar_amount'])
    return goal,portfolio,{'equity':str(equity),'fee_reserve':str(reserve),'investment_budget':str(budget),
                         'dollar_cap_per_pick':str(cap)}
