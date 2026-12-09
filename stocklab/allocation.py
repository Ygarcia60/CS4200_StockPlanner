"""Reuse Assignment 2 equal-dollar whole-share allocation with Assignment 1 fees."""
from decimal import Decimal
import numpy as np
from .adapters import assignment2
from .planner import money_input,execution_quotes,lot_count


def rank_candidates(candidates,predicted_returns,sentiments,weight):
    f=candidates[['date','ticker','price']].copy();f['predicted_return']=predicted_returns
    f=f.merge(sentiments,on='ticker',how='left',validate='one_to_one')
    if not np.isfinite(f[['predicted_return','sentiment']]).all().all():raise ValueError('Nonfinite score.')
    # Sentiment already enters the ANN as its seventh input. No post-hoc mixing.
    f['final_score']=f.predicted_return
    f['sentiment_weight']=weight
    return f.sort_values(['final_score','ticker'],ascending=[False,True]).reset_index(drop=True)


def allocate(ranking,current,prices,cash,fee,top_n):
    cash=money_input(cash);fee=money_input(fee);prices=execution_quotes(prices)
    equity=cash+sum((prices[t]*q for t,q in current.items()),Decimal(0))
    ranked=ranking.copy();ranked['price']=ranked.ticker.map(prices).astype(float)
    # Reserve enough for a monotonic liquidation and repurchase using 1/10/100.
    # This is conservative. Actual fees and leftover cash come from A*.
    provisional,_=assignment2.build_portfolio(ranked,top_n,str(equity))
    # Smaller quantities can require MORE lots (100 needs 1; 99 needs 18).
    # For any q <= maximum, q//100 + 18 bounds its decimal lot count.
    max_buys=sum(int(q)//100+18 for q in provisional.shares)
    max_sells=sum(lot_count(q) for q in current.values())
    reserve=fee*(max_sells+max_buys);budget=max(Decimal(0),equity-reserve)
    portfolio,details=assignment2.build_portfolio(ranked,top_n,str(budget))
    goal={r.ticker:int(r.shares) for r in portfolio.itertuples()}
    return goal,portfolio,{'equity':str(equity),'fee_reserve':str(reserve),
      'investment_budget':str(budget),'dollar_cap_per_pick':details['cap_per_pick'],
      'allocation_source':'Assignment 2 core.build_portfolio; conservative Assignment 1 lot-fee reserve',
      'notes':details['notes']}
