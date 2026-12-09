"""Reference minimum-fee planner: static quotes, flat fee per order, whole shares.
Each changed ticker requires an order; one net order per changed ticker attains
that lower bound. All orderings have the same fee; sells first release cash.
No shorting, borrowing, taxes, impact, percentage fees or transaction bundles.
"""
from decimal import Decimal, InvalidOperation


def decimal(value):
    try:
        result=Decimal(str(value))
        if not result.is_finite(): raise ValueError('Amount must be finite.')
        return result
    except InvalidOperation as exc: raise ValueError('Invalid numeric amount.') from exc


def money_input(value):
    result=decimal(str(value).replace(',','').replace('$',''))
    if result<0 or result>Decimal('1e12'): raise ValueError('Amount must be between zero and one trillion.')
    if result!=result.quantize(Decimal('.01')): raise ValueError('Cash and fees support at most two decimal places.')
    return result


def shares_input(holdings):
    for ticker,shares in holdings.items():
        if isinstance(shares,bool) or not isinstance(shares,int) or shares<0:
            raise ValueError(f'{ticker}: shares must be nonnegative integers.')


def reference_plan(current,goal,fee,prices,cash):
    shares_input(current); shares_input(goal)
    fee=money_input(fee); balance=money_input(cash)
    initial=balance; orders=[]
    differences={t:goal.get(t,0)-current.get(t,0) for t in sorted(set(current)|set(goal))}
    for t,d in differences.items():
        if d and (t not in prices or decimal(prices[t])<=0): raise ValueError(f'Missing positive execution price for {t}.')
    for side in ('SELL','BUY'):
        items=list(differences.items())
        if side=='SELL':
            # Fund any dust-position sale fees from higher-proceeds sales first.
            items.sort(key=lambda item: -(decimal(prices[item[0]])*abs(item[1])-fee) if item[1]<0 else Decimal('Infinity'))
        for ticker,delta in items:
            if not delta or (delta<0)!=(side=='SELL'): continue
            price=decimal(prices[ticker]); qty=abs(delta); gross=price*qty
            balance += gross-fee if side=='SELL' else -gross-fee
            if balance<0: raise ValueError('Insufficient cash for trades and fees under the reference execution model.')
            orders.append({'step':len(orders)+1,'side':side,'ticker':ticker,'shares':qty,
              'price':str(price),'gross':str(gross),'fee':str(fee),'cash_after':str(balance)})
    return {'orders':orders,'fee_total':str(fee*len(orders)),'cash_initial':str(initial),
            'cash_final':str(balance),'goal':goal.copy(),'current':current.copy(),
            'cost_model':'flat fee per nonzero ticker order; fixed quotes; sells first'}


def validate_plan(plan,current,goal,fee,prices,cash):
    """Audit even a user-supplied adapter. No unvalidated plan reaches the LLM."""
    held=current.copy(); balance=money_input(cash); total=Decimal(0)
    for i,o in enumerate(plan['orders'],1):
        if o['step']!=i or o['side'] not in ('BUY','SELL'): raise ValueError('Invalid planner order.')
        q=o['shares']; t=o['ticker']
        if isinstance(q,bool) or not isinstance(q,int) or q<=0: raise ValueError('Invalid order quantity.')
        price=decimal(prices[t]); f=money_input(fee)
        if decimal(o['price'])!=price or decimal(o['gross'])!=price*q or decimal(o['fee'])!=f:
            raise ValueError('Planner returned inconsistent price, gross or fee.')
        held[t]=held.get(t,0)+(q if o['side']=='BUY' else -q)
        balance+=(-price*q-f if o['side']=='BUY' else price*q-f); total+=f
        if held[t]<0 or balance<0 or balance!=decimal(o['cash_after']): raise ValueError('Planner violates holdings/cash constraints.')
    clean=lambda d:{k:v for k,v in d.items() if v}
    if clean(held)!=clean(goal) or decimal(plan['fee_total'])!=total or decimal(plan['cash_final'])!=balance:
        raise ValueError('Planner output does not reconcile to the target.')
    if decimal(plan['cash_initial'])!=money_input(cash) or clean(plan['current'])!=clean(current) or clean(plan['goal'])!=clean(goal):
        raise ValueError('Planner metadata differs from inputs.')
    minimum=sum(current.get(t,0)!=goal.get(t,0) for t in set(current)|set(goal))*money_input(fee)
    if total!=minimum: raise ValueError('Planner is not minimum-fee under the flat-fee reference contract.')
