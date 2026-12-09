"""Adapt the submitted Assignment 1 A* planner: lots 1/10/100, cents, fee per lot.
Original solve(), legal neighbors, goal tests, reconstruction and results are used.
The subclass adds an admissible heuristic and depth-first tie breaking to avoid
exploring every equivalent interleaving of independent trades in a large portfolio.
"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from collections import deque
import heapq
import math
from previous_assignments.trade_planner import TradePlanner, StockSpec, GoalSpec, LOT_SIZES


def decimal(value):
    try:
        result=Decimal(str(value))
        if not result.is_finite():raise ValueError('Amount must be finite.')
        return result
    except InvalidOperation as exc:raise ValueError('Invalid numeric amount.') from exc


def money_input(value):
    result=decimal(str(value).replace(',','').replace('$',''))
    if result<0 or result>Decimal('1e12'):raise ValueError('Amount must be between zero and one trillion.')
    if result!=result.quantize(Decimal('.01')):raise ValueError('Cash and fees support at most two decimal places.')
    return result


def cents(value):return int(decimal(value).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)*100)
def dollars(value):return f'{Decimal(value)/100:.2f}'


def execution_quotes(prices):
    result={t:Decimal(cents(p))/100 for t,p in prices.items()}
    if any(p<=0 for p in result.values()):raise ValueError('Execution quote rounds to zero cents.')
    return result


def lot_count(q):
    """A feasible monotonic decomposition, used ONLY as a fee reserve upper bound."""
    total=0
    for lot in sorted(LOT_SIZES,reverse=True):n,q=divmod(int(q),lot);total+=n
    return total


class IntegratedPlanner(TradePlanner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if sum(self.max_qty.values())>100000:
            raise ValueError('Portfolio exceeds interactive search size (100000 total bounded shares). Reduce cash or holdings.')
        self.distances=[]
        for symbol in self.symbols:
            bound=self.max_qty[symbol];target=self.goals[symbol].target_qty
            distance=[math.inf]*(bound+1);distance[target]=0;queue=deque([target])
            # Reverse unit-cost graph, ignoring cash; a lower bound on legal trades.
            while queue:
                q=queue.popleft()
                for lot in self.lot_sizes:
                    for before in (q-lot,q+lot):
                        if 0<=before<=bound and distance[before]==math.inf:
                            distance[before]=distance[q]+1;queue.append(before)
            self.distances.append(distance)

    def _heuristic(self,state):
        return sum(d[q] for d,q in zip(self.distances,state[0]))

    def _solve_astar(self,start,started):
        # Same A* transitions/cost as submitted code. -g only breaks equal f ties.
        counter=0;frontier=[(self._heuristic(start),0,counter,start)]
        best_g={start:0};parent={};expanded=0
        while frontier:
            _f,negative_g,_counter,state=heapq.heappop(frontier);g=-negative_g
            if g!=best_g.get(state):continue
            expanded+=1
            if expanded>self.node_limit:
                return self._failure('astar','Node limit reached; reduce picks/cash or use simpler holdings.',expanded,started)
            if expanded%1000==0 and self.progress_callback:self.progress_callback(f'Assignment 1 A*: {expanded:,} states expanded')
            if self._is_goal(state):
                return self._result('astar','Optimal plan found.',True,state,self._reconstruct(parent,state),expanded,started)
            for next_state,trade in self._neighbors(state):
                next_g=g+1
                if next_g<best_g.get(next_state,math.inf):
                    best_g[next_state]=next_g;parent[next_state]=(state,trade);counter+=1
                    heapq.heappush(frontier,(next_g+self._heuristic(next_state),-next_g,counter,next_state))
        return self._failure('astar','No legal plan exists within the finite search space.',expanded,started)


def plan_with_assignment1(current,goal,fee,prices,cash,emit=lambda *x:None):
    symbols=sorted(set(current)|set(goal));quotes=execution_quotes({t:prices[t] for t in symbols})
    for quantities in (current,goal):
        if any(type(q)!=int or q<0 for q in quantities.values()):raise ValueError('Holdings must be nonnegative integers.')
    fee_cents=cents(money_input(fee));start=cents(money_input(cash))
    planner=IntegratedPlanner(current,start,{t:StockSpec(t,cents(quotes[t])) for t in symbols},
        {t:GoalSpec(goal.get(t,0),0) for t in symbols},fee_cents,node_limit=100000,
        progress_callback=lambda message:emit('status',message))
    result=planner.solve('astar')
    if not result.success:raise ValueError('Assignment 1 planner: '+result.status)
    orders=[];balance=start
    for trade in result.trades:
        gross=trade.share_value_cents
        balance+=(gross if trade.side=='SELL' else -gross)-fee_cents
        orders.append({'step':len(orders)+1,'side':trade.side,'ticker':trade.symbol,'shares':trade.lot,
          'price':dollars(trade.price_cents),'gross':dollars(gross),'fee':dollars(fee_cents),'cash_after':dollars(balance)})
    plan={'orders':orders,'fee_total':dollars(result.total_fees_cents),'cash_initial':dollars(start),
      'cash_final':dollars(result.final_cash_cents),'current':current.copy(),'goal':goal.copy(),
      'cost_model':'Assignment 1 A*: lots 1/10/100; flat fee EACH trade; fixed cent quotes; exact goals',
      'algorithm':result.algorithm,'nodes_expanded':result.nodes_expanded,
      'runtime_seconds':result.runtime_seconds,'optimality':'consistent relaxed-lot heuristic; A* goal popped'}
    validate_plan(plan,current,goal,fee,quotes,cash)
    return plan


def validate_plan(plan,current,goal,fee,prices,cash):
    """Independent replay checks cash, lot restrictions, cent prices, fees and goal.
    Optimality comes from the A* algorithm, not the obsolete one-order-per-stock rule.
    """
    held=current.copy();balance=cents(money_input(cash));f=cents(money_input(fee));total=0
    for step,o in enumerate(plan['orders'],1):
        q=o['shares'];t=o['ticker'];side=o['side']
        if o['step']!=step or side not in ('BUY','SELL') or type(q)!=int or q not in LOT_SIZES:raise ValueError('Invalid planner trade/lot.')
        price=cents(prices[t]);gross=price*q
        if decimal(o['price'])!=Decimal(price)/100 or decimal(o['gross'])!=Decimal(gross)/100 or decimal(o['fee'])!=Decimal(f)/100:raise ValueError('Inconsistent trade arithmetic.')
        held[t]=held.get(t,0)+(q if side=='BUY' else -q)
        balance+=(-gross if side=='BUY' else gross)-f;total+=f
        if held[t]<0 or balance<0 or decimal(o['cash_after'])!=Decimal(balance)/100:raise ValueError('Illegal holdings or running cash.')
    clean=lambda d:{k:v for k,v in d.items() if v}
    if clean(held)!=clean(goal) or decimal(plan['cash_final'])!=Decimal(balance)/100 or decimal(plan['fee_total'])!=Decimal(total)/100:raise ValueError('Plan does not reconcile.')
    if clean(plan['current'])!=clean(current) or clean(plan['goal'])!=clean(goal) or decimal(plan['cash_initial'])!=money_input(cash):raise ValueError('Plan metadata does not match inputs.')
