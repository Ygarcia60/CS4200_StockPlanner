"""Actual submitted Assignment 1/2 code, imported rather than reimplemented.
The source files under previous_assignments are preserved unchanged.
"""
from previous_assignments.assignment2 import core as assignment2


def train_forest(train, trees=200, depth=6):
    """Keep Assignment 2's classifier; only the date-safe input partition changes."""
    labeled=train.copy()
    labeled['label']=(labeled.forward_return>0).astype(int)
    config=assignment2.Config('2023-01-02',trees=trees,depth=depth)
    return assignment2.train_forest(labeled,config)


def plan_trades(current,goal,fee,prices,cash,emit=lambda *x:None):
    from .planner import plan_with_assignment1
    return plan_with_assignment1(current,goal,fee,prices,cash,emit)
