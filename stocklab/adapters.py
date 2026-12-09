"""Replace these two narrow adapters with your Assignment 1/2 implementations.
Forest contract: fit on supplied training X/y only; return .predict(X)->returns.
Planner contract: plan_trades(current, goal, fee, prices, cash)->validated dict.
See planner.py for the exact plan schema and reference cost model.
"""
from sklearn.ensemble import RandomForestRegressor
from .planner import reference_plan


def train_forest(X_train, y_train, seed=42):
    # Reference Assignment 2 adaptation: REGRESSION rather than classification,
    # because Assignment 3 evaluates continuous forward returns for every model.
    model=RandomForestRegressor(n_estimators=150,max_depth=8,min_samples_leaf=5,
                               random_state=seed,n_jobs=-1)
    return model.fit(X_train,y_train)


def plan_trades(current, goal, fee, prices, cash):
    return reference_plan(current,goal,fee,prices,cash)
