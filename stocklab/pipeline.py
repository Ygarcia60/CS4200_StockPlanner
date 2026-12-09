from dataclasses import dataclass,asdict
from pathlib import Path
import json
import pandas as pd
from .data import load_prices,load_news,load_holdings,info
from .features import build_features,split_dates,FEATURES
from .model import train_models,predict_network
from .sentiment import historical_sentiment
from .allocation import rank_candidates,allocate
from . import adapters
from .planner import money_input,validate_plan,execution_quotes
from .explanation import explain_plan


@dataclass(frozen=True)
class Settings:
    validation_start:str='2022-01-03'
    test_start:str='2023-01-02'
    hidden:tuple=(32,16)
    learning_rate:float=.001
    epochs:int=60
    sentiment_weight:float=1.0
    patience:int=10
    max_llm_calls:int=500
    top_n:int=5
    cash:str='10000'
    fee:str='2.00'
    llm_enabled:bool=False

    def validate(self):
        for date in (self.validation_start,self.test_start):
            d=pd.Timestamp(date)
            if pd.isna(d) or d.tz is not None or d!=d.normalize(): raise ValueError('Use dates YYYY-MM-DD without timezones.')
        if pd.Timestamp(self.validation_start)>=pd.Timestamp(self.test_start): raise ValueError('Validation must start before test.')
        if not 1<=len(self.hidden)<=4 or any(type(x)!=int or not 1<=x<=256 for x in self.hidden):
            raise ValueError('Use 1–4 hidden layers, each with 1–256 neurons, e.g. 32,16.')
        if not 0<self.learning_rate<=.1: raise ValueError('Learning rate must be greater than zero and at most 0.1.')
        if not 1<=self.epochs<=1000: raise ValueError('Epochs must be 1–1000.')
        if not 0<=self.sentiment_weight<=1: raise ValueError('Sentiment weight must be 0–1.')
        if not 1<=self.top_n<=100: raise ValueError('Top N must be 1–100.')
        if not 1<=self.patience<=100: raise ValueError('Patience must be 1–100 epochs.')
        if not 1<=self.max_llm_calls<=10000: raise ValueError('LLM call limit must be 1–10000.')
        money_input(self.cash);money_input(self.fee)


def run(price_path,news_path,holdings_path,settings,provider=None,emit=lambda *args:None):
    settings.validate()
    prices,warnings=load_prices(price_path)
    news=load_news(news_path)
    current=load_holdings(holdings_path)
    inputs={'prices':info(prices,'date'),'news':info(news,'published_at'),'current_holdings':current}
    emit('inputs',inputs)
    emit('status','Building past-only features and continuous forward returns')
    table=build_features(prices)
    train,val,test,splits=split_dates(table,settings.validation_start,settings.test_start)
    emit('splits',splits)
    asof=test.date.max()
    candidate_mask=(table.date==asof)&table[FEATURES].notna().all(axis=1)&table.price.notna()
    used=train.index.union(val.index).union(test.index).union(table.index[candidate_mask])
    emit('status','Preparing dated sentiment for train, validation, test and ranking rows')
    scores,sw,audit,coverage=historical_sentiment(table.loc[used],news,settings.llm_enabled,provider,emit,settings.max_llm_calls)
    warnings+=sw
    table=table.join(scores)
    train,val,test=[table.loc[f.index].copy() for f in (train,val,test)]
    models=train_models(train,val,test,settings.hidden,settings.learning_rate,settings.epochs,emit,
                        weight=settings.sentiment_weight,patience=settings.patience)
    emit('comparison',models['comparison'])
    candidates=table.loc[candidate_mask].copy()
    if candidates.empty: raise ValueError('No valid candidates on the ranking date.')
    quotes=execution_quotes(prices.loc[(prices.date==asof)&prices.price.notna()].set_index('ticker').price.to_dict())
    for t in current:
        if t not in quotes: raise ValueError(f'Current holding {t} lacks a quote on {asof.date()}.')
    sentiments=candidates[['ticker','sentiment','reason','sentiment_status']]
    ranking=rank_candidates(candidates,predict_network(models,candidates),sentiments,settings.sentiment_weight)
    ranking['price']=ranking.ticker.map(quotes).astype(float)
    emit('status','Allocating with your Assignment 2 equal-dollar function and Assignment 1 lot fees')
    goal,portfolio,budget=allocate(ranking,current,quotes,settings.cash,settings.fee,settings.top_n)
    emit('ranking',ranking);emit('portfolio',portfolio)
    emit('status','Running your Assignment 1 A* search (lots 1/10/100)' )
    plan=adapters.plan_trades(current,goal,settings.fee,quotes,settings.cash,emit)
    validate_plan(plan,current,goal,settings.fee,quotes,settings.cash)
    plan['asof_date']=str(asof.date())
    emit('plan',plan)
    explanation=explain_plan(plan,settings.llm_enabled,provider)
    if explanation['warning']: warnings.append(explanation['warning'])
    emit('explanation',explanation)
    table['partition']='excluded_or_unlabeled'
    for name,f in [('train',train),('validation',val),('test',test)]: table.loc[f.index,'partition']=name
    return {'settings':asdict(settings),'input_info':inputs,'splits':splits,'normalization':models['stats'],
      'target_normalization':models['target_stats'],'comparison':models['comparison'],'losses':models['losses'],
      'best_epoch':models['best_epoch'],'interpretation':models['interpretation'],'ranking':ranking,
      'portfolio':portfolio,'budget':budget,'plan':plan,'explanation':explanation,'warnings':warnings,
      'llm_audit':audit,'features':table,'sentiment_coverage':coverage,'ablation':models['ablation']}


def export(result,folder):
    p=Path(folder);p.mkdir(parents=True,exist_ok=True)
    for key in ['splits','normalization','comparison','losses','ranking','portfolio','features']:
        result[key].to_csv(p/(key+'.csv'),index=False)
    pd.DataFrame(result['plan']['orders'],columns=['step','side','ticker','shares','price','gross','fee','cash_after']).to_csv(p/'trades.csv',index=False)
    for key in ['settings','input_info','target_normalization','budget','plan','warnings','llm_audit','sentiment_coverage','ablation']:
        (p/(key+'.json')).write_text(json.dumps(result[key],indent=2),encoding='utf-8')
    (p/'explanation.txt').write_text(result['explanation']['text'],encoding='utf-8')
    (p/'explanation_prompt.txt').write_text(result['explanation']['system']+'\n\n'+result['explanation']['prompt'],encoding='utf-8')
    (p/'summary.txt').write_text(result['interpretation']+f'\nBest validation epoch: {result["best_epoch"]}\n'+
                                '\n'.join(result['warnings']),encoding='utf-8')
