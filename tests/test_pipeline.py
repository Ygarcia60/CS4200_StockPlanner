import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from stocklab.data import load_prices,load_news
from stocklab.features import build_features,split_dates,FEATURES
from stocklab.pipeline import Settings,run,export
from stocklab.model import train_models
from stocklab.sentiment import validate_sentiment,recent_headlines,score_sentiment
from stocklab.explanation import explanation_prompt,render_response,explain_plan
from stocklab.planner import reference_plan,validate_plan
from stocklab.allocation import allocate,rank_candidates
from stocklab.llm import strict_json

BASE=Path(__file__).resolve().parents[1]/'data'


class FakeProvider:
    def __init__(self,fail=False):self.calls=[];self.fail=fail
    def complete(self,system,prompt):
        self.calls.append((system,prompt))
        if self.fail:raise TimeoutError('Test failure')
        p=json.loads(prompt)
        if 'headlines' in p:return json.dumps({'sentiment':.6,'reason':'Stronger demand supports a favorable outlook.'})
        return json.dumps({'sentences':[g[0] for g in p['required_groups']]})


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices,_=load_prices(BASE/'demo_prices.csv');cls.news=load_news(BASE/'demo_news.csv')
        cls.features=build_features(cls.prices)
        cls.train,cls.val,cls.test,cls.audit=split_dates(cls.features,'2022-01-03','2023-01-02')

    def test_future_price_and_volume_invariance(self):
        changed=self.prices.copy();cut=pd.Timestamp('2022-03-01')
        changed.loc[changed.date>=cut,['price','volume']]*=7
        after=build_features(changed)
        assert_frame_equal(self.features.loc[self.features.date<=cut,FEATURES],after.loc[after.date<=cut,FEATURES])

    def test_continuous_label_and_missing_tail(self):
        h=self.prices.loc[self.prices.ticker=='DEMO01'].reset_index(drop=True)
        f=build_features(h)
        self.assertAlmostEqual(f.forward_return[100],h.price[120]/h.price[100]-1)
        self.assertTrue(f.forward_return.tail(20).isna().all())
        self.assertTrue(f.price_ma50.head(50).isna().all())

    def test_both_embargoes_and_sparse_histories(self):
        sparse=self.prices.drop(self.prices.loc[self.prices.ticker=='DEMO01'].index[::2])
        tr,va,te,_=split_dates(build_features(sparse),'2022-01-03','2023-01-02')
        self.assertLess(tr.label_end.max(),pd.Timestamp('2022-01-03'))
        self.assertLess(va.label_end.max(),pd.Timestamp('2023-01-02'))
        for f,bound in [(tr,'2022-01-03'),(va,'2023-01-02')]:
            days=sorted(sparse.loc[sparse.date<bound,'date'].unique())
            self.assertLess(f.date.max(),pd.Timestamp(days[-20]))
        self.assertLess(va.date.max(),te.date.min())

    def test_test_prices_cannot_change_train_validation(self):
        changed=self.prices.copy();changed.loc[changed.date>='2023-01-02','price']*=5
        tr,va,_,_=split_dates(build_features(changed),'2022-01-03','2023-01-02')
        assert_frame_equal(self.train,tr);assert_frame_equal(self.val,va)

    def test_scaler_and_checkpoint_train_only(self):
        m=train_models(self.train,self.val,self.test,hidden=(8,),epochs=3)
        np.testing.assert_allclose(m['scaler'].mean_,self.train[FEATURES].mean())
        np.testing.assert_allclose(np.sqrt(m['scaler'].var_),self.train[FEATURES].std(ddof=0))
        self.assertEqual(m['best_epoch'],int(m['losses'].loc[m['losses'].validation_mse.idxmin(),'epoch']))
        self.assertAlmostEqual(m['target_mean'],self.train.forward_return.mean())
        mutated=self.test.copy();mutated[FEATURES]*=3;mutated['forward_return']+=.8
        n=train_models(self.train,self.val,mutated,hidden=(8,),epochs=3)
        np.testing.assert_allclose(m['scaler'].mean_,n['scaler'].mean_)
        for a,b in zip(m['network'].coefs_,n['network'].coefs_):np.testing.assert_allclose(a,b)

    def test_sentiment_schema_clamp_and_numbers(self):
        self.assertEqual(validate_sentiment('{"sentiment": 4, "reason":"Demand improves."}')[0],1)
        for raw in ['bad','{}','{"sentiment":true,"reason":"Demand improves."}',
                    '{"sentiment":NaN,"reason":"Demand improves."}',
                    '{"sentiment":0,"reason":"Price reaches $200."}',
                    '{"sentiment":0,"reason":"Buy five shares."}',
                    '{"sentiment":0,"reason":"Good.","price":100}']:
            with self.subTest(raw=raw),self.assertRaises(ValueError):validate_sentiment(raw)
        with self.assertRaises(ValueError):strict_json('{"a":1,"a":2}')

    def test_news_time_boundary(self):
        asof=self.test.date.max()
        news=pd.DataFrame({'published_at':pd.to_datetime([asof-pd.Timedelta(days=1),asof,asof+pd.Timedelta(days=1)],utc=True),
                          'ticker':['X']*3,'headline':['past','same day','future']})
        self.assertEqual(recent_headlines(news,'X',asof),['past'])

    def test_no_api_calls_when_off(self):
        class Forbidden:
            def complete(self,*args):raise AssertionError('Offline mode called API')
        result=run(BASE/'demo_prices.csv',BASE/'demo_news.csv',BASE/'demo_holdings.csv',Settings(epochs=2),Forbidden())
        self.assertTrue((result['ranking'].sentiment==0).all())
        self.assertEqual(result['explanation']['status'],'off')
        self.assertEqual(result['llm_audit'],[])

    def test_api_failure_neutral_fallback(self):
        scores,warnings,_=score_sentiment(['DEMO01'],self.news,self.test.date.max(),True,FakeProvider(fail=True))
        self.assertEqual(scores.sentiment.iloc[0],0)
        self.assertTrue(warnings)

    def test_explanation_firewall(self):
        plan=reference_plan({}, {'X':2},'1',{'X':'10'},'100')
        _,prompt,facts,options,groups=explanation_prompt(plan)
        ids=[sorted(g)[0] for g in groups]
        text=render_response(json.dumps({'sentences':ids}),facts,options,groups)
        self.assertIn('$1',text);self.assertIn('$79',text)
        for raw in [json.dumps({'sentences':ids+['Invent $900.']}),json.dumps({'sentences':['The fee is zero.']}),
                    json.dumps({'sentences':ids,'cash':12345})]:
            with self.assertRaises(ValueError):render_response(raw,facts,options,groups)
        self.assertEqual(explain_plan(plan,True,FakeProvider(fail=True))['status'],'fallback')
        self.assertIn('finished_plan',json.loads(prompt))

    def test_full_llm_mock_and_exports(self):
        provider=FakeProvider()
        result=run(BASE/'demo_prices.csv',BASE/'demo_news.csv',BASE/'demo_holdings.csv',Settings(epochs=3,llm_enabled=True),provider)
        self.assertEqual(result['explanation']['status'],'llm_constrained_prose')
        self.assertNotIn('{{',result['explanation']['text'])
        self.assertGreater(len(provider.calls),1)
        for _,prompt in provider.calls[:-1]:
            self.assertEqual(set(json.loads(prompt)),{'ticker','headlines'})
        with tempfile.TemporaryDirectory() as folder:
            export(result,folder)
            self.assertTrue((Path(folder)/'portfolio.csv').exists())
            self.assertEqual(json.loads((Path(folder)/'plan.json').read_text()),result['plan'])
            self.assertIn('finished_plan',(Path(folder)/'explanation_prompt.txt').read_text())

    def test_planner_fees_and_cash(self):
        current={'A':3,'B':2};goal={'A':1,'C':2};prices={'A':'10','B':'20','C':'15'}
        p=reference_plan(current,goal,'2',prices,'0')
        validate_plan(p,current,goal,'2',prices,'0')
        self.assertEqual(Decimal(p['fee_total']),Decimal('6'))
        self.assertEqual(Decimal(p['cash_final']),Decimal('24'))
        self.assertEqual([o['side'] for o in p['orders']],['SELL','SELL','BUY'])
        p['orders'][0]['gross']='999'
        with self.assertRaises(ValueError):validate_plan(p,current,goal,'2',prices,'0')

    def test_dust_sale_order(self):
        p=reference_plan({'A':1,'Z':1},{},'2',{'A':'1','Z':'10'},'0')
        self.assertEqual(p['orders'][0]['ticker'],'Z')
        self.assertEqual(Decimal(p['cash_final']),Decimal('7'))

    def test_budget_reserves_fees_and_tiny_cash(self):
        ranking=pd.DataFrame({'ticker':['A','B']})
        goal,_,_=allocate(ranking,{}, {'A':'33.33','B':'12.34'},'100','2',2)
        p=reference_plan({},goal,'2',{'A':'33.33','B':'12.34'},'100')
        self.assertGreaterEqual(Decimal(p['cash_final']),0)
        goal,portfolio,_=allocate(ranking,{}, {'A':'33.33','B':'12.34'},'1','2',2)
        self.assertEqual(goal,{})
        self.assertTrue(portfolio.empty)
        p=reference_plan({},goal,'2',{},'1')
        self.assertEqual(p['fee_total'],'0')

    def test_bad_splits_and_settings(self):
        with self.assertRaises(ValueError):split_dates(self.features,'2023-01-02','2022-01-03')
        with self.assertRaises(ValueError):split_dates(self.features,'2022-01-03','2023-12-20')
        for change in [{'learning_rate':float('nan')},{'cash':'-1'},{'epochs':0},{'top_n':0},{'hidden':(0,)},{'sentiment_weight':2}]:
            with self.subTest(change=change),self.assertRaises(ValueError):replace(Settings(),**change).validate()

if __name__=='__main__':unittest.main()
