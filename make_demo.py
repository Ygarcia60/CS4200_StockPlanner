"""Deterministic synthetic fixtures, not real market prices or real news."""
from pathlib import Path
import numpy as np
import pandas as pd


def make_demo():
    rng=np.random.default_rng(42);dates=pd.bdate_range('2019-01-02','2023-12-29');rows=[];news=[]
    for j in range(8):
        ticker=f'DEMO{j+1:02}';price=40+j*10
        for i,date in enumerate(dates):
            price*=np.exp(.0015*np.sin((i+j*17)*2*np.pi/140)+rng.normal(0,.006))
            rows.append((date,ticker,round(price,6),int(rng.lognormal(13,.2))))
            if i%3==0:news.append((date.strftime('%Y-%m-%d')+'T12:00:00Z',ticker,
                'Company reports stronger customer demand' if np.sin(i/30+j)>0 else 'Company faces slowing customer demand'))
    p=Path(__file__).parent/'data';p.mkdir(exist_ok=True)
    pd.DataFrame(rows,columns=['date','ticker','price','volume']).to_csv(p/'demo_prices.csv',index=False)
    pd.DataFrame(news,columns=['published_at','ticker','headline']).to_csv(p/'demo_news.csv',index=False)
    pd.DataFrame([('DEMO01',20),('DEMO08',10)],columns=['ticker','shares']).to_csv(p/'demo_holdings.csv',index=False)

if __name__=='__main__':make_demo()
