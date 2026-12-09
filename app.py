"""python app.py opens the GUI; python app.py --demo runs the offline CLI demo."""
import argparse
from pathlib import Path



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',action='store_true');parser.add_argument('--out',default='results')
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args()
    print('Starting StockLab: loading pandas and scikit-learn…',flush=True)
    from stocklab.pipeline import Settings,run,export
    if not args.demo:
        from stocklab.gui import launch
        launch();return
    base=Path(__file__).parent/'data'
    def progress(kind,value):
        if kind=='loss' and value['epoch']%10==0:print(value)
        elif kind=='status':print(value)
    result=run(base/'demo_prices.csv',base/'demo_news.csv',base/'demo_holdings.csv',Settings(epochs=args.epochs),emit=progress)
    export(result,args.out)
    print(result['comparison'].to_string(index=False));print(result['interpretation']);print(result['plan'])
    print('Saved results to',Path(args.out).resolve())

if __name__=='__main__':main()
