import argparse,json
from pathlib import Path
import pandas as pd
import joblib
from .catalog import load_cdaw,add_morphology
from .images import build_differences
from .donki import download
from .models import time_split,train,predict
from .labels import match_arrivals,confirmed_labels

def main():
    p=argparse.ArgumentParser(description='CME experimental pipeline')
    sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('catalog');q.add_argument('input');q.add_argument('output')
    q=sub.add_parser('images');q.add_argument('input');q.add_argument('output')
    q=sub.add_parser('donki');q.add_argument('start');q.add_argument('end');q.add_argument('kind',choices=['CME','CMEAnalysis','IPS']);q.add_argument('output')
    q=sub.add_parser('match');q.add_argument('events');q.add_argument('arrivals');q.add_argument('output');q.add_argument('--verified-negatives')
    q=sub.add_parser('train');q.add_argument('labeled');q.add_argument('output');q.add_argument('--train-end',required=True);q.add_argument('--val-end',required=True)
    q=sub.add_parser('predict');q.add_argument('model');q.add_argument('events');q.add_argument('output')
    a=p.parse_args()
    if a.cmd=='catalog':add_morphology(load_cdaw(a.input)).to_csv(a.output,index=False)
    elif a.cmd=='images':print('Produced',build_differences(a.input,a.output),'differences')
    elif a.cmd=='donki':print('Downloaded',download(a.start,a.end,a.kind,a.output),'records')
    elif a.cmd=='match':
        e=pd.read_csv(a.events);r=pd.read_csv(a.arrivals)
        neg=pd.read_csv(a.verified_negatives).event_id.tolist() if a.verified_negatives else None
        confirmed_labels(match_arrivals(e,r),neg).to_csv(a.output,index=False)
    elif a.cmd=='train':
        df=pd.read_csv(a.labeled);t,v,te=time_split(df,a.train_end,a.val_end)
        print(json.dumps(train(t,v,te,a.output),indent=2))
    elif a.cmd=='predict':predict(joblib.load(a.model),pd.read_csv(a.events)).to_csv(a.output,index=False)
if __name__=='__main__':main()
