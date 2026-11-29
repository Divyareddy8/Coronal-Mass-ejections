"""Download DONKI records. Do not automatically interpret linked events as verified ground truth."""
import os,json,time
from datetime import date,timedelta
from pathlib import Path
import requests

def download(start,end,kind,out_dir,api_key=None):
    if kind not in {'CME','CMEAnalysis','IPS'}:raise ValueError('Unsupported DONKI kind')
    api_key=api_key or os.environ.get('NASA_API_KEY','DEMO_KEY')
    a=date.fromisoformat(start);b=date.fromisoformat(end)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    s=requests.Session();count=0
    while a<=b:
        z=min(a+timedelta(days=29),b)
        response=s.get(f'https://api.nasa.gov/DONKI/{kind}',params={'startDate':a.isoformat(),'endDate':z.isoformat(),'api_key':api_key},timeout=60)
        response.raise_for_status()
        records=response.json() or []
        (out/f'{kind}_{a}_{z}.json').write_text(json.dumps(records,indent=2))
        count+=len(records);a=z+timedelta(days=1);time.sleep(.25)
    return count
