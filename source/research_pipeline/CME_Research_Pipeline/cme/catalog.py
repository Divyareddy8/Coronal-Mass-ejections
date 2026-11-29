import re
from pathlib import Path
import numpy as np
import pandas as pd

PATTERN = re.compile(r'^\s*(\d\d:\d\d:\d\d)\s+(Halo|\d+)\s+(\d+|>\d+|----)\s+(\d+|----)', re.I)

def load_cdaw(path):
    """Parse the provided CDAW text-export CSV; retain ambiguous and missing values."""
    rows=[]
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        for line_no,line in enumerate(f,1):
            fields=line.rstrip('\n').split(',')
            if not re.fullmatch(r'\d{4}/\d\d/\d\d', fields[0].strip()): continue
            m=PATTERN.match(fields[1]) if len(fields)>1 else None
            if not m: continue
            timestamp=pd.to_datetime(fields[0].strip()+' '+m[1],format='%Y/%m/%d %H:%M:%S',utc=True,errors='coerce')
            if pd.isna(timestamp):continue
            pa=m[2]; width=m[3]; speed=m[4]
            def num(x):
                try:return float(x)
                except (ValueError,TypeError):return np.nan
            rows.append(dict(event_id=f'cdaw-{line_no}',onset=timestamp,pa=np.nan if pa.lower()=='halo' else num(pa),
                             halo=pa.lower()=='halo',width_deg=num(width.lstrip('>')),width_lower_bound=width.startswith('>'),
                             speed_kms=num(speed),remarks=','.join(fields[6:]).strip(),source_line=line_no))
    out=pd.DataFrame(rows)
    if out.empty:raise ValueError('No CDAW events parsed; inspect catalog format')
    return out.sort_values('onset').reset_index(drop=True)

def add_morphology(df):
    df=df.copy()
    def classify(r):
        if r.halo or r.width_deg==360:return 'Halo'
        if pd.isna(r.width_deg):return 'Uncertain'
        if r.width_deg>=120:return 'Wide_nonhalo'
        return 'Narrow_nonhalo'
    df['morphology']=df.apply(classify,axis=1)
    return df
