import pandas as pd
import numpy as np

def match_arrivals(events, arrivals, min_hours=8, max_hours=120, ambiguity_hours=12):
    """Candidate matching only. Multiple candidates are ambiguous, never automatic ground truth.
    arrivals columns: arrival_time, optionally source_event_id. Event onset is UTC.
    Explicit source_event_id links are preferred; unlinked temporal matches require review.
    """
    events=events.copy(); arrivals=arrivals.copy()
    events['onset']=pd.to_datetime(events['onset'],utc=True)
    arrivals['arrival_time']=pd.to_datetime(arrivals['arrival_time'],utc=True)
    output=[]
    for _,e in events.iterrows():
        linked=arrivals.iloc[0:0]
        if 'source_event_id' in arrivals:
            linked=arrivals[arrivals.source_event_id.astype(str)==str(e.event_id)]
        candidates=arrivals[(arrivals.arrival_time>=e.onset+pd.Timedelta(hours=min_hours)) &
                            (arrivals.arrival_time<=e.onset+pd.Timedelta(hours=max_hours))]
        if len(linked)==1:
            a=linked.iloc[0]; status='confirmed'; arrival=a.arrival_time
        elif len(linked)>1:
            status='ambiguous'; arrival=pd.NaT
        elif len(candidates)>0:
            status='needs_review'; arrival=pd.NaT
        else:
            status='unverified'; arrival=pd.NaT
        output.append(dict(event_id=e.event_id,label_status=status,arrival_time=arrival,
                           candidate_count=len(candidates)))
    return events.merge(pd.DataFrame(output),on='event_id',validate='one_to_one')

def confirmed_labels(matched, negatives=None):
    """Do not treat missing observed arrivals as verified negatives."""
    out=matched.copy();out['impact']=np.nan
    out.loc[out.label_status=='confirmed','impact']=1
    if negatives is not None:
        neg=set(negatives)
        out.loc[out.event_id.isin(neg)&(out.label_status=='unverified'),'impact']=0
    out['transit_hours']=(pd.to_datetime(out.arrival_time,utc=True)-pd.to_datetime(out.onset,utc=True)).dt.total_seconds()/3600
    return out
