import numpy as np
import pandas as pd
from cme.physics import drag_based_hours,constant_speed_hours
from cme.catalog import load_cdaw
from cme.labels import match_arrivals,confirmed_labels

def test_physics():
    assert abs(drag_based_hours(400,400)-constant_speed_hours(400))<1e-8
    assert drag_based_hours(1000)<drag_based_hours(400)

def test_no_unverified_negative():
    e=pd.DataFrame([{'event_id':'x','onset':'2020-01-01T00:00:00Z'}])
    a=pd.DataFrame({'arrival_time':['2020-01-03T00:00:00Z']})
    m=confirmed_labels(match_arrivals(e,a))
    assert m.label_status.iloc[0]=='needs_review' and np.isnan(m.impact.iloc[0])
