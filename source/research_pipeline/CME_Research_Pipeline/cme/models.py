import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,mean_absolute_error,mean_squared_error
from sklearn.isotonic import IsotonicRegression
from .physics import drag_based_hours
FEATURES=['pa','width_deg','speed_kms','halo']

def time_split(df,train_end,val_end):
    d=df.sort_values('onset').copy(); d['onset']=pd.to_datetime(d.onset,utc=True)
    a=pd.Timestamp(train_end,tz='UTC');b=pd.Timestamp(val_end,tz='UTC')
    if not a<b:raise ValueError('train_end must precede val_end')
    return d[d.onset<a],d[(d.onset>=a)&(d.onset<b)],d[d.onset>=b]

def make_features(df):
    x=df.reindex(columns=FEATURES).copy()
    x['halo']=x.halo.astype(float)
    return x

def train(train,val,test,out_path):
    """Requires independently verified 0/1 outcomes and confirmed arrival timestamps.
    Saves fitted models and reports; no fake metrics on absent test labels.
    """
    train=train[train.impact.notna()].copy();val=val[val.impact.notna()].copy();test=test[test.impact.notna()].copy()
    if train.impact.nunique()<2:raise ValueError('Need both confirmed positives and verified negatives in training')
    if len(val)<5 or val.impact.nunique()<2:raise ValueError('Need independent validation examples of both classes')
    clf=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
                  ('model',HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,l2_regularization=2,random_state=42))])
    clf.fit(make_features(train),train.impact.astype(int))
    raw_val=clf.predict_proba(make_features(val))[:,1]
    calibrator=IsotonicRegression(out_of_bounds='clip').fit(raw_val,val.impact.astype(int))
    positive=train[(train.impact==1)&train.transit_hours.notna()]
    reg=None
    if len(positive)>=15:
        reg=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
                      ('model',HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=10,l2_regularization=2,random_state=42))])
        reg.fit(make_features(positive),positive.transit_hours)
    bundle={'classifier':clf,'calibrator':calibrator,'regressor':reg,'features':FEATURES}
    joblib.dump(bundle,out_path)
    metrics={'n_train':len(train),'n_val':len(val),'n_test':len(test)}
    if len(test)>0:
        p=calibrator.predict(clf.predict_proba(make_features(test))[:,1]); y=test.impact.astype(int)
        metrics.update(brier=float(brier_score_loss(y,p)),average_precision=float(average_precision_score(y,p)))
        if y.nunique()==2:metrics['roc_auc']=float(roc_auc_score(y,p))
        pos=test[(test.impact==1)&test.transit_hours.notna()]
        if reg is not None and len(pos)>0:
            pred=reg.predict(make_features(pos));metrics['arrival_mae_hours']=float(mean_absolute_error(pos.transit_hours,pred))
            metrics['arrival_rmse_hours']=float(np.sqrt(mean_squared_error(pos.transit_hours,pred)))
    return metrics

def predict(bundle,events):
    x=make_features(events)
    p=bundle['calibrator'].predict(bundle['classifier'].predict_proba(x)[:,1])
    out=events[['event_id','onset']].copy();out['impact_probability']=p
    if bundle['regressor'] is not None:out['transit_hours']=bundle['regressor'].predict(x)
    else:out['transit_hours']=[drag_based_hours(v) for v in events.speed_kms]
    out['predicted_arrival_utc']=pd.to_datetime(out.onset,utc=True)+pd.to_timedelta(out.transit_hours,unit='h')
    out['arrival_method']='ML' if bundle['regressor'] is not None else 'DBM_baseline'
    return out
