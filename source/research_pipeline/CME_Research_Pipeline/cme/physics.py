import numpy as np
from scipy.optimize import brentq
AU_KM=149597870.7
RS_KM=695700.0

def constant_speed_hours(speed_kms, initial_radius_rs=20, destination_au=1):
    if not np.isfinite(speed_kms) or speed_kms<=0:return np.nan
    distance=destination_au*AU_KM-initial_radius_rs*RS_KM
    if distance<=0:raise ValueError('destination must exceed initial radius')
    return distance/speed_kms/3600

def drag_based_hours(speed_kms, wind_kms=400, gamma_per_km=1e-7, initial_radius_rs=20, destination_au=1):
    """DBM analytic trajectory, v(t)=w+(v0-w)/(1+gamma*abs(v0-w)*t).
    gamma in km^-1; t in seconds. Forecast is approximate and not 3D geometry-aware.
    """
    if any(not np.isfinite(x) for x in (speed_kms,wind_kms,gamma_per_km)):return np.nan
    if min(speed_kms,wind_kms)<=0 or gamma_per_km<0:return np.nan
    d=destination_au*AU_KM-initial_radius_rs*RS_KM
    dv=speed_kms-wind_kms
    if gamma_per_km==0 or abs(dv)<1e-9:return d/speed_kms/3600
    def distance(t):return wind_kms*t+np.sign(dv)/gamma_per_km*np.log1p(gamma_per_km*abs(dv)*t)
    hi=86400.0
    while distance(hi)<d:
        hi*=2
        if hi>86400*365:return np.nan
    return brentq(lambda t:distance(t)-d,0,hi)/3600
