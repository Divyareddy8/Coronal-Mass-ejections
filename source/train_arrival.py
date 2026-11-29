from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from scipy.optimize import brentq

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)

BASE = Path("/mnt/divya/CME_Research")

DATA = BASE / "manifests/impact/arrival_training"
OUT = BASE / "checkpoints/arrival_prediction"

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

FEATURES = [
    "speed_kms",
    "latitude",
    "longitude",
    "half_angle_deg",
    "earth_angular_distance",
    "angular_margin",
    "abs_longitude",
    "abs_latitude"
]

TARGET = "transit_from_21_5_hours"

train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "val.csv")
test = pd.read_csv(DATA / "test.csv")

for name, df in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    assert len(df) > 0, name
    assert df.event_id.is_unique
    assert df.earth_ips_id.is_unique

    assert np.isfinite(
        df[FEATURES + [TARGET]].to_numpy()
    ).all(), name

    assert (df[TARGET] > 0).all()

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = val[FEATURES]
y_val = val[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("Training events:", len(train))
print("Validation events:", len(val))
print("Testing events:", len(test))

# Physical constants

AU_KM = 149597870.7
SOLAR_RADIUS_KM = 695700.0

START_DISTANCE = 21.5 * SOLAR_RADIUS_KM

DISTANCE = AU_KM - START_DISTANCE

# Baseline 1: training median

median_target = float(y_train.median())

def median_predict(df):
    return np.full(len(df), median_target)

# Baseline 2: constant speed

def constant_velocity(df):
    return (
        DISTANCE
        / df["speed_kms"].to_numpy()
        / 3600.0
    )

# Baseline 3: simplified drag-based model
# Fixed illustrative solar wind and drag parameters

WIND_SPEED = 400.0
GAMMA = 1e-7

def drag_hours(speed):

    delta = float(speed) - WIND_SPEED

    def travelled(t):

        if abs(delta) < 1e-9:
            return WIND_SPEED * t

        return (
            WIND_SPEED * t
            + np.sign(delta) / GAMMA
            * np.log1p(
                GAMMA * abs(delta) * t
            )
        )

    seconds = brentq(
        lambda t: travelled(t) - DISTANCE,
        0.0,
        30 * 24 * 3600
    )

    return seconds / 3600.0

def drag_predict(df):

    return np.array([
        drag_hours(v)
        for v in df["speed_kms"]
    ])

def evaluate(y, pred):

    y = np.asarray(y)
    pred = np.asarray(pred)

    errors = np.abs(y - pred)

    return {
        "MAE_hours": float(
            mean_absolute_error(y, pred)
        ),
        "RMSE_hours": float(
            np.sqrt(mean_squared_error(y, pred))
        ),
        "MedianAE_hours": float(
            median_absolute_error(y, pred)
        ),
        "R2": float(r2_score(y, pred)),
        "Bias_hours": float(
            np.mean(pred - y)
        ),
        "Within_6h_pct": float(
            np.mean(errors <= 6) * 100
        ),
        "Within_12h_pct": float(
            np.mean(errors <= 12) * 100
        ),
        "Within_24h_pct": float(
            np.mean(errors <= 24) * 100
        )
    }

models = {
    "Ridge": Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ]),

    "SVR": Pipeline([
        ("scale", StandardScaler()),
        ("model", SVR(
            kernel="rbf",
            C=10,
            epsilon=3
        ))
    ]),

    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=SEED,
        n_jobs=-1
    ),

    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=2,
        min_samples_leaf=5,
        loss="huber",
        random_state=SEED
    ),

    "HistGradientBoosting":
        HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=10,
            l2_regularization=5.0,
            random_state=SEED
        )
}

baseline_functions = {
    "Median": median_predict,
    "ConstantVelocity": constant_velocity,
    "DragBased": drag_predict
}

validation_results = []

for name, fn in baseline_functions.items():

    pred = fn(val)

    metrics = evaluate(y_val, pred)

    validation_results.append({
        "model": name,
        **metrics
    })

for name, model in models.items():

    print("\nTraining:", name, flush=True)

    model.fit(X_train, y_train)

    pred = np.maximum(
        model.predict(X_val), 0
    )

    metrics = evaluate(y_val, pred)

    validation_results.append({
        "model": name,
        **metrics
    })

    joblib.dump(
        model,
        OUT / f"{name}.joblib"
    )

results = pd.DataFrame(
    validation_results
).sort_values("MAE_hours")

results.to_csv(
    OUT / "validation_metrics.csv",
    index=False
)

print("\n========== VALIDATION RESULTS ==========")

print(results.round(4).to_string(index=False))

best_name = str(results.iloc[0]["model"])

print("\nSelected best model:", best_name)

# Freeze selection before evaluating test.

test_results = []

predictions = test[[
    "event_id",
    "earth_ips_id",
    "onset",
    "time21_5",
    "arrival_time",
    "speed_kms",
    TARGET
]].copy()

for name in baseline_functions:

    pred = baseline_functions[name](test)

    predictions[name] = pred

    test_results.append({
        "model": name,
        **evaluate(y_test, pred)
    })

if best_name in models:

    best_model = models[best_name]

    best_pred = np.maximum(
        best_model.predict(X_test), 0
    )

    predictions[best_name] = best_pred

    test_results.append({
        "model": best_name,
        **evaluate(y_test, best_pred)
    })

    joblib.dump(
        best_model,
        OUT / "best_model.joblib"
    )

else:

    best_pred = baseline_functions[
        best_name
    ](test)

predictions["predicted_transit_hours"] = best_pred

predictions["absolute_error_hours"] = np.abs(
    best_pred - y_test.to_numpy()
)

predictions["predicted_arrival_utc"] = (
    pd.to_datetime(
        predictions["time21_5"], utc=True
    )
    + pd.to_timedelta(
        best_pred, unit="h"
    )
)

test_metrics = pd.DataFrame(test_results)

test_metrics.to_csv(
    OUT / "test_metrics.csv",
    index=False
)

predictions.to_csv(
    OUT / "test_predictions.csv",
    index=False
)

summary = {
    "best_model": best_name,
    "features": FEATURES,
    "target": TARGET,
    "n_train": len(train),
    "n_val": len(val),
    "n_test": len(test),
    "training_median_hours": median_target,
    "wind_speed_kms": WIND_SPEED,
    "gamma_per_km": GAMMA,
    "distance_km": DISTANCE,
    "validation_metrics": results.iloc[0].to_dict(),
    "test_metrics": evaluate(y_test, best_pred),
    "label_type": "DONKI_unique_linked_Earth_IPS",
    "experiment_type": "retrospective"
}

(OUT / "final_metrics.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n========== TEST RESULTS ==========")

print(
    test_metrics.round(4).to_string(index=False)
)

print("\n========== FINAL SELECTED MODEL ==========")

print(json.dumps(summary, indent=2))

print("\nSaved results to:", OUT)
