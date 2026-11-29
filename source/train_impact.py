from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "manifests/impact/training"
OUT = BASE / "checkpoints/impact_prediction"
OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (ROOT / "dataset_config.json").read_text()
)

FEATURES = config["features"]

train = pd.read_csv(ROOT / "train.csv")
val = pd.read_csv(ROOT / "val.csv")
test = pd.read_csv(ROOT / "test.csv")

X_train = train[FEATURES]
y_train = train.impact_label

X_val = val[FEATURES]
y_val = val.impact_label

X_test = test[FEATURES]
y_test = test.impact_label

models = {

    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "svm": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ]),

    "random_forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.03,
        max_depth=2,
        min_samples_leaf=5,
        random_state=42
    )
}

def evaluate(y, p, pred):

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(y, pred, average="macro")
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

results = []
best_score = -1
best_name = None

for name, model in models.items():

    print("\n==========", name, "==========")

    model.fit(X_train, y_train)

    p = model.predict_proba(X_val)[:, 1]
    pred = (p >= 0.5).astype(int)

    metrics = evaluate(y_val, p, pred)

    results.append({
        "model": name,
        **metrics
    })

    print(json.dumps(metrics, indent=2))

    if metrics["balanced_accuracy"] > best_score:

        best_score = metrics["balanced_accuracy"]
        best_name = name

pd.DataFrame(results).to_csv(
    OUT / "validation_comparison.csv",
    index=False
)

best_model = models[best_name]

print("\n========== BEST MODEL ==========")
print(best_name)
print("Validation balanced accuracy:", best_score)

p_test = best_model.predict_proba(X_test)[:, 1]
pred_test = (p_test >= 0.5).astype(int)

metrics = evaluate(y_test, p_test, pred_test)

print("\n========== TEST RESULTS ==========")
print(json.dumps(metrics, indent=2))

report = classification_report(
    y_test,
    pred_test,
    labels=[0, 1],
    target_names=[
        "Weak_Non_Impact",
        "Linked_Earth_Shock"
    ],
    zero_division=0
)

print(report)

cm = confusion_matrix(
    y_test, pred_test, labels=[0, 1]
)

print("Confusion matrix:")
print(cm)

# Majority-class baseline.

majority = int(y_train.mode().iloc[0])

baseline_pred = np.full(
    len(y_test), majority
)

baseline = evaluate(
    y_test,
    baseline_pred.astype(float),
    baseline_pred
)

print("\n========== MAJORITY BASELINE ==========")
print(json.dumps(baseline, indent=2))

joblib.dump({
    "model": best_model,
    "model_name": best_name,
    "features": FEATURES,
    "threshold": 0.5,
    "label_type": "weak_supervision"
}, OUT / "best_model.joblib")

test["impact_score"] = p_test
test["predicted_impact"] = pred_test

test.to_csv(
    OUT / "test_predictions.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"]
).to_csv(OUT / "confusion_matrix.csv")

(OUT / "test_report.txt").write_text(report)

(OUT / "final_metrics.json").write_text(
    json.dumps({
        "best_model": best_name,
        "validation_balanced_accuracy": best_score,
        "test_metrics": metrics,
        "majority_baseline": baseline,
        "label_type": "weak_supervision"
    }, indent=2)
)

print("\nSaved all results to:", OUT)
