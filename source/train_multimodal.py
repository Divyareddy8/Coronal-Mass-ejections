from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path("/mnt/divya/CME_Research")
DATA = BASE / "manifests/fusion"
OUT = BASE / "checkpoints/multimodal"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

embeddings = pd.read_csv(
    BASE / "processed/cme_embeddings/event_embeddings.csv"
)

IMG = [
    f"img_{i:03d}" for i in range(512)
]

assert embeddings.event_id.is_unique
assert np.isfinite(embeddings[IMG].to_numpy()).all()

impact_config = json.loads(
    (BASE / "manifests/impact/training/dataset_config.json")
    .read_text()
)

IMPACT_PHYS = impact_config["features"]

ARRIVAL_PHYS = [
    "speed_kms",
    "latitude",
    "longitude",
    "half_angle_deg",
    "earth_angular_distance",
    "angular_margin",
    "abs_longitude",
    "abs_latitude"
]

def load_task(task, physical, target):

    result = {}

    for split in ["train", "val", "test"]:

        df = pd.read_csv(
            DATA / task / f"{split}.csv"
        )

        df["split"] = split

        original_count = len(df)

        df = df.merge(
            embeddings[["event_id", "split"] + IMG],
            on=["event_id", "split"],
            how="inner",
            validate="one_to_one"
        )

        assert len(df) == original_count

        df = df.replace(
            [np.inf, -np.inf], np.nan
        )

        df = df.dropna(
            subset=physical + IMG + [target]
        ).reset_index(drop=True)

        assert len(df) > 0
        assert df.event_id.is_unique

        result[split] = df

        print(task, split, "events:", len(df))

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        assert not (
            set(result[a].event_id)
            & set(result[b].event_id)
        )

    return result


def make_preprocessor(mode, physical, n_train):

    transformers = []

    if mode in ["physical", "fusion"]:

        transformers.append((
            "physical",
            StandardScaler(),
            physical
        ))

    if mode in ["image", "fusion"]:

        image_pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("pca", PCA(
                n_components=min(16, n_train - 1),
                random_state=SEED
            )),
            ("scale_pca", StandardScaler())
        ])

        transformers.append((
            "image",
            image_pipeline,
            IMG
        ))

    return ColumnTransformer(
        transformers,
        remainder="drop"
    )


def classifiers():

    return {
        "LogisticRegression": LogisticRegression(
            C=0.1,
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED
        ),

        "SVM": SVC(
            C=1.0,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=SEED
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ),

        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=5,
            random_state=SEED
        )
    }


def regressors():

    return {
        "Ridge": Ridge(alpha=10.0),

        "SVR": SVR(
            kernel="rbf",
            C=10,
            epsilon=3
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=5,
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
        )
    }


def classification_metrics(y, score):

    pred = (score >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(y, pred, average="macro")
        ),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(
            average_precision_score(y, score)
        ),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def regression_metrics(y, pred):

    y = np.asarray(y)
    pred = np.asarray(pred)

    error = np.abs(y - pred)

    return {
        "MAE_hours": float(
            mean_absolute_error(y, pred)
        ),
        "RMSE_hours": float(
            np.sqrt(mean_squared_error(y, pred))
        ),
        "R2": float(r2_score(y, pred)),
        "Bias_hours": float(np.mean(pred - y)),
        "Within_6h_pct": float(
            np.mean(error <= 6) * 100
        ),
        "Within_12h_pct": float(
            np.mean(error <= 12) * 100
        ),
        "Within_24h_pct": float(
            np.mean(error <= 24) * 100
        )
    }


def run_task(task, physical, target):

    print("\n" + "=" * 60)
    print("TASK:", task.upper())
    print("=" * 60)

    task_out = OUT / task
    task_out.mkdir(exist_ok=True)

    data = load_task(task, physical, target)

    train = data["train"]
    val = data["val"]
    test = data["test"]

    y_train = train[target]
    y_val = val[target]
    y_test = test[target]

    classification = task == "impact"

    if classification:
        for part in [train, val, test]:
            assert part[target].nunique() == 2

    validation_rows = []
    test_rows = []

    predictions = test[["event_id", target]].copy()

    for mode in ["physical", "image", "fusion"]:

        print("\n==========", mode.upper(), "==========")

        models = (
            classifiers()
            if classification
            else regressors()
        )

        best_model = None
        best_name = None
        best_key = None
        best_metrics = None

        for name, estimator in models.items():

            pipeline = Pipeline([
                (
                    "preprocess",
                    make_preprocessor(
                        mode, physical, len(train)
                    )
                ),
                ("model", estimator)
            ])

            pipeline.fit(train, y_train)

            if classification:

                score = pipeline.predict_proba(val)[:, 1]

                metrics = classification_metrics(
                    y_val, score
                )

                key = (
                    metrics["balanced_accuracy"],
                    metrics["roc_auc"]
                )

            else:

                pred = np.maximum(
                    pipeline.predict(val), 0
                )

                metrics = regression_metrics(
                    y_val, pred
                )

                key = (-metrics["MAE_hours"],)

            validation_rows.append({
                "mode": mode,
                "model": name,
                **metrics
            })

            print(
                name,
                json.dumps(metrics),
                flush=True
            )

            if best_key is None or key > best_key:

                best_key = key
                best_name = name
                best_model = pipeline
                best_metrics = metrics

        print("Selected:", best_name)

        if classification:

            score = best_model.predict_proba(test)[:, 1]

            metrics = classification_metrics(
                y_test, score
            )

            predictions[f"{mode}_score"] = score

            predictions[f"{mode}_prediction"] = (
                score >= 0.5
            ).astype(int)

            report = classification_report(
                y_test,
                predictions[f"{mode}_prediction"],
                labels=[0, 1],
                target_names=[
                    "Weak_Non_Impact",
                    "Linked_Earth_Shock"
                ],
                zero_division=0
            )

            (task_out / f"{mode}_report.txt").write_text(
                report
            )

        else:

            pred = np.maximum(
                best_model.predict(test), 0
            )

            metrics = regression_metrics(
                y_test, pred
            )

            predictions[f"{mode}_prediction"] = pred

            predictions[f"{mode}_absolute_error"] = (
                np.abs(pred - y_test.to_numpy())
            )

        test_rows.append({
            "mode": mode,
            "model": best_name,
            **metrics
        })

        joblib.dump({
            "pipeline": best_model,
            "model_name": best_name,
            "mode": mode,
            "physical_features": physical,
            "image_features": IMG,
            "target": target,
            "validation_metrics": best_metrics,
            "test_metrics": metrics,
            "experiment_type": "retrospective",
            "threshold": 0.5 if classification else None
        }, task_out / f"best_{mode}.joblib")

    # Simple baseline on the identical test subset.

    if classification:

        majority = int(y_train.mode().iloc[0])

        baseline = classification_metrics(
            y_test,
            np.full(len(test), majority, dtype=float)
        )

        test_rows.append({
            "mode": "baseline",
            "model": "MajorityClass",
            **baseline
        })

    else:

        median = float(y_train.median())

        baseline = regression_metrics(
            y_test,
            np.full(len(test), median)
        )

        test_rows.append({
            "mode": "baseline",
            "model": "TrainingMedian",
            **baseline
        })

        # Physics-based propagation baseline.

        distance = 149597870.7 - 21.5 * 695700

        pred = distance / test.speed_kms.to_numpy() / 3600

        test_rows.append({
            "mode": "baseline",
            "model": "ConstantVelocity",
            **regression_metrics(y_test, pred)
        })

    validation_df = pd.DataFrame(validation_rows)
    test_df = pd.DataFrame(test_rows)

    validation_df.to_csv(
        task_out / "validation_comparison.csv",
        index=False
    )

    test_df.to_csv(
        task_out / "ablation_results.csv",
        index=False
    )

    predictions.to_csv(
        task_out / "test_predictions.csv",
        index=False
    )

    # Select the final input modality using validation only.

    if classification:

        selected = validation_df.sort_values(
            ["balanced_accuracy", "roc_auc"],
            ascending=False
        ).iloc[0]

    else:

        selected = validation_df.sort_values(
            "MAE_hours"
        ).iloc[0]

    selected_mode = str(selected["mode"])

    bundle = joblib.load(
        task_out / f"best_{selected_mode}.joblib"
    )

    joblib.dump(
        bundle,
        task_out / "best_model.joblib"
    )

    summary = {
        "task": task,
        "selected_mode": selected_mode,
        "selected_model": bundle["model_name"],
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "validation_metrics": bundle["validation_metrics"],
        "test_metrics": bundle["test_metrics"],
        "experiment_type": "retrospective"
    }

    (task_out / "final_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== ABLATION RESULTS ==========")
    print(test_df.round(4).to_string(index=False))

    print("\n========== FINAL SELECTION ==========")
    print(json.dumps(summary, indent=2))

    return summary


impact = run_task(
    "impact",
    IMPACT_PHYS,
    "impact_label"
)

arrival = run_task(
    "arrival",
    ARRIVAL_PHYS,
    "transit_from_21_5_hours"
)

(OUT / "final_summary.json").write_text(
    json.dumps({
        "impact": impact,
        "arrival": arrival
    }, indent=2)
)

print("\nALL MULTIMODAL EXPERIMENTS COMPLETED")
print("Saved to:", OUT)
