from pathlib import Path
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torchvision import models, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from train_binary import CMEDataset

BASE = Path("/mnt/divya/CME_Research")
DATA = BASE / "manifests/binary"
OUT = BASE / "checkpoints/binary_resnet18"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    1, 64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

model.fc = nn.Linear(
    model.fc.in_features, 2
)

checkpoint = torch.load(
    OUT / "best_model.pt",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Device:", DEVICE)
print("Best epoch:", checkpoint["epoch"])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def predict(split):

    dataset = CMEDataset(
        DATA / f"{split}.csv",
        transform
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=DEVICE.type == "cuda"
    )

    probabilities = []
    targets = []

    with torch.inference_mode():

        for step, (x, y) in enumerate(loader, 1):

            x = x.to(DEVICE)

            logits = model(x)

            probs = torch.softmax(
                logits, dim=1
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy()
            )

            targets.extend(y.numpy())

            if step % 20 == 0:
                print(
                    split,
                    step,
                    "/",
                    len(loader),
                    flush=True
                )

    return (
        np.asarray(targets),
        np.asarray(probabilities),
        dataset.df.copy()
    )

def metrics(y, p, threshold):

    pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(
                y, pred,
                average="macro",
                zero_division=0
            )
        ),
        "cme_precision": float(
            precision_score(
                y, pred, zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y, pred, zero_division=0
            )
        ),
        "specificity": float(
            tn / max(tn + fp, 1)
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "cme_average_precision": float(
            average_precision_score(y, p)
        ),
        "non_cme_average_precision": float(
            average_precision_score(1-y, 1-p)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

# Validation predictions
yv, pv, val_df = predict("val")

# Threshold optimization on validation only
fpr, tpr, thresholds = roc_curve(yv, pv)

valid = np.isfinite(thresholds)

fpr = fpr[valid]
tpr = tpr[valid]
thresholds = thresholds[valid]

best_index = np.argmax(tpr - fpr)

best_threshold = float(
    thresholds[best_index]
)

print("\n========== VALIDATION ==========")

print(json.dumps(
    metrics(yv, pv, 0.5),
    indent=4
))

print("\nSelected threshold:", best_threshold)

print(json.dumps(
    metrics(yv, pv, best_threshold),
    indent=4
))

# Test evaluation
yt, pt, test_df = predict("test")

default_results = metrics(
    yt, pt, 0.5
)

optimized_results = metrics(
    yt, pt, best_threshold
)

print("\n========== DEFAULT TEST ==========")
print(json.dumps(default_results, indent=4))

print("\n========== OPTIMIZED TEST ==========")
print(json.dumps(optimized_results, indent=4))

pred = (
    pt >= best_threshold
).astype(int)

print(classification_report(
    yt,
    pred,
    labels=[0, 1],
    target_names=["Non_CME", "CME"],
    zero_division=0
))

val_df["cme_probability"] = pv

val_df.to_csv(
    OUT / "validation_probabilities.csv",
    index=False
)

test_df["cme_probability"] = pt
test_df["default_prediction"] = (
    pt >= 0.5
).astype(int)

test_df["optimized_prediction"] = pred

test_df.to_csv(
    OUT / "test_probabilities.csv",
    index=False
)

results = {
    "best_epoch": int(checkpoint["epoch"]),
    "selected_threshold": best_threshold,
    "validation": metrics(
        yv, pv, best_threshold
    ),
    "default_test": default_results,
    "optimized_test": optimized_results
}

with open(
    OUT / "final_metrics.json", "w"
) as f:
    json.dump(results, f, indent=4)

print("\nResults saved:", OUT)
