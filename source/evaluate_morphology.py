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
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

from train_morphology import CMEDataset

BASE = Path("/mnt/divya/CME_Research")
DATA = BASE / "manifests/training"
OUT = BASE / "checkpoints/morphology_resnet18"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "Narrow_nonhalo",
    "Wide_nonhalo",
    "Halo"
]

print("Device:", DEVICE)

# Reconstruct the trained architecture
model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    1, 64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

model.fc = nn.Linear(model.fc.in_features, 3)

# Load our own trusted checkpoint
checkpoint = torch.load(
    OUT / "best_model.pt",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Best epoch:", checkpoint["epoch"])
print("Best validation F1:", checkpoint["macro_f1"])

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

test_ds = CMEDataset(
    DATA / "test.csv",
    transform
)

loader = DataLoader(
    test_ds,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=DEVICE.type == "cuda"
)

targets = []
probabilities = []

with torch.inference_mode():
    for step, (x, y) in enumerate(loader, 1):

        x = x.to(DEVICE)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)

        probabilities.extend(
            probs.cpu().numpy()
        )

        targets.extend(y.numpy())

        if step % 20 == 0:
            print(
                f"Evaluated {step}/{len(loader)} batches",
                flush=True
            )

probabilities = np.asarray(probabilities)
targets = np.asarray(targets)
predictions = probabilities.argmax(axis=1)

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0
            )
        )
    }

# Image-level evaluation
image_metrics = calculate_metrics(
    targets, predictions
)

image_report = classification_report(
    targets,
    predictions,
    labels=[0, 1, 2],
    target_names=CLASSES,
    zero_division=0
)

image_cm = confusion_matrix(
    targets,
    predictions,
    labels=[0, 1, 2]
)

print("\n========== IMAGE-LEVEL RESULTS ==========")
print(json.dumps(image_metrics, indent=4))
print(image_report)
print("Confusion matrix:\n", image_cm)

# Save individual image predictions
df = test_ds.df.copy()

df["predicted_class"] = predictions

for i, name in enumerate(CLASSES):
    df["prob_" + name] = probabilities[:, i]

df.to_csv(
    OUT / "test_predictions.csv",
    index=False
)

pd.DataFrame(
    image_cm,
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "confusion_matrix.csv")

# Event-level evaluation
# Aggregate predictions across images of the same CME
prob_cols = [
    "prob_" + c for c in CLASSES
]

assert (
    df.groupby("event_id")["class_id"].nunique() == 1
).all()

event_df = df.groupby("event_id").agg({
    "class_id": "first",
    **{c: "mean" for c in prob_cols}
}).reset_index()

event_df["predicted_class"] = (
    event_df[prob_cols].to_numpy().argmax(axis=1)
)

event_metrics = calculate_metrics(
    event_df["class_id"],
    event_df["predicted_class"]
)

event_report = classification_report(
    event_df["class_id"],
    event_df["predicted_class"],
    labels=[0, 1, 2],
    target_names=CLASSES,
    zero_division=0
)

event_cm = confusion_matrix(
    event_df["class_id"],
    event_df["predicted_class"],
    labels=[0, 1, 2]
)

print("\n========== EVENT-LEVEL RESULTS ==========")
print("Distinct events:", len(event_df))
print(json.dumps(event_metrics, indent=4))
print(event_report)
print("Confusion matrix:\n", event_cm)

event_df.to_csv(
    OUT / "event_predictions.csv",
    index=False
)

pd.DataFrame(
    event_cm,
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "event_confusion_matrix.csv")

# Majority-class baseline
baseline = calculate_metrics(
    targets,
    np.zeros_like(targets)
)

print("\n========== MAJORITY CLASS BASELINE ==========")
print(json.dumps(baseline, indent=4))

results = {
    "best_epoch": int(checkpoint["epoch"]),
    "best_validation_macro_f1": float(
        checkpoint["macro_f1"]
    ),
    "image_level": image_metrics,
    "event_level": event_metrics,
    "majority_baseline": baseline
}

with open(OUT / "final_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

with open(OUT / "test_report.txt", "w") as f:
    f.write(json.dumps(results, indent=4))
    f.write("\n\nIMAGE LEVEL\n")
    f.write(image_report)
    f.write("\n\nEVENT LEVEL\n")
    f.write(event_report)

print("\nAll evaluation results saved to:", OUT)
