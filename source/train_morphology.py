import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE = Path("/mnt/divya/CME_Research")
DATA = BASE / "manifests/training"
OUT = BASE / "checkpoints/morphology_resnet18"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-4
NUM_WORKERS = 4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "Narrow_nonhalo",
    "Wide_nonhalo",
    "Halo"
]

with open(DATA / "dataset_config.json") as f:
    config = json.load(f)

class CMEDataset(Dataset):

    def __init__(self, csv_path, transform):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        with Image.open(row.image_path) as im:
            image = im.convert("L")

        image = self.transform(image)

        return image, int(row.class_id)

def evaluate(model, loader, criterion):

    model.eval()

    predictions = []
    targets = []
    total_loss = 0.0

    with torch.no_grad():
        for x, y in loader:

            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(x)
                loss = criterion(logits, y)

            pred = logits.argmax(dim=1)

            total_loss += loss.item() * x.size(0)

            predictions.extend(pred.cpu().tolist())
            targets.extend(y.cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets, predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0
        ),
        "targets": targets,
        "predictions": predictions
    }

def main():

    print("Device:", DEVICE, flush=True)

    if DEVICE.type == "cuda":
        print(
            "GPU:", torch.cuda.get_device_name(0),
            flush=True
        )

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    train_ds = CMEDataset(
        DATA / "train.csv", train_transform
    )

    val_ds = CMEDataset(
        DATA / "val.csv", eval_transform
    )

    test_ds = CMEDataset(
        DATA / "test.csv", eval_transform
    )

    loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE.type == "cuda"
    }

    train_loader = DataLoader(
        train_ds, shuffle=True, **loader_args
    )

    val_loader = DataLoader(
        val_ds, shuffle=False, **loader_args
    )

    test_loader = DataLoader(
        test_ds, shuffle=False, **loader_args
    )

    model = models.resnet18(weights=None)

    # Running differences are grayscale.
    model.conv1 = nn.Conv2d(
        1, 64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    model.fc = nn.Linear(
        model.fc.in_features, 3
    )

    model = model.to(DEVICE)

    weights = torch.tensor(
        config["class_weights"],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda"
    )

    best_f1 = -1.0
    history = []

    print("Train images:", len(train_ds))
    print("Validation images:", len(val_ds))
    print("Test images:", len(test_ds))
    print("Class weights:", weights.tolist())

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for step, (x, y) in enumerate(train_loader, 1):

            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * x.size(0)

            correct += (
                logits.argmax(1) == y
            ).sum().item()

            total += y.size(0)

            if step % 100 == 0:
                print(
                    f"Epoch {epoch}/{EPOCHS} "
                    f"Batch {step}/{len(train_loader)} "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

        val = evaluate(
            model, val_loader, criterion
        )

        record = {
            "epoch": epoch,
            "train_loss": total_loss / total,
            "train_accuracy": correct / total,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"]
        }

        history.append(record)

        pd.DataFrame(history).to_csv(
            OUT / "training_history.csv",
            index=False
        )

        print(
            f"\nEpoch {epoch}/{EPOCHS} "
            f"Train Loss={record['train_loss']:.4f} "
            f"Train Acc={record['train_accuracy']:.4f} "
            f"Val Acc={val['accuracy']:.4f} "
            f"Val Macro F1={val['macro_f1']:.4f}",
            flush=True
        )

        scheduler.step()

        if val["macro_f1"] > best_f1:

            best_f1 = val["macro_f1"]

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "macro_f1": float(best_f1),
                "classes": CLASSES
            }, OUT / "best_model.pt")

            print("Saved best model", flush=True)

        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch
        }, OUT / "last_model.pt")

    checkpoint = torch.load(
        OUT / "best_model.pt",
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    test = evaluate(
        model, test_loader, criterion
    )

    report = classification_report(
        test["targets"],
        test["predictions"],
        labels=[0, 1, 2],
        target_names=CLASSES,
        zero_division=0
    )

    cm = confusion_matrix(
        test["targets"],
        test["predictions"],
        labels=[0, 1, 2]
    )

    print("\n========== TEST RESULTS ==========")
    print("Accuracy:", test["accuracy"])
    print("Macro F1:", test["macro_f1"])
    print(report)
    print("Confusion matrix:\n", cm)

    pd.DataFrame(
        cm, index=CLASSES, columns=CLASSES
    ).to_csv(OUT / "confusion_matrix.csv")

    with open(OUT / "test_report.txt", "w") as f:
        f.write(f"Accuracy: {test['accuracy']}\n")
        f.write(f"Macro F1: {test['macro_f1']}\n\n")
        f.write(report)

    test_df = test_ds.df.copy()
    test_df["predicted_class"] = test["predictions"]

    test_df.to_csv(
        OUT / "test_predictions.csv", index=False
    )

    print("\nAll results saved to:", OUT)

if __name__ == "__main__":
    main()
