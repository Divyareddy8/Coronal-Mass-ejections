"""
CME Deep Learning Classifier
==============================
Fine-tunes EfficientNet-B2 (pretrained on ImageNet) on the preprocessed
CME images to classify:  Halo | Partial_Halo | Poor | Very_Poor | Unknown

Architecture choice — why EfficientNet-B2?
  • Pretrained visual features generalise well even to grayscale-like images.
  • B2 is small enough to train on a CPU or a single GPU without much RAM.
  • Running-difference images look like natural-image edges, so ImageNet
    weights transfer reasonably well.

Expected directory layout (produced by preprocess.py):
    dataset_prep/
        Halo/
        Partial_Halo/
        Poor/
        Very_Poor/
        Unknown/          ← optional; you may exclude it

Dependencies:
    pip install torch torchvision scikit-learn matplotlib tqdm

Usage:
    python train.py               # standard training run
    python train.py --eval        # load best_model.pth and evaluate on test set
"""

import os
import argparse
import random
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from torchvision import datasets, models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_WORK = "/kaggle/working"

DATA_DIR        = f"{BASE_WORK}/dataset_prep"
MODEL_OUT       = f"{BASE_WORK}/best_model.pth"
LOG_CSV         = f"{BASE_WORK}/training_log.csv"
CONFUSION_PNG   = f"{BASE_WORK}/confusion_matrix.png"

IMG_SIZE        = 224            # must match preprocess.py MODEL_SIZE
BATCH_SIZE      = 32
NUM_EPOCHS      = 10
LR              = 1e-4           # learning rate for unfrozen layers
LR_HEAD         = 1e-3           # learning rate for the classification head
WEIGHT_DECAY    = 1e-4
UNFREEZE_EPOCH  = 5              # start fine-tuning backbone after this epoch
PATIENCE        = 7              # early stopping patience

TRAIN_FRAC      = 0.70
VAL_FRAC        = 0.15
# test frac = 1 - TRAIN_FRAC - VAL_FRAC = 0.15

SEED            = 42
NUM_WORKERS     = 2              # dataloader workers; set 0 on Windows

# Exclude these labels from training (e.g. low-confidence ones)
EXCLUDE_LABELS  = set()          # e.g. {"Unknown"}

DEVICE = torch.device(
    "cuda"  if torch.cuda.is_available()  else
    "mps"   if torch.backends.mps.is_available() else
    "cpu"
)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────
# The preprocessed images are grayscale-like (single-channel info spread across
# RGB channels via JPEG save).  We replicate to 3 channels and apply standard
# ImageNet normalisation so the pretrained weights activate correctly.

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),   # ensure 3-ch
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(data_dir: str, transform):
    """
    Load full ImageFolder dataset, excluding unwanted labels.
    Returns (dataset, class_names).
    """
    full = datasets.ImageFolder(data_dir, transform=transform)

    if EXCLUDE_LABELS:
        # filter out unwanted class indices
        exclude_idx = {
            i for i, name in enumerate(full.classes)
            if name in EXCLUDE_LABELS
        }
        keep = [
            i for i, (_, label) in enumerate(full.samples)
            if label not in exclude_idx
        ]
        # remap class names
        class_names = [c for c in full.classes if c not in EXCLUDE_LABELS]
        return Subset(full, keep), class_names

    return full, full.classes


def stratified_split(dataset, train_frac, val_frac, seed):
    """
    Returns (train_indices, val_indices, test_indices) with stratified
    sampling where possible.

    Crash-proofing for tiny / heavily imbalanced classes (e.g. Halo=4):
      • First split (train vs temp) uses stratify when every class has ≥2
        members — otherwise falls back to plain random split.
      • Second split (val vs test) checks the temp subset independently and
        drops stratification for that stage when any class would have <2
        members there.
      • A bare except catches any remaining sklearn edge-cases and retries
        without stratification so training never aborts.
    """
    targets = [dataset[i][1] for i in range(len(dataset))]
    idx     = list(range(len(dataset)))

    # ── helpers ──────────────────────────────────────────────────────────────
    def _can_stratify(label_list, n_splits=2):
        """True iff every class has at least n_splits members."""
        return all(v >= n_splits for v in Counter(label_list).values())

    # ── First split: train vs temp ────────────────────────────────────────────
    try:
        train_idx, temp_idx, _, temp_targets = train_test_split(
            idx, targets,
            test_size=1 - train_frac,
            stratify=targets if _can_stratify(targets) else None,
            random_state=seed,
        )
    except ValueError:
        print("  [warn] First stratified split failed — using random split.")
        train_idx, temp_idx, _, temp_targets = train_test_split(
            idx, targets,
            test_size=1 - train_frac,
            stratify=None,
            random_state=seed,
        )

    # ── Second split: val vs test ─────────────────────────────────────────────
    val_frac_adj = val_frac / (1 - train_frac)

    try:
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1 - val_frac_adj,
            stratify=temp_targets if _can_stratify(temp_targets) else None,
            random_state=seed,
        )
    except ValueError:
        print("  [warn] Second stratified split failed — using random split.")
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1 - val_frac_adj,
            stratify=None,
            random_state=seed,
        )

    return train_idx, val_idx, test_idx


def make_weighted_sampler(dataset, indices):
    """
    Returns a WeightedRandomSampler that over-samples minority classes,
    so every epoch sees roughly equal examples per class.
    Handles the edge case where a class has 0 training samples by
    assigning weight 0 (it simply won't be sampled).
    """
    targets = [dataset[i][1] for i in indices]
    counts  = Counter(targets)
    weights = [1.0 / max(counts[t], 1) for t in targets]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> nn.Module:
    """
    EfficientNet-B2 with a custom head.
    Backbone is frozen initially; unfreezing happens in training loop.
    """
    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )

    return model


def unfreeze_backbone(model: nn.Module, lr_backbone: float, optimizer: optim.Optimizer):
    """Unfreeze all backbone layers and add them to the optimizer."""
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = True
    # Add backbone params to optimizer at a lower LR
    optimizer.add_param_group({"params": [
        p for n, p in model.named_parameters()
        if "classifier" not in n and p.requires_grad
    ], "lr": lr_backbone})
    print(f"  Backbone unfrozen (lr={lr_backbone})")


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in tqdm(loader, desc="   eval", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)

        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Test / Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def full_evaluation(model, loader, class_names, device):
    model.eval()
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  testing"):
        imgs = imgs.to(device)
        preds = model(imgs).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    print("\n── Classification Report ──────────────────────────")
    # zero_division=0 prevents warnings when a class has no predictions
    print(classification_report(
        all_labels, all_preds,
        target_names=class_names,
        zero_division=0,
    ))

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion matrix — test set",
    )
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(CONFUSION_PNG, dpi=120)
    print(f"  Confusion matrix saved → {CONFUSION_PNG}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main(eval_only: bool = False):
    seed_everything(SEED)
    print("=" * 60)
    print("  CME DL Classifier — EfficientNet-B2")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    # ── Load dataset ──────────────────────────────────────────────────────────
    full_dataset, class_names = load_dataset(DATA_DIR, eval_tf)
    num_classes = len(class_names)
    print(f"\nClasses ({num_classes}): {class_names}")
    print(f"Total images: {len(full_dataset)}")

    # Print per-class counts so imbalance is visible upfront
    all_targets = [full_dataset[i][1] for i in range(len(full_dataset))]
    counts_all  = Counter(all_targets)
    print("Per-class counts:")
    for i, name in enumerate(class_names):
        print(f"  {name:<20} {counts_all[i]:>5}")

    # ── Split ─────────────────────────────────────────────────────────────────
    train_idx, val_idx, test_idx = stratified_split(
        full_dataset, TRAIN_FRAC, VAL_FRAC, SEED
    )
    print(f"Split → train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    # Warn about tiny splits (any class with 0 samples in train)
    train_counts = Counter(full_dataset[i][1] for i in train_idx)
    missing_in_train = [class_names[i] for i in range(num_classes) if train_counts.get(i, 0) == 0]
    if missing_in_train:
        print(f"  [warn] These classes have 0 training samples: {missing_in_train}")
        print("         Consider collecting more data or removing them via EXCLUDE_LABELS.")

    # Apply augmentation transform only to train split
    train_dataset_aug, _ = load_dataset(DATA_DIR, train_tf)
    train_subset = Subset(train_dataset_aug, train_idx)
    val_subset   = Subset(full_dataset,      val_idx)
    test_subset  = Subset(full_dataset,      test_idx)

    sampler = make_weighted_sampler(full_dataset, train_idx)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=NUM_WORKERS,
                              pin_memory=True)
    val_loader   = DataLoader(val_subset,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True)
    test_loader  = DataLoader(test_subset,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(num_classes).to(DEVICE)

    if eval_only:
        print(f"\nLoading weights from {MODEL_OUT} …")
        model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
        full_evaluation(model, test_loader, class_names, DEVICE)
        return

    # ── Loss & Optimizer ──────────────────────────────────────────────────────
    # Class weights to handle imbalance further (complement the sampler).
    # Use max(..., 1) to guard against a class that ended up with 0 train samples.
    label_counts = Counter(full_dataset[i][1] for i in train_idx)
    class_weights = torch.tensor(
        [1.0 / max(label_counts.get(i, 1), 1) for i in range(num_classes)],
        dtype=torch.float32,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(
        model.classifier.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # ── Training ──────────────────────────────────────────────────────────────
    best_val_acc   = 0.0
    patience_count = 0
    log_rows       = []
    backbone_unfrozen = False

    print(f"\nTraining for up to {NUM_EPOCHS} epochs …\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        # Unfreeze backbone after UNFREEZE_EPOCH epochs
        if epoch == UNFREEZE_EPOCH + 1 and not backbone_unfrozen:
            unfreeze_backbone(model, LR, optimizer)
            backbone_unfrozen = True

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc     = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_acc)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )
        log_rows.append([epoch, train_loss, train_acc, val_loss, val_acc])

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            patience_count = 0
            torch.save(model.state_dict(), MODEL_OUT)
            print(f"    ✓ New best val acc: {val_acc:.4f}  (saved)")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping triggered (patience={PATIENCE})")
                break

    # ── Training curve ────────────────────────────────────────────────────────
    arr    = np.array(log_rows)
    epochs = arr[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, arr[:, 1], label="train"); axes[0].plot(epochs, arr[:, 3], label="val")
    axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
    axes[1].plot(epochs, arr[:, 2], label="train"); axes[1].plot(epochs, arr[:, 4], label="val")
    axes[1].set(title="Accuracy", xlabel="epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=120)
    print("\n  Training curves saved → training_curves.png")

    # Save log
    import csv
    with open(LOG_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(log_rows)
    print(f"  Training log saved → {LOG_CSV}")

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\nLoading best weights (val_acc={best_val_acc:.4f}) for test evaluation …")
    model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
    full_evaluation(model, test_loader, class_names, DEVICE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true",
                        help="Skip training; load best_model.pth and evaluate on test set")
    args = parser.parse_args()
    main(eval_only=args.eval)