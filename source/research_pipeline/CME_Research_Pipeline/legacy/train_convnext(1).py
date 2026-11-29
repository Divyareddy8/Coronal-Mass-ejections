"""
CME Deep Learning Classifier — ConvNeXt-Tiny
=============================================
Fine-tunes ConvNeXt-Tiny (pretrained on ImageNet-1K) on the preprocessed
CME images to classify:  Halo | Partial_Halo | Poor | Very_Poor | Unknown

Architecture choice — why ConvNeXt-Tiny?
  • "Modernised" pure-CNN design that matches or beats ViT-S on ImageNet
    while keeping standard conv-based inductive biases (locality, translation
    equivariance) — great for solar images where the CME appears at
    different positions in the annular FOV.
  • Depthwise 7×7 convolutions capture large-scale CME front structure that
    standard 3×3 kernels can miss.
  • LayerNorm + GELU instead of BatchNorm → more stable on small batches.
  • ~28 M params, similar to EfficientNet-B4, but trains faster and more
    predictably due to its simpler architecture.
  • ImageNet weights transfer cleanly; running-difference CME images contain
    enough edge / gradient texture for the features to activate.

Expected directory layout (produced by preprocess.py):
    dataset_prep/
        Halo/
        Partial_Halo/
        Poor/
        Very_Poor/
        Unknown/          ← optional; exclude via EXCLUDE_LABELS

Dependencies:
    pip install torch torchvision scikit-learn matplotlib tqdm

Usage:
    python train_convnext.py               # standard training run
    python train_convnext.py --eval        # load best model and evaluate
"""

import os
import argparse
import random
import time
from collections import Counter

import csv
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
MODEL_OUT       = f"{BASE_WORK}/best_model_convnext.pth"
LOG_CSV         = f"{BASE_WORK}/training_log_convnext.csv"
CONFUSION_PNG   = f"{BASE_WORK}/confusion_matrix_convnext.png"
CURVES_PNG      = f"{BASE_WORK}/training_curves_convnext.png"

IMG_SIZE        = 224            # ConvNeXt-Tiny default input size
BATCH_SIZE      = 32
NUM_EPOCHS      = 15
LR              = 2e-5           # backbone fine-tune lr — ConvNeXt is sensitive
                                 # to large lr; keep it low
LR_HEAD         = 5e-4           # classification head lr
WEIGHT_DECAY    = 1e-2           # ConvNeXt uses stronger weight decay than
                                 # EfficientNet/MobileNet (from the paper)
UNFREEZE_EPOCH  = 5              # unfreeze backbone after this many epochs
PATIENCE        = 7

TRAIN_FRAC      = 0.70
VAL_FRAC        = 0.15
# test frac = 1 - TRAIN_FRAC - VAL_FRAC = 0.15

SEED            = 42
NUM_WORKERS     = 2

EXCLUDE_LABELS  = set()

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
# ConvNeXt was trained with a specific normalisation from ImageNet-1K.
# We use the same stats; pretrained weights expect this range.

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    # ConvNeXt benefits from RandAugment-style augmentation
    transforms.RandAugment(num_ops=2, magnitude=7),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Resize(IMG_SIZE + 32),           # resize slightly larger …
    transforms.RandomCrop(IMG_SIZE),            # … then random crop to IMG_SIZE
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    # Random erasing: randomly zeros out rectangular patches
    # simulates the CME front being partially occluded or noisy
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
])

eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# Dataset helpers
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(data_dir: str, transform):
    full = datasets.ImageFolder(data_dir, transform=transform)
    if EXCLUDE_LABELS:
        exclude_idx = {i for i, name in enumerate(full.classes) if name in EXCLUDE_LABELS}
        keep = [i for i, (_, label) in enumerate(full.samples) if label not in exclude_idx]
        class_names = [c for c in full.classes if c not in EXCLUDE_LABELS]
        return Subset(full, keep), class_names
    return full, full.classes


def stratified_split(dataset, train_frac, val_frac, seed):
    targets = [dataset[i][1] for i in range(len(dataset))]
    idx     = list(range(len(dataset)))

    def _can_stratify(label_list, n_splits=2):
        return all(v >= n_splits for v in Counter(label_list).values())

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
            idx, targets, test_size=1 - train_frac, stratify=None, random_state=seed,
        )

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
            temp_idx, test_size=1 - val_frac_adj, stratify=None, random_state=seed,
        )

    return train_idx, val_idx, test_idx


def make_weighted_sampler(dataset, indices):
    targets = [dataset[i][1] for i in indices]
    counts  = Counter(targets)
    weights = [1.0 / max(counts[t], 1) for t in targets]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model — ConvNeXt-Tiny
# ─────────────────────────────────────────────────────────────────────────────
def build_model(num_classes: int) -> nn.Module:
    """
    ConvNeXt-Tiny with a custom head.

    torchvision ConvNeXt structure:
      model.features   — backbone (7 stages of ConvNeXt blocks)
      model.avgpool    — adaptive avg pool to 1×1
      model.classifier — Sequential:
          [0] LayerNorm2d(768)
          [1] Flatten()
          [2] Linear(768, num_classes)   ← replace [2]

    We keep the LayerNorm + Flatten and replace only the final Linear,
    inserting a projection MLP before the class logits.
    """
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)

    # Freeze entire model initially
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[-1].in_features   # 768 for ConvNeXt-Tiny

    # Replace only the final Linear with a projection head
    # Keep original LayerNorm2d + Flatten at indices [0] and [1]
    model.classifier[-1] = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(p=0.4),
        nn.Linear(256, num_classes),
    )

    return model


def unfreeze_backbone(model: nn.Module, lr_backbone: float, optimizer: optim.Optimizer):
    """Unfreeze features + avgpool; classifier already unfrozen."""
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = True
    optimizer.add_param_group({
        "params": [
            p for n, p in model.named_parameters()
            if "classifier" not in n and p.requires_grad
        ],
        "lr": lr_backbone,
    })
    print(f"  Backbone unfrozen (lr={lr_backbone})")


# ─────────────────────────────────────────────────────────────────────────────
# Training / evaluation loops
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
        # Gradient clipping — ConvNeXt can have large gradient norms early on
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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


@torch.no_grad()
def full_evaluation(model, loader, class_names, device):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="  testing"):
        preds = model(imgs.to(device)).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    print("\n── Classification Report ──────────────────────────")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(
        xticks=range(len(class_names)), yticks=range(len(class_names)),
        xticklabels=class_names, yticklabels=class_names,
        xlabel="Predicted", ylabel="True",
        title="Confusion matrix — ConvNeXt-Tiny — test set",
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
    print("  CME DL Classifier — ConvNeXt-Tiny")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    full_dataset, class_names = load_dataset(DATA_DIR, eval_tf)
    num_classes = len(class_names)
    print(f"\nClasses ({num_classes}): {class_names}")
    print(f"Total images: {len(full_dataset)}")

    all_targets = [full_dataset[i][1] for i in range(len(full_dataset))]
    counts_all  = Counter(all_targets)
    print("Per-class counts:")
    for i, name in enumerate(class_names):
        print(f"  {name:<20} {counts_all[i]:>5}")

    train_idx, val_idx, test_idx = stratified_split(full_dataset, TRAIN_FRAC, VAL_FRAC, SEED)
    print(f"Split → train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    train_counts = Counter(full_dataset[i][1] for i in train_idx)
    missing = [class_names[i] for i in range(num_classes) if train_counts.get(i, 0) == 0]
    if missing:
        print(f"  [warn] Classes with 0 training samples: {missing}")

    train_dataset_aug, _ = load_dataset(DATA_DIR, train_tf)
    train_subset = Subset(train_dataset_aug, train_idx)
    val_subset   = Subset(full_dataset,      val_idx)
    test_subset  = Subset(full_dataset,      test_idx)

    sampler      = make_weighted_sampler(full_dataset, train_idx)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_subset,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_subset,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    model = build_model(num_classes).to(DEVICE)

    if eval_only:
        print(f"\nLoading weights from {MODEL_OUT} …")
        model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
        full_evaluation(model, test_loader, class_names, DEVICE)
        return

    label_counts  = Counter(full_dataset[i][1] for i in train_idx)
    class_weights = torch.tensor(
        [1.0 / max(label_counts.get(i, 1), 1) for i in range(num_classes)],
        dtype=torch.float32,
    ).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    # ^ Label smoothing (0.1) works well with ConvNeXt; reduces overconfidence
    #   on small datasets.

    optimizer = optim.AdamW(
        model.classifier.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY
    )
    # CosineAnnealingLR — handles dynamic param group addition (from unfreeze_backbone)
    # safely because it scales each group's own lr independently.
    # LambdaLR was replaced because it stores one lambda per param group at
    # construction time and raises a ValueError when a new group is added later.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-7
    )

    # Manual warm-up: we will scale the head lr for the first WARMUP_EPOCHS
    # epochs by multiplying the base lr, then let cosine take over.
    WARMUP_EPOCHS = 3

    best_val_acc      = 0.0
    patience_count    = 0
    log_rows          = []
    backbone_unfrozen = False

    print(f"\nTraining for up to {NUM_EPOCHS} epochs …\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        # Manual linear warm-up for the first WARMUP_EPOCHS epochs.
        # Scale ALL param groups so both head and (once unfrozen) backbone
        # benefit from the warm-up ramp-up.
        if epoch <= WARMUP_EPOCHS:
            warmup_scale = epoch / WARMUP_EPOCHS
            for pg in optimizer.param_groups:
                pg["lr"] = pg.get("initial_lr", pg["lr"]) * warmup_scale
        elif epoch == WARMUP_EPOCHS + 1:
            # Snapshot each group's target lr as initial_lr so CosineAnnealingLR
            # can decay from it correctly after warm-up ends.
            for pg in optimizer.param_groups:
                pg.setdefault("initial_lr", pg["lr"])

        if epoch == UNFREEZE_EPOCH + 1 and not backbone_unfrozen:
            unfreeze_backbone(model, LR, optimizer)
            # Register initial_lr for the new backbone param group too
            for pg in optimizer.param_groups:
                pg.setdefault("initial_lr", pg["lr"])
            backbone_unfrozen = True

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)

        # Only step the cosine scheduler after warm-up is complete
        if epoch > WARMUP_EPOCHS:
            scheduler.step()

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )
        log_rows.append([epoch, train_loss, train_acc, val_loss, val_acc])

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

    arr    = np.array(log_rows)
    epochs = arr[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("ConvNeXt-Tiny — Training Curves", fontsize=13)
    axes[0].plot(epochs, arr[:, 1], label="train"); axes[0].plot(epochs, arr[:, 3], label="val")
    axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
    axes[1].plot(epochs, arr[:, 2], label="train"); axes[1].plot(epochs, arr[:, 4], label="val")
    axes[1].set(title="Accuracy", xlabel="epoch"); axes[1].legend()
    plt.tight_layout()
    plt.savefig(CURVES_PNG, dpi=120)
    print(f"\n  Training curves saved → {CURVES_PNG}")

    with open(LOG_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(log_rows)
    print(f"  Training log saved → {LOG_CSV}")

    print(f"\nLoading best weights (val_acc={best_val_acc:.4f}) for test evaluation …")
    model.load_state_dict(torch.load(MODEL_OUT, map_location=DEVICE))
    full_evaluation(model, test_loader, class_names, DEVICE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true",
                        help="Skip training; load best model and evaluate on test set")
    args = parser.parse_args()
    main(eval_only=args.eval)