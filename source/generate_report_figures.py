from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

BASE = Path("/mnt/divya/CME_Research")
MAN = BASE / "manifests"
CK = BASE / "checkpoints"

OUT = BASE / "report_material"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 120
})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(
        FIG / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", name)


# ==========================================
# 1. Historical CME distribution
# ==========================================

catalog = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

catalog["year"] = pd.to_datetime(
    catalog.onset,
    utc=True,
    errors="coerce"
).dt.year

yearly = catalog.groupby("year").size()

fig, ax = plt.subplots(figsize=(13, 5))

ax.bar(yearly.index, yearly.values)
ax.set_title("Historical CME Catalog Distribution")
ax.set_xlabel("Year")
ax.set_ylabel("Number of CME events")
ax.grid(axis="y", alpha=0.25)

save(fig, "01_historical_cme_distribution.png")


# ==========================================
# 2. Morphology distribution
# ==========================================

counts = catalog.morphology.value_counts()

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(counts.index, counts.values)
ax.bar_label(bars, padding=4)
ax.set_title("CME Morphology Distribution")
ax.set_ylabel("Catalog events")
ax.margins(y=0.15)

save(fig, "02_morphology_distribution.png")


# ==========================================
# 3. Real CME morphology image examples
# ==========================================

labels = pd.read_csv(
    MAN / "expanded_image_labels.csv"
)

labels = labels[
    labels.status == "single_event_candidate"
].copy()

classes = [
    "Narrow_nonhalo",
    "Wide_nonhalo",
    "Halo"
]

fig, axes = plt.subplots(
    3, 4, figsize=(13, 10)
)

for i, cls in enumerate(classes):

    subset = labels[
        labels.label == cls
    ].drop_duplicates("event_id")

    sample = subset.sample(
        min(4, len(subset)),
        random_state=42
    )

    for j, ax in enumerate(axes[i]):

        ax.axis("off")

        if j >= len(sample):
            continue

        row = sample.iloc[j]

        with Image.open(row.image_path) as img:
            ax.imshow(img.convert("L"), cmap="gray")

        ax.set_title(
            cls.replace("_", " ")
            + "\n"
            + str(row.timestamp)[:16],
            fontsize=10
        )

fig.suptitle(
    "Catalog-Associated CME Morphology Examples",
    fontsize=15
)

save(fig, "03_cme_morphology_examples.png")


# ==========================================
# 4. Raw observations and running difference
# ==========================================

index = pd.read_csv(
    BASE / "processed/cme_embeddings/"
    "image_embedding_index.csv"
)

event_id = "2023-02-17T20:23:00-CME-001"

event_images = index[
    index.donki_event_id == event_id
].sort_values("timestamp")

raw_root = BASE / "processed/c2_jpg"

raw_map = {}

for p in sorted(raw_root.glob("*.jpg")):
    raw_map.setdefault(p.name[:13], p)

examples = []

for _, row in event_images.iterrows():

    t1 = pd.to_datetime(
        row.previous_time, utc=True
    ).strftime("%Y%m%d_%H%M")

    t2 = pd.to_datetime(
        row.timestamp, utc=True
    ).strftime("%Y%m%d_%H%M")

    if t1 in raw_map and t2 in raw_map:
        examples.append((
            raw_map[t1],
            raw_map[t2],
            row.image_path,
            t1,
            t2
        ))

if examples:

    examples = examples[:3]

    fig, axes = plt.subplots(
        len(examples), 3,
        figsize=(11, 3.8 * len(examples)),
        squeeze=False
    )

    for i, (a, b, d, t1, t2) in enumerate(examples):

        for j, (path, title) in enumerate([
            (a, "Previous observation\n" + t1),
            (b, "Current observation\n" + t2),
            (d, "Running difference")
        ]):

            with Image.open(path) as img:
                axes[i, j].imshow(
                    img.convert("L"),
                    cmap="gray"
                )

            axes[i, j].set_title(title)
            axes[i, j].axis("off")

    save(fig, "04_running_difference_examples.png")

else:
    print("Skipped raw-image comparison: no matching files")


# ==========================================
# 5. Chronological dataset splits
# ==========================================

tasks = {
    "Morphology": MAN / "training",
    "Binary detection": MAN / "binary",
    "Impact": MAN / "impact/training",
    "Arrival": MAN / "impact/arrival_training",
    "Fusion impact": MAN / "fusion/impact",
    "Fusion arrival": MAN / "fusion/arrival"
}

rows = []

for name, folder in tasks.items():

    for split in ["train", "val", "test"]:

        path = folder / f"{split}.csv"

        if path.exists():
            rows.append({
                "task": name,
                "split": split,
                "samples": len(pd.read_csv(path))
            })

splits = pd.DataFrame(rows)

splits.to_csv(
    OUT / "dataset_split_counts.csv",
    index=False
)

for names, filename in [
    (
        ["Morphology", "Binary detection"],
        "05_image_dataset_splits.png"
    ),
    (
        ["Impact", "Arrival", "Fusion impact", "Fusion arrival"],
        "06_event_dataset_splits.png"
    )
]:

    table = splits[
        splits.task.isin(names)
    ].pivot(
        index="task",
        columns="split",
        values="samples"
    ).reindex(columns=["train", "val", "test"])

    ax = table.plot.bar(figsize=(10, 5))
    ax.set_title("Chronological Dataset Splits")
    ax.set_ylabel("Number of samples")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)

    save(ax.figure, filename)


# ==========================================
# 6. CNN training curves
# ==========================================

for folder, title, number in [
    ("binary_resnet18", "Binary CME Detection", "07"),
    ("morphology_resnet18", "CME Morphology", "08")
]:

    path = CK / folder / "training_history.csv"

    if not path.exists():
        print("Missing:", path)
        continue

    df = pd.read_csv(path)

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.5)
    )

    axes[0].plot(
        df.epoch, df.train_loss,
        label="Training"
    )

    axes[0].plot(
        df.epoch, df.val_loss,
        label="Validation"
    )

    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(
        df.epoch, df.train_accuracy,
        label="Training"
    )

    axes[1].plot(
        df.epoch, df.val_accuracy,
        label="Validation"
    )

    axes[1].set_title("Accuracy")
    axes[1].legend()

    axes[2].plot(
        df.epoch, df.val_macro_f1
    )

    best = df.loc[df.val_macro_f1.idxmax()]

    axes[2].axvline(
        best.epoch,
        linestyle="--",
        label="Best checkpoint"
    )

    axes[2].set_title("Validation Macro-F1")
    axes[2].legend()

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)

    fig.suptitle(title)

    save(fig, f"{number}_{folder}_training.png")


# ==========================================
# 7. Confusion matrices
# ==========================================

def confusion_plot(matrix, names, title, filename):

    matrix = np.asarray(matrix, dtype=int)

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax)

    for i in range(len(names)):
        for j in range(len(names)):

            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max()/2
                    else "black"
                ),
                fontsize=13
            )

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))

    ax.set_xticklabels(names)
    ax.set_yticklabels(names)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Reference label")
    ax.set_title(title)

    save(fig, filename)


confusion_plot(
    [[55, 125], [419, 2185]],
    ["Non-CME", "CME"],
    "Binary Detection: Validation-Selected Threshold",
    "09_binary_confusion_matrix.png"
)

confusion_plot(
    [[1545, 406, 83],
     [91, 219, 36],
     [19, 51, 154]],
    ["Narrow", "Wide", "Halo"],
    "Morphology: Image-Level Test Results",
    "10_morphology_image_confusion.png"
)

confusion_plot(
    [[362, 65, 12],
     [17, 49, 6],
     [5, 10, 30]],
    ["Narrow", "Wide", "Halo"],
    "Morphology: Event-Level Test Results",
    "11_morphology_event_confusion.png"
)

confusion_plot(
    [[5, 3], [2, 88]],
    ["Weak negative", "Earth shock"],
    "Physical Earth-Shock Association Model",
    "12_impact_confusion_matrix.png"
)


# ==========================================
# 8. Existing multimodal ablation figures
# ==========================================

for p in (CK / "multimodal/figures").glob("*.png"):

    shutil.copy2(p, FIG / p.name)

    print("Copied:", p.name)


# ==========================================
# 9. Actual vs predicted transit times
# ==========================================

df = pd.read_csv(
    CK / "multimodal/arrival/test_predictions.csv"
)

target = "transit_from_21_5_hours"

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5)
)

for ax, mode in zip(
    axes, ["physical", "image", "fusion"]
):

    actual = df[target]
    predicted = df[f"{mode}_prediction"]

    low = min(actual.min(), predicted.min()) - 5
    high = max(actual.max(), predicted.max()) + 5

    ax.scatter(actual, predicted, alpha=0.75)

    ax.plot(
        [low, high], [low, high],
        linestyle="--",
        label="Ideal prediction"
    )

    mae = np.abs(actual - predicted).mean()

    ax.set_title(
        f"{mode.title()}\nMAE = {mae:.2f} h"
    )

    ax.set_xlabel("Observed transit (hours)")
    ax.set_ylabel("Predicted transit (hours)")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.legend()
    ax.grid(alpha=0.2)

save(fig, "13_actual_vs_predicted_arrival.png")


# ==========================================
# 10. Arrival prediction error distribution
# ==========================================

fig, ax = plt.subplots(figsize=(8, 5))

errors = [
    np.abs(df[target] - df[f"{mode}_prediction"])
    for mode in ["physical", "image", "fusion"]
]

ax.boxplot(
    errors,
    labels=["Physical", "Image", "Fusion"]
)

ax.set_title("Arrival-Time Absolute Error Distribution")
ax.set_ylabel("Absolute error (hours)")
ax.grid(axis="y", alpha=0.25)

save(fig, "14_arrival_error_distribution.png")


# ==========================================
# 11. Historical test event image sequence
# ==========================================

if len(event_images):

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 8)
    )

    for i, ax in enumerate(axes.flat):

        ax.axis("off")

        if i >= len(event_images):
            continue

        row = event_images.iloc[i]

        with Image.open(row.image_path) as img:

            ax.imshow(
                img.convert("L"),
                cmap="gray"
            )

        ax.set_title(
            str(row.timestamp)[:16] + " UTC"
        )

    fig.suptitle(
        "Historical CME Case Study: 17 February 2023"
    )

    save(fig, "15_historical_cme_sequence.png")


# ==========================================
# 12. Historical case study prediction
# ==========================================

demo = BASE / "experiments/final_demo"

selected = json.loads(
    (demo / "selected_prediction.json").read_text()
)

fusion = json.loads(
    (demo / "fusion_prediction.json").read_text()
)

test = pd.read_csv(
    MAN / "fusion/arrival/test.csv"
)

row = test[
    test.event_id == event_id
].iloc[0]

actual = float(row.transit_from_21_5_hours)

values = [
    actual,
    selected["arrival_prediction"]["remaining_transit_hours"],
    fusion["arrival_prediction"]["remaining_transit_hours"]
]

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Observed", "Physical", "Multimodal"],
    values
)

ax.bar_label(bars, fmt="%.2f h", padding=4)
ax.set_ylabel("Remaining transit time (hours)")
ax.set_title("Historical CME Arrival Case Study")
ax.margins(y=0.15)

save(fig, "16_case_study_arrival.png")


# ==========================================
# Copy numerical results
# ==========================================

source = BASE / "experiments/final_results"

shutil.copytree(
    source,
    OUT / "numerical_results",
    dirs_exist_ok=True
)

print("\n======================================")
print("REPORT MATERIAL GENERATION COMPLETED")
print("Figures:", len(list(FIG.glob("*.png"))))
print("Output directory:", OUT)
print("======================================")
