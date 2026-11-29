from pathlib import Path
import pandas as pd
import json

BASE = Path("/mnt/divya/CME_Research")
MORPH = BASE / "manifests/training"
OUT = BASE / "manifests/binary"

negative = pd.read_csv(
    OUT / "negative_candidates.csv"
)

review = pd.read_csv(
    OUT / "review/review_manifest.csv"
)

# Incorporate human review when available.
reviewed = review.dropna(subset=["human_label"])

rejected = reviewed[
    reviewed["human_label"] != "Non-CME"
]

negative = negative[
    ~negative.image_path.isin(rejected.image_path)
].copy()

verified = reviewed[
    reviewed["human_label"] == "Non-CME"
]

negative["verification_status"] = "pending"

negative.loc[
    negative.image_path.isin(verified.image_path),
    "verification_status"
] = "human_reviewed"

datasets = {}

for split in ["train", "val", "test"]:

    pos = pd.read_csv(MORPH / f"{split}.csv")
    pos["morphology"] = pos["label"]
    pos["class_id"] = 1
    pos["binary_label"] = 1
    pos["verification_status"] = "catalog_candidate"

    neg = negative[
        negative["split"] == split
    ].copy()

    neg["class_id"] = 0
    neg["binary_label"] = 0

    # Use common columns.
    columns = [
        "image_path",
        "timestamp",
        "previous_time",
        "event_id",
        "class_id",
        "binary_label",
        "verification_status",
        "split"
    ]

    combined = pd.concat([
        pos[columns],
        neg[columns]
    ], ignore_index=True)

    assert not combined.image_path.duplicated().any()

    combined = combined.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    datasets[split] = combined

    combined.to_csv(
        OUT / f"{split}.csv",
        index=False
    )

    print(f"\n========== {split.upper()} ==========")
    print("Total images:", len(combined))
    print("Non-CME:", (combined.class_id == 0).sum())
    print("CME:", (combined.class_id == 1).sum())
    print(combined.verification_status.value_counts())

# Check image separation.
for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:
    assert not (
        set(datasets[a].image_path)
        & set(datasets[b].image_path)
    )

counts = datasets["train"].class_id.value_counts()
counts = counts.reindex([0, 1], fill_value=0)

assert (counts > 0).all()

weights = len(datasets["train"]) / (
    2 * counts.to_numpy()
)

config = {
    "label_map": {
        "Non_CME": 0,
        "CME": 1
    },
    "num_classes": 2,
    "class_weights": weights.tolist(),
    "train_images": len(datasets["train"]),
    "val_images": len(datasets["val"]),
    "test_images": len(datasets["test"]),
    "label_type": "weak_supervision"
}

with open(OUT / "dataset_config.json", "w") as f:
    json.dump(config, f, indent=4)

print("\n========== CONFIG ==========")
print(json.dumps(config, indent=4))
print("\nImage leakage check: PASSED")
print("Saved:", OUT)
