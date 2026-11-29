from pathlib import Path
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
MAN = BASE / "manifests"

OUT = MAN / "fusion"
OUT.mkdir(parents=True, exist_ok=True)

images = pd.read_csv(
    MAN / "multimodal_expanded/matched_image_manifest.csv"
)

events = pd.read_csv(
    MAN / "impact/donki_event_dataset.csv"
)

expanded = pd.read_csv(
    MAN / "expanded_image_labels.csv"
)

print("Matched image columns:")
print(images.columns.tolist())

required = [
    "image_path",
    "donki_event_id",
    "split"
]

assert all(c in images.columns for c in required)

# Recover frame timestamps from expanded manifest.
images = images.drop(
    columns=["timestamp", "previous_time"],
    errors="ignore"
)

images = images.merge(
    expanded[[
        "image_path",
        "timestamp",
        "previous_time"
    ]].drop_duplicates("image_path"),
    on="image_path",
    how="left",
    validate="many_to_one"
)

for c in ["timestamp", "previous_time"]:
    images[c] = pd.to_datetime(
        images[c], utc=True, errors="coerce"
    )

events["time21_5"] = pd.to_datetime(
    events["time21_5"],
    utc=True,
    errors="coerce"
)

images = images.drop(
    columns=["time21_5"],
    errors="ignore"
)

images = images.merge(
    events[["event_id", "time21_5"]].rename(
        columns={"event_id": "donki_event_id"}
    ),
    on="donki_event_id",
    how="left",
    validate="many_to_one"
)

print("\nOriginal paired images:", len(images))

images = images[
    images.timestamp.notna()
    & images.previous_time.notna()
    & images.time21_5.notna()
    & (images.previous_time < images.timestamp)
    & (images.timestamp <= images.time21_5)
].copy()

print("After prediction-time filtering:", len(images))

def get_split(t):
    if t.year <= 2019:
        return "train"
    if t.year <= 2022:
        return "val"
    return "test"

images = images[
    (images.timestamp.map(get_split) == images.split)
    & (images.previous_time.map(get_split) == images.split)
].copy()

images = images.drop_duplicates(
    ["donki_event_id", "image_path"]
)

# Check raw-frame overlap against CNN training data.
cnn_train = pd.read_csv(
    MAN / "training/train.csv"
)

cnn_frames = set()

for col in ["timestamp", "previous_time"]:
    assert col in cnn_train.columns
    cnn_frames.update(
        pd.to_datetime(
            cnn_train[col],
            utc=True,
            errors="coerce"
        ).dropna()
    )

leak = (
    images.split.isin(["val", "test"])
    & (
        images.timestamp.isin(cnn_frames)
        | images.previous_time.isin(cnn_frames)
    )
)

print("CNN training frame overlaps removed:", leak.sum())

images = images[~leak].copy()

assert images.groupby(
    "donki_event_id"
).split.nunique().max() <= 1

assert images.groupby(
    "image_path"
).split.nunique().max() <= 1

images.to_csv(
    OUT / "eligible_images.csv",
    index=False
)

print("\n========== ELIGIBLE IMAGES ==========")

print(images.groupby("split").agg(
    images=("image_path", "size"),
    events=("donki_event_id", "nunique")
))

all_targets = []

for task, folder in [
    ("impact", "training"),
    ("arrival", "arrival_training")
]:
    task_dir = OUT / task
    task_dir.mkdir(exist_ok=True)

    print(f"\n========== {task.upper()} ==========")

    for split in ["train", "val", "test"]:

        df = pd.read_csv(
            MAN / "impact" / folder / f"{split}.csv"
        )

        ids = set(
            images.loc[
                images.split == split,
                "donki_event_id"
            ]
        )

        selected = df[
            df.event_id.isin(ids)
        ].copy()

        selected.to_csv(
            task_dir / f"{split}.csv",
            index=False
        )

        all_targets.extend(selected.event_id.tolist())

        print(split, "events:", len(selected))

        if task == "impact":
            print(selected.impact_label.value_counts())

targets = images[
    images.donki_event_id.isin(set(all_targets))
].copy()

targets.to_csv(
    OUT / "target_images.csv",
    index=False
)

print("\nTarget images:", len(targets))
print("Target events:", targets.donki_event_id.nunique())
print("Saved to:", OUT)
