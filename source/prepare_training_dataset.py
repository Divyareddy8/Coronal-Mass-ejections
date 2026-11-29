from pathlib import Path
import pandas as pd
import numpy as np
import json

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests/training"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    BASE / "manifests/historical_image_labels.csv"
)

events = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

df = df[
    df["status"] == "single_event_candidate"
].copy()

df = df.dropna(subset=["event_id", "image_path"])

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

df["previous_time"] = pd.to_datetime(
    df["previous_time"], utc=True
)

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

df = df.merge(
    events[["event_id", "onset"]],
    on="event_id",
    how="inner",
    validate="many_to_one"
)

# Retain observations at or after catalog onset.
df = df[
    (df["timestamp"] >= df["onset"]) &
    (df["timestamp"] <=
     df["onset"] + pd.Timedelta(minutes=90))
].copy()

label_map = {
    "Narrow_nonhalo": 0,
    "Wide_nonhalo": 1,
    "Halo": 2
}

df["class_id"] = df["label"].map(label_map)
df = df.dropna(subset=["class_id"])
df["class_id"] = df["class_id"].astype(int)

df = df.drop_duplicates(subset=["image_path"])

def get_split(t):
    if t.year <= 2019:
        return "train"
    elif t.year <= 2022:
        return "val"
    else:
        return "test"

# Assign using event onset, not individual image year.
df["split"] = df["onset"].apply(get_split)

# Exclude images crossing temporal split boundaries.
df = df[
    (df["timestamp"].apply(get_split) == df["split"]) &
    (df["previous_time"].apply(get_split) == df["split"])
].copy()

train = df[df.split == "train"].copy()
val = df[df.split == "val"].copy()
test = df[df.split == "test"].copy()

# Verify event-level separation.
assert not set(train.event_id) & set(val.event_id)
assert not set(train.event_id) & set(test.event_id)
assert not set(val.event_id) & set(test.event_id)

for name, data in [
    ("train", train),
    ("val", val),
    ("test", test)
]:
    data.to_csv(OUT / f"{name}.csv", index=False)

    print(f"\n========== {name.upper()} ==========")
    print("Images:", len(data))
    print("Distinct events:", data.event_id.nunique())
    print(data.label.value_counts())

    print("\nEvents per class:")
    print(data.groupby("label").event_id.nunique())

counts = train.class_id.value_counts().reindex(
    [0, 1, 2], fill_value=0
)

assert (counts > 0).all(), "Missing training class"

weights = len(train) / (3 * counts.to_numpy())

config = {
    "label_map": label_map,
    "class_weights": weights.tolist(),
    "num_classes": 3,
    "train_images": len(train),
    "val_images": len(val),
    "test_images": len(test)
}

with open(OUT / "dataset_config.json", "w") as f:
    json.dump(config, f, indent=4)

print("\n========== CLASS WEIGHTS ==========")
print(config)

print("\nEvent leakage check: PASSED")
print("Saved:", OUT)
