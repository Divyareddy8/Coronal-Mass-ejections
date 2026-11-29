from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests/binary"
OUT.mkdir(parents=True, exist_ok=True)

events = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

images = pd.read_csv(
    BASE / "manifests/historical_image_labels.csv"
)

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

images["timestamp"] = pd.to_datetime(
    images["timestamp"], utc=True, errors="coerce"
)

images["previous_time"] = pd.to_datetime(
    images["previous_time"], utc=True, errors="coerce"
)

events = events.dropna(subset=["onset"])
events = events.sort_values("onset")

images = images.dropna(
    subset=["timestamp", "previous_time"]
)

negative = images[
    images["status"] == "unverified"
].copy()

onsets = events["onset"].to_numpy(
    dtype="datetime64[ns]"
)

times = negative["timestamp"].to_numpy(
    dtype="datetime64[ns]"
)

previous = negative["previous_time"].to_numpy(
    dtype="datetime64[ns]"
)

left = np.searchsorted(
    onsets,
    previous - np.timedelta64(12, "h"),
    side="left"
)

right = np.searchsorted(
    onsets,
    times + np.timedelta64(2, "h"),
    side="right"
)

negative["nearby_events"] = right - left

negative = negative[
    negative["nearby_events"] == 0
].copy()

negative = negative.drop_duplicates(
    subset=["image_path"]
)

negative["binary_label"] = 0
negative["verification_status"] = "pending"
negative["year"] = negative["timestamp"].dt.year
negative["date"] = negative["timestamp"].dt.strftime(
    "%Y-%m-%d"
)

def get_split(t):
    if t.year <= 2019:
        return "train"
    elif t.year <= 2022:
        return "val"
    return "test"

negative["split"] = negative["timestamp"].apply(
    get_split
)

negative = negative[
    negative["previous_time"].apply(get_split)
    == negative["split"]
].copy()

negative.to_csv(
    OUT / "negative_candidates.csv",
    index=False
)

print("\n========== NEGATIVE CANDIDATES ==========")
print("Total:", len(negative))
print("Distinct dates:", negative.date.nunique())

print("\n========== SPLIT DISTRIBUTION ==========")
print(negative["split"].value_counts())

print("\n========== YEARLY DISTRIBUTION ==========")
print(negative["year"].value_counts().sort_index())

print("\n========== DISTINCT DATES PER SPLIT ==========")
print(negative.groupby("split")["date"].nunique())

print("\nSaved:", OUT / "negative_candidates.csv")
