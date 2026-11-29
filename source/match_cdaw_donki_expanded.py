from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests/multimodal_expanded"
OUT.mkdir(parents=True, exist_ok=True)

cdaw = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

donki = pd.read_csv(
    BASE / "manifests/impact/donki_event_dataset.csv"
)

images = pd.read_csv(
    BASE / "manifests/expanded_image_labels.csv"
)

for df in [cdaw, donki]:
    df["onset"] = pd.to_datetime(
        df.onset, utc=True, errors="coerce"
    )

cdaw = cdaw.dropna(subset=["onset"])
donki = donki.dropna(subset=["onset"])

cdaw = cdaw[
    cdaw.onset.dt.year.between(2010, 2025)
].sort_values("onset").reset_index(drop=True)

donki = donki.sort_values(
    "onset"
).reset_index(drop=True)

assert cdaw.event_id.is_unique
assert donki.event_id.is_unique

print("CDAW events:", len(cdaw))
print("DONKI events:", len(donki))

TOLERANCE = 60

cdaw_times = pd.DatetimeIndex(cdaw.onset)

candidate_groups = {}
reverse_counts = Counter()

for _, d in donki.iterrows():

    left = cdaw_times.searchsorted(
        d.onset - pd.Timedelta(minutes=TOLERANCE),
        side="left"
    )

    right = cdaw_times.searchsorted(
        d.onset + pd.Timedelta(minutes=TOLERANCE),
        side="right"
    )

    candidates = cdaw.iloc[left:right]

    candidate_groups[d.event_id] = (
        candidates.index.tolist()
    )

    for cid in candidates.event_id:
        reverse_counts[cid] += 1

rows = []

for _, d in donki.iterrows():

    candidates = candidate_groups[d.event_id]

    row = {
        "donki_event_id": d.event_id,
        "donki_onset": d.onset,
        "candidate_count": len(candidates),
        "cdaw_event_id": None,
        "cdaw_onset": pd.NaT,
        "time_difference_minutes": np.nan,
        "match_status": "unmatched"
    }

    if len(candidates) > 1:

        row["match_status"] = "ambiguous_cdaw"

    elif len(candidates) == 1:

        c = cdaw.loc[candidates[0]]

        if reverse_counts[c.event_id] != 1:

            row["match_status"] = "ambiguous_donki"

        else:

            delta = (
                c.onset - d.onset
            ).total_seconds() / 60

            row.update({
                "cdaw_event_id": c.event_id,
                "cdaw_onset": c.onset,
                "time_difference_minutes": delta,
                "match_status": "unique_temporal_candidate",
                "cdaw_speed_kms": c.speed_kms,
                "cdaw_width_deg": c.width_deg,
                "cdaw_morphology": c.morphology
            })

    rows.append(row)

audit = pd.DataFrame(rows)

audit.to_csv(
    OUT / "cdaw_donki_match_audit.csv",
    index=False
)

matches = audit[
    audit.match_status == "unique_temporal_candidate"
].copy()

assert matches.cdaw_event_id.is_unique
assert matches.donki_event_id.is_unique

print("\n========== MATCH STATUS ==========")
print(audit.match_status.value_counts())

print("\n========== TIME DIFFERENCES ==========")
print(matches.time_difference_minutes.describe())

# Find available running-difference images.

images = images[
    images.status == "single_event_candidate"
].copy()

for col in ["timestamp", "previous_time"]:
    images[col] = pd.to_datetime(
        images[col], utc=True, errors="coerce"
    )

images = images.rename(
    columns={"event_id": "cdaw_event_id"}
)

paired = matches.merge(
    images,
    on="cdaw_event_id",
    how="inner"
)

# Restrict images to the first 90 minutes
# after the CDAW first appearance.

paired = paired[
    (paired.timestamp >= paired.cdaw_onset)
    & (
        paired.timestamp <=
        paired.cdaw_onset + pd.Timedelta(minutes=90)
    )
].copy()

paired = paired.drop_duplicates(
    subset=["image_path"]
)

def split_year(year):
    if year <= 2019:
        return "train"
    if year <= 2022:
        return "val"
    return "test"

paired["split"] = (
    paired.donki_onset.dt.year.map(split_year)
)

# Prevent frames crossing chronological splits.

for col in [
    "timestamp",
    "previous_time",
    "cdaw_onset"
]:

    paired = paired[
        paired[col].notna()
    ].copy()

    paired = paired[
        paired[col].dt.year.map(split_year)
        == paired.split
    ].copy()

paired.to_csv(
    OUT / "matched_image_manifest.csv",
    index=False
)

counts = paired.groupby(
    "donki_event_id"
).size().rename("image_count")

matches = matches.merge(
    counts,
    left_on="donki_event_id",
    right_index=True,
    how="left"
)

matches["image_count"] = (
    matches.image_count.fillna(0).astype(int)
)

matches.to_csv(
    OUT / "cdaw_donki_matches.csv",
    index=False
)

print("\n========== IMAGE AVAILABILITY ==========")

print("Unique temporal matches:", len(matches))

print(
    "Matched events with images:",
    (matches.image_count > 0).sum()
)

print("Total paired images:", len(paired))

print("\n========== IMAGE SPLITS ==========")

print(
    paired.groupby("split").agg(
        images=("image_path", "size"),
        events=("donki_event_id", "nunique")
    )
)

# Check overlap with impact training datasets.

print("\n========== IMPACT OVERLAP ==========")

for split in ["train", "val", "test"]:

    data = pd.read_csv(
        BASE / "manifests/impact/training"
        / f"{split}.csv"
    )

    available = set(
        paired.loc[
            paired.split == split,
            "donki_event_id"
        ]
    )

    overlap = data[
        data.event_id.isin(available)
    ]

    print("\n", split)
    print("Total impact events:", len(data))
    print("Events with images:", len(overlap))
    print(overlap.impact_label.value_counts())

# Check overlap with arrival datasets.

print("\n========== ARRIVAL OVERLAP ==========")

for split in ["train", "val", "test"]:

    data = pd.read_csv(
        BASE / "manifests/impact/arrival_training"
        / f"{split}.csv"
    )

    available = set(
        paired.loc[
            paired.split == split,
            "donki_event_id"
        ]
    )

    overlap = data[
        data.event_id.isin(available)
    ]

    print(
        split,
        "total:", len(data),
        "with images:", len(overlap)
    )

print("\nSaved to:", OUT)
