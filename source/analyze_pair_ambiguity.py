from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests"

events = pd.read_csv(BASE / "catalogs/parsed_cme_events.csv")
pairs = pd.read_csv(OUT / "historical_fits_pairs.csv")

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)
pairs["timestamp"] = pd.to_datetime(
    pairs["timestamp"], utc=True, errors="coerce"
)

events = events.dropna(subset=["onset"])
events = events.sort_values("onset").reset_index(drop=True)

onsets = events["onset"].to_numpy(dtype="datetime64[ns]")
times = pairs["timestamp"].to_numpy(dtype="datetime64[ns]")

left = np.searchsorted(
    onsets, times - np.timedelta64(90, "m"), side="left"
)
right = np.searchsorted(
    onsets, times + np.timedelta64(30, "m"), side="right"
)

records = []

for i, row in pairs.iterrows():
    matched = events.iloc[left[i]:right[i]]
    classes = sorted(matched["morphology"].dropna().unique())

    if len(matched) == 0:
        status = "no_event"
    elif len(matched) == 1:
        status = "single_event"
    elif len(classes) == 1:
        status = "multi_event_same_class"
    else:
        status = "multi_event_mixed_class"

    records.append({
        "timestamp": row["timestamp"],
        "path": row["path"],
        "previous_path": row["previous_path"],
        "gap_minutes": row["gap_minutes"],
        "candidate_count": len(matched),
        "candidate_event_ids": ";".join(
            matched["event_id"].astype(str)
        ),
        "candidate_classes": ";".join(classes),
        "association_status": status,
        "candidate_morphology": (
            classes[0] if len(classes) == 1 else None
        )
    })

result = pd.DataFrame(records)

output = OUT / "historical_pairs_review.csv"
result.to_csv(output, index=False)

print("\n========== ASSOCIATION STATUS ==========")
print(result["association_status"].value_counts())

print("\n========== CANDIDATE MORPHOLOGY ==========")
print(
    pd.crosstab(
        result["association_status"],
        result["candidate_morphology"]
    )
)

print("\nSaved:", output)
