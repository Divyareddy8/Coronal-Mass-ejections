from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")

events = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

images = pd.read_csv(
    BASE / "processed/historical_running_diff/manifest.csv"
)

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

images["timestamp"] = pd.to_datetime(
    images["timestamp"], utc=True, errors="coerce"
)

events = events.dropna(subset=["onset"])
images = images.dropna(subset=["timestamp"])

events = events.sort_values("onset").reset_index(drop=True)
images = images.sort_values("timestamp").reset_index(drop=True)

onsets = events["onset"].to_numpy(dtype="datetime64[ns]")
times = images["timestamp"].to_numpy(dtype="datetime64[ns]")

left = np.searchsorted(
    onsets,
    times - np.timedelta64(90, "m"),
    side="left"
)

right = np.searchsorted(
    onsets,
    times + np.timedelta64(30, "m"),
    side="right"
)

records = []

for i, row in images.iterrows():

    matched = events.iloc[left[i]:right[i]]

    classes = sorted(
        matched["morphology"].dropna().unique()
    )

    count = len(matched)

    if count == 0:
        status = "unverified"
        label = "Unverified"
        event_id = None

    elif count == 1 and len(classes) == 1:
        status = "single_event_candidate"
        label = classes[0]
        event_id = matched.iloc[0]["event_id"]

    elif count > 1 and len(classes) == 1:
        status = "multi_event_same_class"
        label = classes[0]
        event_id = None

    else:
        status = "ambiguous"
        label = "Ambiguous"
        event_id = None

    records.append({
        "image_path": row["image_path"],
        "timestamp": row["timestamp"],
        "previous_time": row["previous_time"],
        "source": row["source"],
        "year": row["timestamp"].year,
        "event_id": event_id,
        "candidate_count": count,
        "candidate_event_ids": ";".join(
            matched["event_id"].astype(str)
        ),
        "candidate_classes": ";".join(classes),
        "label": label,
        "status": status
    })

    if (i + 1) % 10000 == 0:
        print(
            f"Labeled {i+1}/{len(images)}",
            flush=True
        )

result = pd.DataFrame(records)

output = BASE / "manifests/historical_image_labels.csv"
result.to_csv(output, index=False)

single = result[
    result["status"] == "single_event_candidate"
]

print("\n========== DATASET SUMMARY ==========")
print("Total running differences:", len(result))

print("\n========== ASSOCIATION STATUS ==========")
print(result["status"].value_counts())

print("\n========== LABEL DISTRIBUTION ==========")
print(result["label"].value_counts())

print("\n========== SINGLE EVENT CANDIDATES ==========")
print(single["label"].value_counts())

print("\n========== DISTINCT CME EVENTS ==========")
print(single.groupby("label")["event_id"].nunique())

print("\n========== YEARLY DISTRIBUTION ==========")
print(pd.crosstab(single["year"], single["label"]))

print("\nSaved:", output)
