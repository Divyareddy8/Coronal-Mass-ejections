from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/mnt/divya/CME_Research")

events = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)
images = pd.read_csv(
    BASE / "processed/running_diff/manifest.csv"
)

events["onset"] = pd.to_datetime(
    events["onset"], utc=True
)
images["timestamp"] = pd.to_datetime(
    images["timestamp"], utc=True
)

events = events.sort_values("onset").reset_index(drop=True)
images = images.sort_values("timestamp").reset_index(drop=True)

# Preliminary association window:
# images within 30 min before to 90 min after onset.
BEFORE = pd.Timedelta(minutes=30)
AFTER = pd.Timedelta(minutes=90)

times = events["onset"].astype("int64").to_numpy()

records = []

for row in images.itertuples(index=False):
    t = row.timestamp

    left = np.searchsorted(
        times, (t - AFTER).value, side="left"
    )
    right = np.searchsorted(
        times, (t + BEFORE).value, side="right"
    )

    matches = events.iloc[left:right]

    # Do not invent negatives or choose between overlapping events.
    if len(matches) == 1:
        event = matches.iloc[0]
        label = event["morphology"]
        event_id = event["event_id"]
        status = "candidate_single_event"
    elif len(matches) > 1:
        label = "Ambiguous"
        event_id = ""
        status = "multiple_events"
    else:
        label = "Unverified"
        event_id = ""
        status = "no_catalog_match"

    records.append({
        "image_path": row.image_path,
        "timestamp": t.isoformat(),
        "previous_time": row.previous_time,
        "event_id": event_id,
        "label": label,
        "status": status
    })

result = pd.DataFrame(records)

output = BASE / "manifests/image_labels_pilot.csv"
result.to_csv(output, index=False)

print("========== IMAGE LABEL MANIFEST ==========")
print("Total images:", len(result))
print("\nLabel distribution:")
print(result["label"].value_counts().to_string())
print("\nAssociation status:")
print(result["status"].value_counts().to_string())
print("\nSaved:", output)
