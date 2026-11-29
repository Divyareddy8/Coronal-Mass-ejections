from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "catalogs/donki/historical"
OUT = BASE / "manifests/impact"

def load_records(kind):
    records = []
    for path in sorted((ROOT / kind).glob("*.json")):
        records.extend(json.loads(path.read_text()))
    return records

def linked_ids(record):
    return {
        x["activityID"]
        for x in (record.get("linkedEvents") or [])
        if isinstance(x, dict)
        and x.get("activityID")
    }

cmes = load_records("CME")
shocks = load_records("IPS")

df = pd.read_csv(OUT / "donki_event_dataset.csv")

df["onset"] = pd.to_datetime(
    df["onset"], utc=True, errors="coerce"
)

df["time21_5"] = pd.to_datetime(
    df["time21_5"], utc=True, errors="coerce"
)

df["arrival_time"] = pd.to_datetime(
    df["arrival_time"], utc=True, errors="coerce"
)

shock_map = {
    r["activityID"]: r
    for r in shocks
    if r.get("activityID")
}

cme_ids = set(df.event_id)

associations = defaultdict(set)

# CME -> IPS links

for cme in cmes:
    cid = cme.get("activityID")

    for sid in linked_ids(cme):
        if sid in shock_map:
            associations[cid].add(sid)

# IPS -> CME links

for shock in shocks:
    sid = shock.get("activityID")

    for cid in linked_ids(shock):
        if cid in cme_ids:
            associations[cid].add(sid)

earth_times = []

for shock in shocks:

    location = str(
        shock.get("location", "")
    ).strip().lower()

    if location == "earth":

        t = pd.to_datetime(
            shock.get("eventTime"),
            utc=True,
            errors="coerce"
        )

        if pd.notna(t):
            earth_times.append(t)

earth_times = pd.DatetimeIndex(
    sorted(set(earth_times))
)

print("Distinct Earth shock timestamps:",
      len(earth_times))

rows = []

for _, event in df.iterrows():

    cid = event.event_id
    onset = event.onset

    if pd.isna(onset):
        continue

    links = associations.get(cid, set())

    locations = set()
    valid_other_links = []

    for sid in links:

        shock = shock_map[sid]

        location = str(
            shock.get("location", "")
        ).strip()

        locations.add(location)

        t = pd.to_datetime(
            shock.get("eventTime"),
            utc=True,
            errors="coerce"
        )

        if pd.isna(t):
            continue

        hours = (
            t - onset
        ).total_seconds() / 3600

        if (
            location.lower() in {
                "stereo a",
                "stereo b",
                "messenger",
                "mars"
            }
            and 0 < hours <= 240
        ):
            valid_other_links.append(sid)

    start = onset + pd.Timedelta(hours=8)
    end = onset + pd.Timedelta(hours=168)

    left = earth_times.searchsorted(
        start, side="left"
    )

    right = earth_times.searchsorted(
        end, side="right"
    )

    earth_count = int(right - left)

    label = np.nan
    status = "unknown"

    valid_features = bool(event.valid_features)

    if event.impact == 1 and valid_features:

        label = 1
        status = "linked_earth_shock"

    elif (
        event.label_status == "unverified"
        and valid_features
        and len(valid_other_links) > 0
        and earth_count == 0
        and "earth" not in {
            x.lower() for x in locations
        }
    ):

        label = 0
        status = "weak_negative_candidate"

    rows.append({
        **event.to_dict(),
        "linked_shock_locations":
            "|".join(sorted(locations)),
        "other_spacecraft_links":
            len(valid_other_links),
        "other_ips_ids":
            "|".join(sorted(valid_other_links)),
        "earth_shocks_in_window": earth_count,
        "candidate_impact": label,
        "candidate_status": status
    })

result = pd.DataFrame(rows)

result.to_csv(
    OUT / "impact_candidate_audit.csv",
    index=False
)

positives = result[
    result.candidate_impact == 1
].copy()

negatives = result[
    result.candidate_impact == 0
].copy()

positives.to_csv(
    OUT / "impact_positive_candidates.csv",
    index=False
)

negatives.to_csv(
    OUT / "impact_negative_candidates.csv",
    index=False
)

print("\n========== LABEL SUMMARY ==========")
print(result.candidate_status.value_counts())

print("\n========== POSITIVE CANDIDATES ==========")
print("Total:", len(positives))
print(positives.groupby("year").size())

print("\n========== NEGATIVE CANDIDATES ==========")
print("Total:", len(negatives))
print(negatives.groupby("year").size())

print("\n========== NEGATIVE LOCATIONS ==========")
print(
    negatives.linked_shock_locations.value_counts()
)

print("\n========== SPLIT COUNTS ==========")

for name, a, b in [
    ("train", 2010, 2019),
    ("val", 2020, 2022),
    ("test", 2023, 2025)
]:

    p = positives[
        positives.year.between(a, b)
    ]

    n = negatives[
        negatives.year.between(a, b)
    ]

    print(
        name,
        "positives:", len(p),
        "weak negatives:", len(n)
    )

print("\nSaved to:", OUT)
