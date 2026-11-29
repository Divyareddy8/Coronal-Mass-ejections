from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "catalogs/donki/historical"
OUT = BASE / "manifests/impact"

OUT.mkdir(parents=True, exist_ok=True)

def load_records(kind):
    records = []

    for path in sorted((ROOT / kind).glob("*.json")):
        records.extend(json.loads(path.read_text()))

    return records

def parse_time(value):
    return pd.to_datetime(
        value, utc=True, errors="coerce"
    )

def version(record):
    try:
        return int(record.get("versionId") or 0)
    except (ValueError, TypeError):
        return 0

def deduplicate(records, key):
    result = {}

    for record in records:
        identifier = record.get(key)

        if not identifier:
            continue

        old = result.get(identifier)

        if old is None or version(record) >= version(old):
            result[identifier] = record

    return result

def linked_ids(record):
    return {
        item["activityID"]
        for item in (record.get("linkedEvents") or [])
        if isinstance(item, dict)
        and item.get("activityID")
    }

cmes = deduplicate(
    load_records("CME"), "activityID"
)

analyses = load_records("CMEAnalysis")

shocks = deduplicate(
    load_records("IPS"), "activityID"
)

earth_shocks = {
    identifier: record
    for identifier, record in shocks.items()
    if str(record.get("location", "")).strip().lower()
    == "earth"
}

print("Unique CME events:", len(cmes))
print("Raw analysis records:", len(analyses))
print("Unique IPS events:", len(shocks))
print("Earth IPS events:", len(earth_shocks))

# Group analysis records by CME ID.

analysis_groups = defaultdict(list)

for record in analyses:
    identifier = record.get("associatedCMEID")

    if identifier in cmes:
        analysis_groups[identifier].append(record)

# Build explicit CME-IPS associations in both directions.

cme_to_ips = defaultdict(set)
ips_to_cme = defaultdict(set)

for cme_id, record in cmes.items():

    for linked in linked_ids(record):

        if linked in earth_shocks:
            cme_to_ips[cme_id].add(linked)
            ips_to_cme[linked].add(cme_id)

for ips_id, record in earth_shocks.items():

    for linked in linked_ids(record):

        if "-CME-" in linked:
            ips_to_cme[ips_id].add(linked)

            if linked in cmes:
                cme_to_ips[linked].add(ips_id)

print(
    "CMEs with explicit Earth IPS links:",
    len(cme_to_ips)
)

rows = []

for cme_id, cme in cmes.items():

    onset = parse_time(cme.get("startTime"))

    if pd.isna(onset):
        continue

    candidates = analysis_groups.get(cme_id, [])

    accurate = [
        a for a in candidates
        if a.get("isMostAccurate") is True
    ]

    # Deduplicate repeated identical physical analyses.

    unique = {}

    for a in accurate:

        signature = (
            a.get("time21_5"),
            a.get("speed"),
            a.get("latitude"),
            a.get("longitude"),
            a.get("halfAngle")
        )

        old = unique.get(signature)

        if old is None or version(a) >= version(old):
            unique[signature] = a

    accurate = list(unique.values())

    if len(accurate) == 1:
        analysis = accurate[0]
        analysis_status = "selected"

    elif len(accurate) > 1:
        analysis = {}
        analysis_status = "ambiguous"

    else:
        analysis = {}
        analysis_status = "missing"

    speed = analysis.get("speed")
    latitude = analysis.get("latitude")
    longitude = analysis.get("longitude")
    half_angle = analysis.get("halfAngle")

    reference_time = parse_time(
        analysis.get("time21_5")
    )

    links = sorted(cme_to_ips.get(cme_id, set()))

    impact = np.nan
    arrival_time = pd.NaT
    transit_hours = np.nan
    transit_from_21_5 = np.nan
    ips_id = None

    status = "unverified"

    if len(links) > 1:

        status = "multiple_shock_links"

    elif len(links) == 1:

        ips_id = links[0]

        if len(ips_to_cme[ips_id]) != 1:

            status = "multiple_cme_sources"

        else:

            shock = earth_shocks[ips_id]

            observed = parse_time(
                shock.get("eventTime")
            )

            if pd.notna(observed):

                hours = (
                    observed - onset
                ).total_seconds() / 3600

                # Initial conservative transit-time filter.

                if 8 <= hours <= 120:

                    impact = 1
                    arrival_time = observed
                    transit_hours = hours

                    status = "unique_linked_earth_shock"

                    if pd.notna(reference_time):

                        remaining = (
                            observed - reference_time
                        ).total_seconds() / 3600

                        if remaining > 0:
                            transit_from_21_5 = remaining

                else:

                    status = "transit_outside_range"

            else:

                status = "invalid_arrival_time"

    rows.append({
        "event_id": cme_id,
        "onset": onset,
        "year": onset.year,
        "source_location": cme.get("sourceLocation"),
        "speed_kms": speed,
        "latitude": latitude,
        "longitude": longitude,
        "half_angle_deg": half_angle,
        "time21_5": reference_time,
        "analysis_submission_time":
            analysis.get("submissionTime"),
        "analysis_status": analysis_status,
        "earth_ips_id": ips_id,
        "earth_ips_count": len(links),
        "impact": impact,
        "arrival_time": arrival_time,
        "transit_hours": transit_hours,
        "transit_from_21_5_hours": transit_from_21_5,
        "label_status": status,
        "cme_link": cme.get("link"),
        "analysis_link": analysis.get("link")
    })

df = pd.DataFrame(rows)

features = [
    "speed_kms",
    "latitude",
    "longitude",
    "half_angle_deg"
]

for column in features:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df["valid_features"] = (
    df[features].notna().all(axis=1)
    & (df.speed_kms > 0)
    & df.latitude.between(-90, 90)
    & df.longitude.between(-180, 180)
    & df.half_angle_deg.between(0, 180)
)

df = df.sort_values("onset")

df.to_csv(
    OUT / "donki_event_dataset.csv",
    index=False
)

print("\n========== ANALYSIS STATUS ==========")
print(df.analysis_status.value_counts())

print("\n========== LABEL STATUS ==========")
print(df.label_status.value_counts())

print("\n========== FEATURE AVAILABILITY ==========")
print(df[features].notna().sum())

print("\nEvents with valid features:",
      df.valid_features.sum())

positive = df[df.impact == 1].copy()

positive.to_csv(
    OUT / "linked_earth_shock_events.csv",
    index=False
)

arrival = positive[
    positive.valid_features
    & positive.transit_from_21_5_hours.notna()
    & (positive.time21_5 >= positive.onset)
].copy()

arrival.to_csv(
    OUT / "arrival_candidates.csv",
    index=False
)

unknown = df[df.impact.isna()].copy()

unknown.to_csv(
    OUT / "unverified_impact_events.csv",
    index=False
)

print("\n========== DATASET SUMMARY ==========")
print("Total CME events:", len(df))
print("Unique linked Earth arrivals:", len(positive))
print("Usable arrival candidates:", len(arrival))
print("Unknown impact labels:", len(unknown))

print("\n========== ARRIVAL STATISTICS ==========")
print(arrival.transit_hours.describe())

print("\n========== YEARLY ARRIVAL COUNTS ==========")
print(arrival.groupby("year").size())

print("\nSaved files to:", OUT)
