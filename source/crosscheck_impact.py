from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "manifests/impact"

icme = pd.read_csv(
    BASE / "catalogs/icme/richardson_cane_clean.csv"
)

df = pd.read_csv(
    ROOT / "impact_candidate_audit.csv"
)

for col in [
    "disturbance_time",
    "icme_start",
    "icme_end",
    "lasco_cme_time"
]:
    icme[col] = pd.to_datetime(
        icme[col], utc=True, errors="coerce"
    )

for col in ["onset", "arrival_time"]:
    df[col] = pd.to_datetime(
        df[col], utc=True, errors="coerce"
    )

icme = icme.dropna(
    subset=["icme_start"]
).copy()

icme["reference_time"] = (
    icme.disturbance_time.fillna(icme.icme_start)
)

icme = icme.sort_values("reference_time")

coverage_start = icme.reference_time.min()
coverage_end = icme.reference_time.max()

print("ICME catalog earliest event:", coverage_start)
print("ICME catalog latest event:", coverage_end)

rows = []

for _, event in df.iterrows():

    if pd.isna(event.candidate_impact):
        continue

    onset = event.onset
    arrival = event.arrival_time

    start = onset + pd.Timedelta(hours=8)
    end = onset + pd.Timedelta(hours=168)

    in_range = (
        start >= coverage_start
        and end <= coverage_end
    )

    # Identify overlapping ICME observation windows.

    icme_end = icme.icme_end.fillna(
        icme.icme_start
    )

    nearby = icme[
        (icme.reference_time <= end)
        & (icme_end >= start)
    ]

    status = "unresolved"
    match_id = None
    time_difference = np.nan

    if event.candidate_impact == 1:

        if pd.notna(arrival):

            delta = (
                icme.reference_time - arrival
            ).abs().dt.total_seconds() / 3600

            matched = icme[delta <= 6]

            if len(matched) == 1:

                match_id = matched.iloc[0].icme_id

                time_difference = float(
                    delta.loc[matched.index[0]]
                )

                status = "positive_time_corroborated"

            elif len(matched) > 1:

                status = "positive_ambiguous"

            else:

                status = "positive_not_corroborated"

    elif event.candidate_impact == 0:

        if not in_range:

            status = "negative_outside_catalog_range"

        elif len(nearby) > 0:

            status = "negative_possible_icme"

        else:

            status = "negative_no_catalogued_icme"

    rows.append({
        **event.to_dict(),
        "icme_date_range_available": in_range,
        "icme_window_count": len(nearby),
        "icme_candidate_ids":
            "|".join(nearby.icme_id.astype(str)),
        "matched_icme_id": match_id,
        "arrival_difference_hours": time_difference,
        "crosscheck_status": status
    })

result = pd.DataFrame(rows)

result.to_csv(
    ROOT / "impact_crosschecked.csv",
    index=False
)

print("\n========== CROSSCHECK RESULTS ==========")
print(result.crosscheck_status.value_counts())

print("\n========== YEARLY DISTRIBUTION ==========")
print(pd.crosstab(
    result.year,
    result.crosscheck_status
).to_string())

print("\n========== SPLIT DISTRIBUTION ==========")

result["split"] = np.select(
    [
        result.year <= 2019,
        result.year <= 2022
    ],
    ["train", "val"],
    default="test"
)

print(pd.crosstab(
    result.split,
    result.crosscheck_status
).to_string())

print("\nSaved:", ROOT / "impact_crosschecked.csv")
