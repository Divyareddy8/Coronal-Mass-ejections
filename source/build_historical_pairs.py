from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "manifests"
OUT.mkdir(parents=True, exist_ok=True)

fits = pd.read_csv(OUT / "fits_index.csv")
events = pd.read_csv(
    BASE / "catalogs/parsed_cme_events.csv"
)

fits["timestamp"] = pd.to_datetime(
    fits["timestamp"], utc=True, errors="coerce"
)
events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

fits = fits[
    (fits.instrument == "LASCO") &
    (fits.detector == "C2")
].dropna(subset=["timestamp"]).copy()

events = events.dropna(subset=["onset"]).copy()

fits = fits.sort_values("timestamp").reset_index(drop=True)
events = events.sort_values("onset").reset_index(drop=True)

fits["previous_path"] = fits["path"].shift(1)
fits["previous_time"] = fits["timestamp"].shift(1)

fits["gap_minutes"] = (
    fits["timestamp"] - fits["previous_time"]
).dt.total_seconds() / 60

pairs = fits[
    fits["gap_minutes"].between(0.001, 45)
].copy()

# A pair ending at time t is associated with catalog events
# whose onset falls between t-90 minutes and t+30 minutes.
onsets = events["onset"].values.astype("datetime64[ns]")
pair_times = pairs["timestamp"].values.astype("datetime64[ns]")

left = np.searchsorted(
    onsets,
    pair_times - np.timedelta64(90, "m"),
    side="left"
)
right = np.searchsorted(
    onsets,
    pair_times + np.timedelta64(30, "m"),
    side="right"
)

pairs["candidate_count"] = right - left
pairs["event_id"] = None
pairs["label"] = "Unverified"
pairs["status"] = "no_catalog_match"

single = np.where((right - left) == 1)[0]
multiple = np.where((right - left) > 1)[0]

event_ids = events["event_id"].to_numpy()
labels = events["morphology"].to_numpy()

id_col = pairs.columns.get_loc("event_id")
label_col = pairs.columns.get_loc("label")
status_col = pairs.columns.get_loc("status")

for i in single:
    j = left[i]
    pairs.iat[i, id_col] = event_ids[j]
    pairs.iat[i, label_col] = labels[j]
    pairs.iat[i, status_col] = "candidate_single_event"

for i in multiple:
    pairs.iat[i, status_col] = "multiple_events"
    pairs.iat[i, label_col] = "Ambiguous"

pairs["year"] = pairs["timestamp"].dt.year

output = OUT / "historical_fits_pairs.csv"
pairs.to_csv(output, index=False)

candidate = pairs[
    pairs.status == "candidate_single_event"
]

print("\n========== HISTORICAL FITS PAIRS ==========")
print("Total valid pairs:", len(pairs))
print("Single-event candidate pairs:", len(candidate))
print("Distinct candidate CME events:",
      candidate.event_id.nunique())
print("Ambiguous pairs:", len(multiple))
print("Unverified pairs:",
      (pairs.status == "no_catalog_match").sum())

print("\nCandidate pairs by morphology:")
print(candidate.label.value_counts().to_string())

print("\nDistinct candidate events by morphology:")
print(
    candidate.groupby("label")["event_id"]
    .nunique()
    .to_string()
)

print("\nCandidate pairs by year:")
print(
    candidate.groupby("year").size().to_string()
)

print("\nSaved:", output)
