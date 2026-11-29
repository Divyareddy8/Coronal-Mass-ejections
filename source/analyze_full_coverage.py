from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")

events = pd.read_csv(BASE / "catalogs/parsed_cme_events.csv")
fits = pd.read_csv(BASE / "manifests/fits_index.csv")

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)
fits["timestamp"] = pd.to_datetime(
    fits["timestamp"], utc=True, errors="coerce"
)

events = events.dropna(subset=["onset"]).copy()
fits = fits.dropna(subset=["timestamp"]).copy()

# Use LASCO C2 observations only.
fits = fits[
    (fits["instrument"] == "LASCO") &
    (fits["detector"] == "C2")
].copy()

fits = fits.sort_values("timestamp").reset_index(drop=True)
fits["year"] = fits["timestamp"].dt.year

# A valid running-difference pair requires two observations
# no more than 45 minutes apart.
fits["previous_timestamp"] = fits["timestamp"].shift(1)

fits["gap_minutes"] = (
    fits["timestamp"] - fits["previous_timestamp"]
).dt.total_seconds() / 60

valid_pairs = fits[
    fits["gap_minutes"].between(0.001, 45)
].copy()

# Event-centered observation window:
# 30 minutes before onset to 90 minutes after onset.
pair_times = valid_pairs["timestamp"].values.astype(
    "datetime64[ns]"
)

event_times = events["onset"].values.astype(
    "datetime64[ns]"
)

left = np.searchsorted(
    pair_times,
    event_times - np.timedelta64(30, "m"),
    side="left"
)

right = np.searchsorted(
    pair_times,
    event_times + np.timedelta64(90, "m"),
    side="right"
)

events["usable_pairs"] = right - left
events["has_usable_pair"] = events["usable_pairs"] > 0
events["year"] = events["onset"].dt.year

catalog_counts = events.groupby("year").size()
fits_counts = fits.groupby("year").size()
pair_counts = valid_pairs.groupby("year").size()

covered_counts = (
    events.groupby("year")["has_usable_pair"].sum()
)

report = pd.DataFrame({
    "catalog_events": catalog_counts,
    "fits_images": fits_counts,
    "valid_pairs": pair_counts,
    "events_with_pairs": covered_counts
}).fillna(0).astype(int)

report["events_missing_pairs"] = (
    report["catalog_events"] -
    report["events_with_pairs"]
)

report["coverage_percent"] = (
    100 * report["events_with_pairs"] /
    report["catalog_events"].replace(0, np.nan)
).round(2)

out = BASE / "manifests"
out.mkdir(parents=True, exist_ok=True)

report.to_csv(out / "historical_coverage_report.csv")

events.to_csv(
    out / "historical_event_coverage.csv",
    index=False
)

print("\n========== HISTORICAL FITS COVERAGE ==========")
print(report.to_string())

print("\n========== TOTALS ==========")
print("Catalog events:", len(events))
print("LASCO C2 FITS:", len(fits))
print("Valid consecutive pairs:", len(valid_pairs))
print("Events with usable pairs:", events["has_usable_pair"].sum())
print("Events requiring additional observations:",
      (~events["has_usable_pair"]).sum())

print("\nReports saved to:", out)
