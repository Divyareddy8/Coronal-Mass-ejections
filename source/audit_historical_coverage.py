from pathlib import Path
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
CATALOG = BASE / "catalogs/parsed_cme_events.csv"
FITS_INDEX = BASE / "manifests/fits_index.csv"

events = pd.read_csv(CATALOG)
fits = pd.read_csv(FITS_INDEX)

print("CATALOG COLUMNS:", events.columns.tolist())
print("FITS INDEX COLUMNS:", fits.columns.tolist())

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

events["year"] = events["onset"].dt.year

catalog_yearly = (
    events.groupby("year")
    .size()
    .rename("catalog_events")
)

print("\n========== CATALOG EVENTS BY YEAR ==========")
print(catalog_yearly.to_string())

print("\n========== FITS INDEX SAMPLE ==========")
print(fits.head(3).to_string(index=False))

print("\n========== TOTALS ==========")
print("Catalog events:", len(events))
print("Indexed FITS:", len(fits))
