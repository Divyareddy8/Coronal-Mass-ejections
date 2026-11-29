from pathlib import Path
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
events = pd.read_csv(BASE / "catalogs/parsed_cme_events.csv")

events["onset"] = pd.to_datetime(
    events["onset"], utc=True, errors="coerce"
)

events = events.dropna(subset=["onset"]).copy()
events["year"] = events["onset"].dt.year

selected = []

for year, group in events.groupby("year"):
    for morphology in ["Halo", "Wide_nonhalo", "Narrow_nonhalo"]:
        subset = group[group["morphology"] == morphology]

        # Deterministic sampling for reproducibility
        sample = subset.sample(
            n=min(10, len(subset)),
            random_state=42
        )

        selected.append(sample)

plan = pd.concat(selected).sort_values("onset")

plan["download_start"] = (
    plan["onset"] - pd.Timedelta(hours=1)
).dt.strftime("%Y-%m-%d")

plan["download_end"] = (
    plan["onset"] + pd.Timedelta(hours=3)
).dt.strftime("%Y-%m-%d")

output = BASE / "manifests/historical_download_plan.csv"
plan.to_csv(output, index=False)

print("Selected CME events:", len(plan))
print("\nEvents per morphology:")
print(plan["morphology"].value_counts())
print("\nYears covered:", plan.year.min(), "-", plan.year.max())
print("\nSaved:", output)
