from pathlib import Path
import pandas as pd

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "manifests/multimodal"

matches = pd.read_csv(
    ROOT / "cdaw_donki_matches.csv"
)

matches["cdaw_onset"] = pd.to_datetime(
    matches.cdaw_onset, utc=True
)

matches["donki_onset"] = pd.to_datetime(
    matches.donki_onset, utc=True
)

targets = []

for task, directory in [
    ("impact", "training"),
    ("arrival", "arrival_training")
]:

    for split in ["train", "val", "test"]:

        df = pd.read_csv(
            BASE / "manifests/impact"
            / directory / f"{split}.csv"
        )

        df["task"] = task
        df["split"] = split

        targets.append(df)

targets = pd.concat(
    targets, ignore_index=True
)

targets = targets.merge(
    matches[[
        "donki_event_id",
        "cdaw_event_id",
        "cdaw_onset",
        "image_count",
        "time_difference_minutes"
    ]],
    left_on="event_id",
    right_on="donki_event_id",
    how="left",
    validate="many_to_one"
)

targets["image_count"] = (
    targets.image_count.fillna(0).astype(int)
)

print("========== TARGET COVERAGE ==========")

for (task, split), df in targets.groupby(
    ["task", "split"]
):

    print("\n", task, split)
    print("Total:", len(df))

    print(
        "Unique catalog matches:",
        df.cdaw_event_id.notna().sum()
    )

    print(
        "Already have images:",
        (df.image_count > 0).sum()
    )

    print(
        "Matched but missing images:",
        (
            df.cdaw_event_id.notna()
            & (df.image_count == 0)
        ).sum()
    )

    print(
        "Unresolved catalog matches:",
        df.cdaw_event_id.isna().sum()
    )

targets.to_csv(
    ROOT / "target_coverage_audit.csv",
    index=False
)

missing = targets[
    targets.cdaw_event_id.notna()
    & (targets.image_count < 3)
].copy()

missing = missing.drop_duplicates(
    subset=["event_id"]
)

missing["download_start"] = (
    missing.cdaw_onset
    - pd.Timedelta(hours=1)
).dt.strftime("%Y-%m-%d")

missing["download_end"] = (
    missing.cdaw_onset
    + pd.Timedelta(hours=2)
).dt.strftime("%Y-%m-%d")

missing.to_csv(
    ROOT / "targeted_download_plan.csv",
    index=False
)

dates = set()

for _, row in missing.iterrows():

    for day in pd.date_range(
        row.download_start,
        row.download_end
    ):
        dates.add(day.strftime("%Y-%m-%d"))

dates = sorted(dates)

pd.DataFrame({
    "date": dates
}).to_csv(
    ROOT / "targeted_download_dates.csv",
    index=False
)

print("\n========== DOWNLOAD PLAN ==========")
print("Unique target events:", len(missing))
print("Unique download dates:", len(dates))

print("\nSaved to:", ROOT)
