from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("/mnt/divya/CME_Research")

ROOT = BASE / "manifests/impact"
OUT = ROOT / "arrival_training"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "arrival_candidates.csv")

df["onset"] = pd.to_datetime(
    df["onset"], utc=True
)

df["arrival_time"] = pd.to_datetime(
    df["arrival_time"], utc=True
)

df["time21_5"] = pd.to_datetime(
    df["time21_5"], utc=True
)

df = df.drop_duplicates("event_id")

# Angular distance from Sun-Earth direction.

lat = np.radians(df["latitude"])
lon = np.radians(df["longitude"])

df["earth_angular_distance"] = np.degrees(
    np.arccos(
        np.clip(
            np.cos(lat) * np.cos(lon),
            -1, 1
        )
    )
)

df["angular_margin"] = (
    df["half_angle_deg"]
    - df["earth_angular_distance"]
)

df["abs_longitude"] = df["longitude"].abs()
df["abs_latitude"] = df["latitude"].abs()

train_end = pd.Timestamp(
    "2020-01-01", tz="UTC"
)

val_end = pd.Timestamp(
    "2023-01-01", tz="UTC"
)

train = df[
    (df.onset < train_end)
    & (df.arrival_time < train_end)
].copy()

val = df[
    (df.onset >= train_end)
    & (df.onset < val_end)
    & (df.arrival_time < val_end)
].copy()

test = df[
    df.onset >= val_end
].copy()

datasets = {
    "train": train,
    "val": val,
    "test": test
}

for name, data in datasets.items():

    data.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    print(f"\n========== {name.upper()} ==========")

    print("Events:", len(data))
    print("Unique CMEs:", data.event_id.nunique())
    print("Unique shocks:", data.earth_ips_id.nunique())

    if len(data):

        print("Earliest CME:", data.onset.min())
        print("Latest CME:", data.onset.max())

        print("\nTransit time statistics:")
        print(
            data.transit_from_21_5_hours.describe()
        )

for a, b in [
    ("train", "val"),
    ("train", "test"),
    ("val", "test")
]:

    assert not (
        set(datasets[a].event_id)
        & set(datasets[b].event_id)
    )

    assert not (
        set(datasets[a].earth_ips_id)
        & set(datasets[b].earth_ips_id)
    )

print("\nEvent and shock leakage check: PASSED")
print("Excluded boundary events:",
      len(df) - len(train) - len(val) - len(test))

print("Saved:", OUT)
