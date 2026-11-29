from pathlib import Path
import pandas as pd
import numpy as np
import json

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "manifests/impact"
OUT = ROOT / "training"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "impact_crosschecked.csv")

print("Available columns:", df.columns.tolist())

df = df[df.crosscheck_status.isin([
    "positive_time_corroborated",
    "positive_not_corroborated",
    "negative_no_catalogued_icme"
])].copy()

df["impact_label"] = df.candidate_impact.astype(int)

df["onset"] = pd.to_datetime(
    df.onset, utc=True, errors="coerce"
)

df = df.dropna(subset=["onset"])

df["year"] = df.onset.dt.year

df = df[df.year.between(2010, 2025)]

assert df.event_id.is_unique, "Duplicate event IDs found"

# Explicit whitelist of physical features.

aliases = {
    "speed": ["speed", "speed_kms"],
    "latitude": ["latitude", "lat", "latitude_deg"],
    "longitude": ["longitude", "lon", "longitude_deg"],
    "half_angle": [
        "half_angle", "halfAngle",
        "half_angle_deg", "half_width"
    ]
}

for target, options in aliases.items():

    source = next(
        (c for c in options if c in df.columns),
        None
    )

    if source is None:
        raise ValueError(
            f"Missing feature {target}. "
            f"Available columns: {df.columns.tolist()}"
        )

    df[target] = pd.to_numeric(
        df[source], errors="coerce"
    )

features = [
    "speed",
    "latitude",
    "longitude",
    "half_angle"
]

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(subset=features)

df = df[
    (df.speed > 0)
    & df.latitude.between(-90, 90)
    & df.longitude.between(-180, 180)
    & df.half_angle.between(0, 180)
].copy()

# Physics-inspired geometric features.

df["abs_longitude"] = df.longitude.abs()
df["abs_latitude"] = df.latitude.abs()

lat = np.radians(df.latitude)
lon = np.radians(df.longitude)

df["earth_axis_angle"] = np.degrees(
    np.arccos(
        np.clip(
            np.cos(lat) * np.cos(lon),
            -1, 1
        )
    )
)

df["angular_margin"] = (
    df.half_angle - df.earth_axis_angle
)

df["log_speed"] = np.log1p(df.speed)

features += [
    "abs_longitude",
    "abs_latitude",
    "earth_axis_angle",
    "angular_margin",
    "log_speed"
]

splits = {
    "train": df[df.year <= 2019].copy(),
    "val": df[df.year.between(2020, 2022)].copy(),
    "test": df[df.year.between(2023, 2025)].copy()
}

for name, part in splits.items():

    print(f"\n========== {name.upper()} ==========")
    print("Total:", len(part))
    print(part.impact_label.value_counts())

    assert part.impact_label.nunique() == 2, (
        f"{name} must contain both classes"
    )

    part.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

ids = {
    name: set(part.event_id)
    for name, part in splits.items()
}

assert not ids["train"] & ids["val"]
assert not ids["train"] & ids["test"]
assert not ids["val"] & ids["test"]

config = {
    "features": features,
    "target": "impact_label",
    "label_type": "weak_supervision",
    "prediction_target": "Earth shock association",
    "train_years": [2010, 2019],
    "validation_years": [2020, 2022],
    "test_years": [2023, 2025]
}

(OUT / "dataset_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\nFeatures:", features)
print("Event leakage check: PASSED")
print("Total samples:", len(df))
print("Saved to:", OUT)
