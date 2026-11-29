from pathlib import Path
import pandas as pd
import re

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "catalogs/icme"

df = pd.read_html(
    str(ROOT / "richardson_cane.html")
)[0]

assert df.shape[1] == 19, df.shape

df.columns = [
    "disturbance_raw",
    "icme_start_raw",
    "icme_end_raw",
    "composition_start",
    "composition_end",
    "mc_start",
    "mc_end",
    "bde",
    "bif",
    "quality",
    "delta_v",
    "icme_speed",
    "max_speed",
    "magnetic_field",
    "magnetic_cloud",
    "dst",
    "transit_speed",
    "lasco_cme_raw",
    "extra"
]

def parse_time(value):
    text = str(value).strip()

    match = re.fullmatch(
        r"(\d{4}/\d{1,2}/\d{1,2})\s+(\d{4})",
        text
    )

    if not match:
        return pd.NaT

    return pd.to_datetime(
        match.group(1) + " " + match.group(2),
        format="%Y/%m/%d %H%M",
        utc=True,
        errors="coerce"
    )

for raw, clean in [
    ("disturbance_raw", "disturbance_time"),
    ("icme_start_raw", "icme_start"),
    ("icme_end_raw", "icme_end"),
    ("lasco_cme_raw", "lasco_cme_time")
]:
    df[clean] = df[raw].apply(parse_time)

df["icme_id"] = [
    f"RC_{i:04d}" for i in range(len(df))
]

df["year"] = df.icme_start.dt.year

df.to_csv(
    ROOT / "richardson_cane_clean.csv",
    index=False
)

print("Total rows:", len(df))

print("\n========== VALID TIMESTAMPS ==========")

for col in [
    "disturbance_time",
    "icme_start",
    "icme_end",
    "lasco_cme_time"
]:
    print(col, df[col].notna().sum())
    print("Earliest:", df[col].min())
    print("Latest:", df[col].max())

print("\n========== YEARLY COUNTS ==========")
print(df.year.value_counts().sort_index())

print("\n========== LASCO ASSOCIATION SAMPLES ==========")

print(
    df[[
        "lasco_cme_raw",
        "lasco_cme_time",
        "icme_start"
    ]].tail(30).to_string(index=False)
)

print("\n========== UNPARSED LASCO VALUES ==========")

print(
    df.loc[
        df.lasco_cme_time.isna(),
        "lasco_cme_raw"
    ].value_counts().head(30)
)

print("\nSaved:", ROOT / "richardson_cane_clean.csv")
