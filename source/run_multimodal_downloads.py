from pathlib import Path
import subprocess
import sys
import pandas as pd
import csv

BASE = Path("/mnt/divya/CME_Research")
ROOT = BASE / "manifests/multimodal"

dates = pd.read_csv(
    ROOT / "targeted_download_dates.csv"
).date.astype(str).tolist()

log = BASE / "logs/multimodal_download_progress.csv"

completed = set()

if log.exists():

    previous = pd.read_csv(log)

    completed = set(
        previous.loc[
            previous.status == "success",
            "date"
        ].astype(str)
    )

remaining = [
    d for d in dates if d not in completed
]

print("Total dates:", len(dates))
print("Already completed:", len(dates) - len(remaining))
print("Remaining:", len(remaining))

for i, day in enumerate(remaining, 1):

    print(
        f"\n[{i}/{len(remaining)}] Downloading {day}",
        flush=True
    )

    result = subprocess.run([
        sys.executable,
        str(Path.home() / "CME_Project/download_c2.py"),
        "--start", day,
        "--end", day
    ])

    status = (
        "success"
        if result.returncode == 0
        else "failed"
    )

    new_file = not log.exists()

    with log.open("a", newline="") as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow([
                "date", "status", "return_code"
            ])

        writer.writerow([
            day, status, result.returncode
        ])

    print(day, status, flush=True)

print("\nDownload pass completed.")
