import argparse
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.home() / "CME_Project"
BASE = Path("/mnt/divya/CME_Research")
PLAN = BASE / "manifests/historical_download_plan.csv"
LOG = BASE / "logs/historical_download_progress.csv"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    plan = pd.read_csv(PLAN)
    dates = set()

    for _, row in plan.iterrows():
        start = pd.Timestamp(row["onset"]) - pd.Timedelta(hours=1)
        end = pd.Timestamp(row["onset"]) + pd.Timedelta(hours=3)

        for d in pd.date_range(
            start.normalize(), end.normalize(), freq="D"
        ):
            dates.add(d.strftime("%Y-%m-%d"))

    dates = sorted(dates)

    LOG.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if LOG.exists():
        previous = pd.read_csv(LOG)
        completed = set(
            previous.loc[
                previous["status"] == "success", "date"
            ].astype(str)
        )

    pending = [d for d in dates if d not in completed]

    print("Total selected dates:", len(dates))
    print("Previously completed:", len(completed))
    print("Remaining:", len(pending))
    print("Processing this run:", min(args.limit, len(pending)))

    for i, day in enumerate(pending[:args.limit], 1):
        print("\n[{}/{}] Downloading {}".format(
            i, min(args.limit, len(pending)), day
        ), flush=True)

        command = [
            sys.executable,
            str(ROOT / "download_c2.py"),
            "--start", day,
            "--end", day,
            "--delay", str(args.delay)
        ]

        result = subprocess.run(command)

        status = "success" if result.returncode == 0 else "failed"

        with LOG.open("a", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["date", "status", "return_code"])
            writer.writerow([day, status, result.returncode])

        print("Date:", day, "Status:", status, flush=True)

    print("\nProgress log:", LOG)

if __name__ == "__main__":
    main()
