import os
import json
import time
from pathlib import Path
from datetime import date, timedelta
import requests

BASE = Path("/mnt/divya/CME_Research")
OUT = BASE / "catalogs/donki/historical"
OUT.mkdir(parents=True, exist_ok=True)

KEY = os.environ.get("NASA_API_KEY")

if not KEY:
    raise SystemExit("NASA API key missing")

START = date(2010, 1, 1)

KINDS = {
    "CME": date(2025, 12, 31),
    "CMEAnalysis": date(2025, 12, 31),
    "IPS": date(2026, 1, 10)
}

session = requests.Session()

success = 0
skipped = 0
failed = 0
total_records = 0

for kind, end in KINDS.items():

    directory = OUT / kind
    directory.mkdir(parents=True, exist_ok=True)

    current = START

    while current <= end:

        last = min(
            current + timedelta(days=29),
            end
        )

        path = directory / (
            f"{kind}_{current}_{last}.json"
        )

        if path.exists():
            try:
                data = json.loads(path.read_text())

                if isinstance(data, list):
                    skipped += 1
                    total_records += len(data)

                    print("SKIPPED:", path.name, flush=True)

                    current = last + timedelta(days=1)
                    continue

            except Exception:
                pass

        completed = False

        for attempt in range(1, 7):

            try:
                response = session.get(
                    f"https://api.nasa.gov/DONKI/{kind}",
                    params={
                        "startDate": str(current),
                        "endDate": str(last),
                        "api_key": KEY
                    },
                    timeout=90
                )

                if response.status_code in (401, 403):
                    raise SystemExit(
                        "API authentication failed"
                    )

                if response.status_code == 429:
                    print("Rate limited. Waiting 120s", flush=True)
                    time.sleep(120)
                    continue

                if response.status_code != 200:
                    print(
                        "HTTP status:", response.status_code,
                        flush=True
                    )
                    time.sleep(min(60, 2 ** attempt))
                    continue

                data = response.json()

                if not isinstance(data, list):
                    raise ValueError("Unexpected response")

                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(data, indent=2))
                temporary.replace(path)

                success += 1
                total_records += len(data)
                completed = True

                print(
                    kind,
                    current,
                    last,
                    "records:", len(data),
                    flush=True
                )

                break

            except Exception as e:

                print(
                    "Retry:", attempt,
                    type(e).__name__,
                    flush=True
                )

                time.sleep(min(60, 2 ** attempt))

        if not completed:

            failed += 1

            print(
                "FAILED:", kind, current, last,
                flush=True
            )

        current = last + timedelta(days=1)
        time.sleep(1)

print("\n========== DOWNLOAD SUMMARY ==========")
print("Successful chunks:", success)
print("Skipped chunks:", skipped)
print("Failed chunks:", failed)
print("Total raw records:", total_records)
print("Saved to:", OUT)

if failed:
    raise SystemExit(1)
