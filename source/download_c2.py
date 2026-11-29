import argparse
import csv
import time
from pathlib import Path
from datetime import datetime, timedelta
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://soho.nascom.nasa.gov/data/REPROCESSING/Completed"
OUT = Path("/mnt/divya/CME_Research/processed/c2_jpg")
LOG = Path("/mnt/divya/CME_Research/logs")
OUT.mkdir(parents=True, exist_ok=True)
LOG.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--start", required=True)
parser.add_argument("--end", required=True)
parser.add_argument("--delay", type=float, default=0.5)
args = parser.parse_args()

start = datetime.strptime(args.start, "%Y-%m-%d")
end = datetime.strptime(args.end, "%Y-%m-%d")

if end < start:
    raise ValueError("End date must be >= start date")

session = requests.Session()
session.headers.update({
    "User-Agent": "Academic-CME-Research/1.0"
})

retry = Retry(
    total=5,
    connect=5,
    read=5,
    backoff_factor=2,
    status_forcelist=[429, 500, 502, 503, 504],
)

adapter = HTTPAdapter(max_retries=retry)
session.mount("https://", adapter)

failed = []
total_new = 0
day = start

while day <= end:
    date_str = day.strftime("%Y%m%d")
    year = day.strftime("%Y")

    url = f"{BASE}/{year}/c2/{date_str}/"

    try:
        response = session.get(url, timeout=(15, 90))
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        links = [
            urljoin(url, a["href"])
            for a in soup.find_all("a", href=True)
            if a["href"].endswith("_c2_512.jpg")
        ]

        new_count = 0

        for link in links:
            filename = link.rsplit("/", 1)[-1]
            destination = OUT / filename

            if destination.exists() and destination.stat().st_size > 0:
                continue

            try:
                with session.get(
                    link, timeout=(15, 90), stream=True
                ) as r:
                    r.raise_for_status()
                    temporary = destination.with_suffix(".part")

                    with open(temporary, "wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            if chunk:
                                f.write(chunk)

                    if temporary.stat().st_size == 0:
                        raise ValueError("Empty download")

                    temporary.replace(destination)

                new_count += 1
                total_new += 1

            except Exception as e:
                failed.append((date_str, filename, str(e)))
                print("FAILED IMAGE:", filename, str(e)[:120], flush=True)

            time.sleep(args.delay)

        print(
            f"{date_str}: available={len(links)}, "
            f"new={new_count}",
            flush=True
        )

    except Exception as e:
        failed.append((date_str, "DIRECTORY", str(e)))
        print("FAILED DAY:", date_str, str(e)[:150], flush=True)

    day += timedelta(days=1)

with open(LOG / "download_failures.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["date", "file", "error"])
    writer.writerows(failed)

print("\n========== DOWNLOAD SUMMARY ==========")
print("New images:", total_new)
print("Failed entries:", len(failed))
print("Failure log:", LOG / "download_failures.csv")
