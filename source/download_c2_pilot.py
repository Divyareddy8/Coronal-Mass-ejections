from pathlib import Path
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
import requests
import time

BASE = "https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/2014/c2/"
OUT = Path("/mnt/divya/CME_Research/processed/c2_jpg")
OUT.mkdir(parents=True, exist_ok=True)

from datetime import date, timedelta

start = date(2014, 1, 1)
end = date(2014, 3, 31)

DAYS = []
day = start
while day <= end:
    DAYS.append(day.strftime("%Y%m%d"))
    day += timedelta(days=1)

session = requests.Session()
session.headers.update({"User-Agent": "CME-Research-Academic/1.0"})

def download_day(day):
    url = BASE + day + "/"
    response = session.get(url, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    links = [
        urljoin(url, a["href"])
        for a in soup.find_all("a", href=True)
        if a["href"].endswith("_c2_512.jpg")
    ]

    saved = 0

    for link in links:
        filename = link.rsplit("/", 1)[-1]
        destination = OUT / filename

        if destination.exists() and destination.stat().st_size > 0:
            continue

        for attempt in range(3):
            try:
                r = session.get(link, timeout=60)
                r.raise_for_status()

                temporary = destination.with_suffix(".part")
                temporary.write_bytes(r.content)
                temporary.replace(destination)

                saved += 1
                break

            except Exception as e:
                print("Retry:", filename, e)
                time.sleep(2)

    return day, len(links), saved

for day in DAYS:
    day, available, downloaded = download_day(day)
    print(
        f"{day}: {available} available, "
        f"{downloaded} newly downloaded"
    )

print("Pilot download finished.")
