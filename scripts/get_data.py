"""Download the raw data. Needs nothing but Python.

    python3 scripts/get_data.py

Demand comes from the IESO. Weather comes from Environment Canada.
Files land in data/raw and are never edited after that.
"""

import datetime
import pathlib
import ssl
import subprocess
import urllib.error
import urllib.request

RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"
FIRST_YEAR = 2018

IESO = "https://reports-public.ieso.ca/public/Demand/PUB_Demand_{year}.csv"
WEATHER = (
    "https://dd.weather.gc.ca/today/climate/observations/hourly/csv/ON/"
    "climate_hourly_ON_{station}_{year}_P1H.csv"
)
STATIONS = {"toronto": "6158731", "ottawa": "6106001"}  # the two big airports


def fetch(url):
    """Get one file. If Python can not check certificates, use curl instead."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "student-project"})
        with urllib.request.urlopen(request, timeout=90) as reply:
            return reply.read()
    except urllib.error.URLError as error:
        if not isinstance(getattr(error, "reason", None), ssl.SSLError):
            raise
        return subprocess.run(["curl", "-fsSL", url], check=True, capture_output=True).stdout


def jobs(last_year):
    for year in range(FIRST_YEAR, last_year + 1):
        yield IESO.format(year=year), f"demand_{year}.csv"
        for city, station in STATIONS.items():
            yield WEATHER.format(station=station, year=year), f"weather_{city}_{year}.csv"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    this_year = datetime.date.today().year
    for url, name in jobs(this_year):
        path = RAW / name
        # This year's files still grow, so always get those again.
        if path.exists() and str(this_year) not in name:
            print(f"have   {name}")
            continue
        body = fetch(url)
        if body.lstrip()[:1] == b"<":
            raise SystemExit(f"{url} sent a web page, not a CSV file")
        path.write_bytes(body)
        print(f"saved  {name}  ({len(body) // 1024} KB)")
    print("Done.")


if __name__ == "__main__":
    main()
