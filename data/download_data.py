"""
Download the Inside Airbnb "listings.csv" detailed file for New York City.

Inside Airbnb publishes a new snapshot roughly every month, and the
snapshot date is embedded in the URL (e.g. .../2026-06-05/data/...), so a
hardcoded date goes stale within weeks. This script instead:
  1. Fetches the live "Get the Data" page.
  2. Regex-extracts the *current* NYC listings.csv.gz URL from it.
  3. Downloads that URL with browser-like headers.

Why browser-like headers matter:
    data.insideairbnb.com sits behind bot protection that returns 403 for
    requests that don't look like they came from a real browser (missing
    User-Agent/Accept/Referer, or a generic client signature like Python's
    default urllib UA). Setting a realistic header set fixes this for most
    users; see the troubleshooting note below if it still fails for you
    (e.g. corporate proxy/firewall doing its own TLS interception).

Usage:
    python data/download_data.py
    python data/download_data.py --date 2026-06-05   # pin a specific snapshot
    python data/download_data.py --list-snapshots     # print the discovered URL and exit

Why a script instead of committing the CSV to git:
    NYC's detailed listings file is ~70MB, which is unfriendly to git history 
    and to portfolio reviewers cloning the repo. 
    Reviewers get identical data by running this script.
"""
import argparse
import gzip
import re
import shutil
import sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

DATA_DIR = Path(__file__).parent / "raw"
CITY_PATH = "united-states/ny/new-york-city"
BASE_URL = "https://data.insideairbnb.com"
GET_THE_DATA_URL = "https://insideairbnb.com/get-the-data/"

# Browser-like headers -- without these, data.insideairbnb.com's bot
# protection returns 403 even for a perfectly valid, current URL.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": GET_THE_DATA_URL,
}

# Fallback list of snapshot dates to try if live auto-discovery fails for
# any reason (network blocked, page structure changed, etc.). These will
# go stale over time -- auto-discovery above is the primary path.
FALLBACK_SNAPSHOTS = ["2026-06-05", "2026-03-05", "2025-12-04"]


def discover_current_snapshot_date():
    """Scrape the live 'Get the Data' page for the current NYC snapshot
    date, so this script keeps working as new snapshots are published."""
    req = Request(GET_THE_DATA_URL, headers=BROWSER_HEADERS)
    try:
        with urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except (HTTPError, URLError) as e:
        print(f"  could not fetch get-the-data page: {e}", file=sys.stderr)
        return None

    pattern = rf"{re.escape(CITY_PATH)}/(\d{{4}}-\d{{2}}-\d{{2}})/data/listings\.csv\.gz"
    match = re.search(pattern, html)
    return match.group(1) if match else None


def download_snapshot(date, out_path):
    url = f"{BASE_URL}/{CITY_PATH}/{date}/data/listings.csv.gz"
    print(f"Downloading {url} ...")
    req = Request(url, headers=BROWSER_HEADERS)
    with urlopen(req, timeout=120) as resp:
        gz_path = out_path.with_suffix(".csv.gz")
        with open(gz_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink()
    print(f"Saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=None, help="Snapshot date, e.g. 2026-06-05")
    parser.add_argument("--list-snapshots", action="store_true",
                         help="Print the discovered current snapshot URL and exit, without downloading")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / "listings.csv"

    dates_to_try = []
    if args.date:
        dates_to_try = [args.date]
    else:
        print("Discovering current NYC snapshot date from insideairbnb.com ...")
        discovered = discover_current_snapshot_date()
        if discovered:
            print(f"  found snapshot: {discovered}")
            dates_to_try.append(discovered)
        else:
            print("  auto-discovery failed, will try known fallback dates instead")
        dates_to_try += [d for d in FALLBACK_SNAPSHOTS if d not in dates_to_try]

    if args.list_snapshots:
        if dates_to_try:
            print(f"{BASE_URL}/{CITY_PATH}/{dates_to_try[0]}/data/listings.csv.gz")
        sys.exit(0)

    for date in dates_to_try:
        try:
            download_snapshot(date, out_path)
            return
        except HTTPError as e:
            print(f"  snapshot {date} failed: HTTP {e.code}", file=sys.stderr)
        except URLError as e:
            print(f"  snapshot {date} failed: {e.reason}", file=sys.stderr)

    print(
        "\nCould not auto-download (this can happen behind a corporate "
        "proxy/firewall that blocks or intercepts the request even with "
        "browser-like headers). Please grab the file manually instead:\n"
        "  1. Go to https://insideairbnb.com/get-the-data/\n"
        "  2. Find 'New York City, New York, United States'\n"
        "  3. Download the 'listings.csv.gz' row labeled 'Detailed Listings data'\n"
        "     (NOT the smaller 'listings.csv' under 'visualisations' -- that's\n"
        "     the summary file and is missing columns this project uses,\n"
        "     e.g. description, amenities, bathrooms_text)\n"
        f"  4. Unzip it and place the .csv at: {out_path}\n"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()