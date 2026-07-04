import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from config import CHICAGO_CRIME_API, RAW_CRIME_CSV, ensure_dirs


DEFAULT_COLUMNS = [
    "id",
    "date",
    "primary_type",
    "description",
    "location_description",
    "arrest",
    "domestic",
    "beat",
    "district",
    "ward",
    "community_area",
    "latitude",
    "longitude",
]


def fetch_page(start_date: str, end_date: str, page_size: int, offset: int, retries: int = 3) -> list[dict]:
    """Fetch event-level Chicago crime records from the official Socrata API."""
    where = (
        f"date between '{start_date}T00:00:00' and '{end_date}T23:59:59' "
        "and latitude is not null and longitude is not null "
        "and community_area is not null"
    )
    params = {
        "$select": ",".join(DEFAULT_COLUMNS),
        "$where": where,
        "$limit": page_size,
        "$offset": offset,
        "$order": "date",
    }
    url = f"{CHICAGO_CRIME_API}?{urlencode(params)}"
    for attempt in range(retries):
        try:
            with urlopen(url, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return []


def fetch_chicago_crimes(start_date: str, end_date: str, limit: int, output: Path, page_size: int) -> pd.DataFrame:
    records: list[dict] = []
    offset = 0
    while len(records) < limit:
        remaining = limit - len(records)
        batch_size = min(page_size, remaining)
        batch = fetch_page(start_date, end_date, batch_size, offset)
        if not batch:
            break
        records.extend(batch)
        offset += len(batch)
        print(f"Fetched {len(records):,} rows...")
        if len(batch) < batch_size:
            break
    df = pd.DataFrame(records)
    if not df.empty and "id" in df.columns:
        df = df.drop_duplicates(subset=["id"]).sort_values("date")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Chicago crime data for the MVP.")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2024-12-31")
    parser.add_argument("--limit", type=int, default=200_000)
    parser.add_argument("--page-size", type=int, default=50_000)
    parser.add_argument("--output", type=Path, default=RAW_CRIME_CSV)
    args = parser.parse_args()

    ensure_dirs()
    df = fetch_chicago_crimes(args.start_date, args.end_date, args.limit, args.output, args.page_size)
    print(f"Saved {len(df):,} rows to {args.output}")
    if not df.empty:
        print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
