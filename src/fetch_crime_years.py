import argparse
from pathlib import Path

import pandas as pd

from config import RAW_CRIME_CSV, RAW_DIR, ensure_dirs
from fetch_data import fetch_chicago_crimes


def month_starts(start_date: str, end_date: str) -> list[pd.Timestamp]:
    start = pd.Timestamp(start_date).to_period("M").to_timestamp()
    end = pd.Timestamp(end_date).to_period("M").to_timestamp()
    return list(pd.date_range(start, end, freq="MS"))


def fetch_monthly(start_date: str, end_date: str, output: Path, page_size: int, monthly_limit: int) -> pd.DataFrame:
    chunk_dir = RAW_DIR / "crime_monthly"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    frames = []

    for month_start in month_starts(start_date, end_date):
        month_end = month_start + pd.offsets.MonthEnd(0)
        chunk_start = max(month_start, pd.Timestamp(start_date))
        chunk_end = min(month_end, pd.Timestamp(end_date))
        chunk_path = chunk_dir / f"chicago_crimes_{chunk_start:%Y_%m}.csv"

        if chunk_path.exists():
            month_df = pd.read_csv(chunk_path)
            print(f"Using cached {chunk_path.name}: {len(month_df):,} rows")
        else:
            print(f"Fetching {chunk_start.date()} to {chunk_end.date()}...")
            month_df = fetch_chicago_crimes(
                str(chunk_start.date()),
                str(chunk_end.date()),
                monthly_limit,
                chunk_path,
                page_size,
            )
            print(f"Saved monthly chunk {chunk_path.name}: {len(month_df):,} rows")
        frames.append(month_df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if "id" in combined.columns:
        combined = combined.drop_duplicates(subset=["id"])
    if "date" in combined.columns:
        combined = combined.sort_values("date")
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Chicago crimes in monthly chunks and merge them.")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output", type=Path, default=RAW_CRIME_CSV)
    parser.add_argument("--page-size", type=int, default=5_000)
    parser.add_argument("--monthly-limit", type=int, default=60_000)
    args = parser.parse_args()

    ensure_dirs()
    df = fetch_monthly(args.start_date, args.end_date, args.output, args.page_size, args.monthly_limit)
    print(f"Saved combined crime table {len(df):,} rows to {args.output}")
    if not df.empty:
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")


if __name__ == "__main__":
    main()
