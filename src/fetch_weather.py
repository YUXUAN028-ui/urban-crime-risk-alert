import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from config import (
    CHICAGO_LATITUDE,
    CHICAGO_LONGITUDE,
    OPEN_METEO_ARCHIVE_API,
    RAW_WEATHER_CSV,
    TIME_BUCKET_HOURS,
    ensure_dirs,
)


HOURLY_VARIABLES = [
    "temperature_2m",
    "precipitation",
    "wind_speed_10m",
]


def fetch_weather(start_date: str, end_date: str) -> dict:
    params = {
        "latitude": CHICAGO_LATITUDE,
        "longitude": CHICAGO_LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "America/Chicago",
    }
    url = f"{OPEN_METEO_ARCHIVE_API}?{urlencode(params)}"
    with urlopen(url, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def weather_to_bucket_frame(payload: dict) -> pd.DataFrame:
    hourly = payload.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError("Weather payload missing hourly time series.")

    df = pd.DataFrame(hourly)
    df["weather_ts"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["weather_ts"])
    df["event_date"] = df["weather_ts"].dt.date
    df["time_bucket"] = (df["weather_ts"].dt.hour // TIME_BUCKET_HOURS).astype(int)

    out = (
        df.groupby(["event_date", "time_bucket"])
        .agg(
            temperature_2m_mean=("temperature_2m", "mean"),
            precipitation_sum=("precipitation", "sum"),
            wind_speed_10m_mean=("wind_speed_10m", "mean"),
        )
        .reset_index()
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch hourly Chicago weather and aggregate to 3-hour buckets.")
    parser.add_argument("--start-date", default="2024-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output", type=Path, default=RAW_WEATHER_CSV)
    args = parser.parse_args()

    ensure_dirs()
    payload = fetch_weather(args.start_date, args.end_date)
    weather = weather_to_bucket_frame(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(args.output, index=False)
    print(f"Saved weather bucket table {weather.shape} to {args.output}")
    print(weather.head().to_string(index=False))


if __name__ == "__main__":
    main()
