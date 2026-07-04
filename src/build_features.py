import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import (
    FEATURE_TABLE_CSV,
    RAW_CRIME_CSV,
    RAW_SOCIOECONOMIC_CSV,
    RAW_WEATHER_CSV,
    TIME_BUCKET_HOURS,
    ensure_dirs,
)


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run fetch_data.py first.")
    df = pd.read_csv(path)
    required = {"date", "primary_type", "community_area", "latitude", "longitude"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def prepare_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["event_ts"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["event_ts", "primary_type", "community_area"])
    df["community_area"] = df["community_area"].astype(str)
    df["event_date"] = df["event_ts"].dt.date
    df["hour"] = df["event_ts"].dt.hour
    df["time_bucket"] = (df["hour"] // TIME_BUCKET_HOURS).astype(int)
    df["day_of_week"] = df["event_ts"].dt.dayofweek
    df["month"] = df["event_ts"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def build_area_time_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Create a dense community_area x date x time_bucket table."""
    counts = (
        events.groupby(["community_area", "event_date", "time_bucket"])
        .size()
        .rename("crime_count")
        .reset_index()
    )

    type_counts = (
        events.groupby(["community_area", "event_date", "time_bucket", "primary_type"])
        .size()
        .rename("type_count")
        .reset_index()
    )
    idx = type_counts.groupby(["community_area", "event_date", "time_bucket"])["type_count"].idxmax()
    top_types = type_counts.loc[idx, ["community_area", "event_date", "time_bucket", "primary_type"]]
    top_types = top_types.rename(columns={"primary_type": "top_crime_type"})

    all_areas = sorted(events["community_area"].unique())
    all_dates = pd.date_range(events["event_ts"].min().date(), events["event_ts"].max().date(), freq="D").date
    all_buckets = list(range(24 // TIME_BUCKET_HOURS))

    dense_index = pd.MultiIndex.from_product(
        [all_areas, all_dates, all_buckets],
        names=["community_area", "event_date", "time_bucket"],
    )
    frame = dense_index.to_frame(index=False)
    frame = frame.merge(counts, on=["community_area", "event_date", "time_bucket"], how="left")
    frame = frame.merge(top_types, on=["community_area", "event_date", "time_bucket"], how="left")
    frame["crime_count"] = frame["crime_count"].fillna(0).astype(int)
    frame["top_crime_type"] = frame["top_crime_type"].fillna("NO_CRIME")
    return frame


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    ts = pd.to_datetime(frame["event_date"])
    frame["day_of_week"] = ts.dt.dayofweek
    frame["month"] = ts.dt.month
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    frame["bucket_sin"] = np.sin(2 * np.pi * frame["time_bucket"] / (24 // TIME_BUCKET_HOURS))
    frame["bucket_cos"] = np.cos(2 * np.pi * frame["time_bucket"] / (24 // TIME_BUCKET_HOURS))
    frame["month_sin"] = np.sin(2 * np.pi * frame["month"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month"] / 12)
    return frame


def add_holiday_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    dates = pd.to_datetime(frame["event_date"])
    calendar = USFederalHolidayCalendar()
    holidays = calendar.holidays(start=dates.min() - pd.Timedelta(days=1), end=dates.max() + pd.Timedelta(days=1))
    holiday_dates = set(holidays.normalize())
    normalized = dates.dt.normalize()

    frame["is_us_federal_holiday"] = normalized.isin(holiday_dates).astype(int)
    frame["is_day_before_holiday"] = (normalized + pd.Timedelta(days=1)).isin(holiday_dates).astype(int)
    frame["is_day_after_holiday"] = (normalized - pd.Timedelta(days=1)).isin(holiday_dates).astype(int)
    return frame


def add_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values(["community_area", "time_bucket", "event_date"]).reset_index(drop=True)
    groups = frame.groupby(["community_area", "time_bucket"], group_keys=False)

    frame["count_lag_1"] = groups["crime_count"].shift(1)
    frame["count_lag_7"] = groups["crime_count"].shift(7)
    frame["rolling_7_mean"] = groups["crime_count"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    frame["rolling_28_mean"] = groups["crime_count"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean()
    )
    frame["rolling_28_std"] = groups["crime_count"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).std()
    )

    area_groups = frame.sort_values(["community_area", "event_date", "time_bucket"]).groupby("community_area")
    frame["area_recent_7_mean"] = area_groups["crime_count"].transform(
        lambda s: s.shift(1).rolling(7 * (24 // TIME_BUCKET_HOURS), min_periods=8).mean()
    )

    fill_cols = [
        "count_lag_1",
        "count_lag_7",
        "rolling_7_mean",
        "rolling_28_mean",
        "rolling_28_std",
        "area_recent_7_mean",
    ]
    frame[fill_cols] = frame[fill_cols].fillna(0)
    return frame


def add_socioeconomic_features(frame: pd.DataFrame, socioeconomic_path: Path) -> pd.DataFrame:
    if not socioeconomic_path.exists():
        print(f"Socioeconomic file not found at {socioeconomic_path}; skipping join.")
        return frame

    socio = pd.read_csv(socioeconomic_path)
    if "community_area_number" not in socio.columns and "ca" not in socio.columns:
        print("Socioeconomic file missing community area id; skipping join.")
        return frame

    if "community_area_number" not in socio.columns and "ca" in socio.columns:
        socio["community_area_number"] = socio["ca"]

    rename_map = {
        "community_area_number": "community_area",
        "percent_of_housing_crowded": "pct_housing_crowded",
        "percent_households_below_poverty": "pct_households_below_poverty",
        "percent_aged_16_unemployed": "pct_aged_16_unemployed",
        "percent_aged_25_without_high_school_diploma": "pct_no_high_school_diploma",
        "percent_aged_under_18_or_over_64": "pct_dependent_age",
        "per_capita_income_": "per_capita_income",
        "hardship_index": "hardship_index",
    }
    keep = [c for c in rename_map if c in socio.columns]
    socio = socio[keep].rename(columns=rename_map)
    socio["community_area"] = pd.to_numeric(socio["community_area"], errors="coerce").astype("Int64").astype(str)

    for col in socio.columns:
        if col != "community_area":
            socio[col] = pd.to_numeric(socio[col], errors="coerce")

    out = frame.merge(socio, on="community_area", how="left")
    numeric_cols = [c for c in socio.columns if c != "community_area"]
    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median(numeric_only=True))
    return out


def add_weather_features(frame: pd.DataFrame, weather_path: Path) -> pd.DataFrame:
    if not weather_path.exists():
        print(f"Weather file not found at {weather_path}; filling weather features with zeros.")
        frame = frame.copy()
        frame["temperature_2m_mean"] = 0.0
        frame["precipitation_sum"] = 0.0
        frame["wind_speed_10m_mean"] = 0.0
        return frame

    weather = pd.read_csv(weather_path)
    required = {"event_date", "time_bucket", "temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"}
    missing = required.difference(weather.columns)
    if missing:
        raise ValueError(f"Weather table missing required columns: {sorted(missing)}")

    weather = weather.copy()
    weather["event_date"] = pd.to_datetime(weather["event_date"]).dt.date
    weather["time_bucket"] = pd.to_numeric(weather["time_bucket"], errors="coerce").astype("Int64")
    for col in ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    out = frame.merge(weather, on=["event_date", "time_bucket"], how="left")
    weather_cols = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"]
    out[weather_cols] = out[weather_cols].fillna(out[weather_cols].median(numeric_only=True))
    return out


def build_features(raw_path: Path, output_path: Path, socioeconomic_path: Path, weather_path: Path) -> pd.DataFrame:
    raw = load_raw(raw_path)
    events = prepare_events(raw)
    frame = build_area_time_frame(events)
    frame = add_time_features(frame)
    frame = add_holiday_features(frame)
    frame = add_history_features(frame)
    frame = add_socioeconomic_features(frame, socioeconomic_path)
    frame = add_weather_features(frame, weather_path)
    frame = frame.sort_values(["event_date", "time_bucket", "community_area"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Build area-time features for crime risk prediction.")
    parser.add_argument("--input", type=Path, default=RAW_CRIME_CSV)
    parser.add_argument("--output", type=Path, default=FEATURE_TABLE_CSV)
    parser.add_argument("--socioeconomic", type=Path, default=RAW_SOCIOECONOMIC_CSV)
    parser.add_argument("--weather", type=Path, default=RAW_WEATHER_CSV)
    args = parser.parse_args()

    ensure_dirs()
    frame = build_features(args.input, args.output, args.socioeconomic, args.weather)
    print(f"Saved feature table {frame.shape} to {args.output}")
    print(frame.head().to_string(index=False))


if __name__ == "__main__":
    main()
