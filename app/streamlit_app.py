import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.spatial import ConvexHull


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "crime_area_time_features.csv"
RAW_CRIMES = ROOT / "data" / "raw" / "chicago_crimes.csv"
SOCIO = ROOT / "data" / "raw" / "chicago_socioeconomic.csv"
METRICS = ROOT / "reports" / "metrics.json"
IMPORTANCE = ROOT / "reports" / "feature_importance.csv"
COUNT_MODEL = ROOT / "models" / "count_regressor.joblib"
RISK_MODEL = ROOT / "models" / "high_risk_classifier.joblib"
TYPE_MODEL = ROOT / "models" / "crime_type_classifier.joblib"

TIME_BUCKET_HOURS = 3
CHICAGO_TZ = ZoneInfo("America/Chicago")

FEATURE_COLUMNS = [
    "community_area_num",
    "time_bucket",
    "day_of_week",
    "month",
    "is_weekend",
    "bucket_sin",
    "bucket_cos",
    "month_sin",
    "month_cos",
    "is_us_federal_holiday",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "count_lag_1",
    "count_lag_7",
    "rolling_7_mean",
    "rolling_28_mean",
    "rolling_28_std",
    "area_recent_7_mean",
    "pct_housing_crowded",
    "pct_households_below_poverty",
    "pct_aged_16_unemployed",
    "pct_no_high_school_diploma",
    "pct_dependent_age",
    "per_capita_income",
    "hardship_index",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
]

SOCIO_LABELS = {
    "pct_housing_crowded": "Crowded Housing (%)",
    "pct_households_below_poverty": "Poverty Rate (%)",
    "pct_aged_16_unemployed": "Unemployment Rate (%)",
    "pct_no_high_school_diploma": "No High School Diploma (%)",
    "pct_dependent_age": "Dependent Age Population (%)",
    "per_capita_income": "Per Capita Income",
    "hardship_index": "Hardship Index",
}


st.set_page_config(page_title="Urban Crime Risk Alert System", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --surface: #f7f8fa;
        --panel: #ffffff;
        --ink: #1f2933;
        --muted: #667085;
        --line: #e5e7eb;
        --risk: #b42318;
        --warn: #b54708;
        --ok: #027a48;
    }
    .stApp {
        background: var(--surface);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(247, 248, 250, 0.92);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    .app-title {
        font-size: 2rem;
        font-weight: 760;
        line-height: 1.18;
        margin: 0 0 .35rem 0;
    }
    .app-subtitle {
        color: var(--muted);
        font-size: .98rem;
        max-width: 860px;
        margin-bottom: 1rem;
    }
    .status-strip {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .75rem;
        margin: .75rem 0 1rem 0;
    }
    .status-cell {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: .85rem .95rem;
    }
    .status-label {
        color: var(--muted);
        font-size: .78rem;
        margin-bottom: .25rem;
    }
    .status-value {
        font-size: 1.22rem;
        font-weight: 720;
    }
    .risk-high {
        color: var(--risk);
        font-weight: 720;
    }
    .risk-mid {
        color: var(--warn);
        font-weight: 720;
    }
    .risk-low {
        color: var(--ok);
        font-weight: 720;
    }
    .note {
        color: var(--muted);
        font-size: .86rem;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: .75rem .85rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    @media (max-width: 900px) {
        .status-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 520px) {
        .status-strip { grid-template-columns: 1fr; }
        .app-title { font-size: 1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_feature_table() -> pd.DataFrame:
    if not FEATURES.exists():
        return pd.DataFrame()
    df = pd.read_csv(FEATURES, parse_dates=["event_date"])
    df["community_area"] = pd.to_numeric(df["community_area"], errors="coerce").astype("Int64").astype(str)
    df["community_area_num"] = pd.to_numeric(df["community_area"], errors="coerce").fillna(-1)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


@st.cache_data
def load_socio() -> pd.DataFrame:
    if not SOCIO.exists():
        return pd.DataFrame()
    socio = pd.read_csv(SOCIO)
    socio["community_area"] = pd.to_numeric(socio["ca"], errors="coerce").astype("Int64").astype(str)
    return socio


@st.cache_data
def load_centroids() -> pd.DataFrame:
    if not RAW_CRIMES.exists():
        return pd.DataFrame(columns=["community_area", "lat", "lon", "raw_events"])
    raw = pd.read_csv(RAW_CRIMES, usecols=["community_area", "latitude", "longitude"])
    raw["community_area"] = pd.to_numeric(raw["community_area"], errors="coerce").astype("Int64").astype(str)
    raw["latitude"] = pd.to_numeric(raw["latitude"], errors="coerce")
    raw["longitude"] = pd.to_numeric(raw["longitude"], errors="coerce")
    raw = raw.dropna(subset=["community_area", "latitude", "longitude"])
    centroids = (
        raw.groupby("community_area")
        .agg(lat=("latitude", "median"), lon=("longitude", "median"), raw_events=("latitude", "size"))
        .reset_index()
    )
    return centroids


@st.cache_data
def load_area_footprints() -> dict:
    if not RAW_CRIMES.exists():
        return {"type": "FeatureCollection", "features": []}
    raw = pd.read_csv(RAW_CRIMES, usecols=["community_area", "latitude", "longitude"])
    raw["community_area"] = pd.to_numeric(raw["community_area"], errors="coerce").astype("Int64").astype(str)
    raw["latitude"] = pd.to_numeric(raw["latitude"], errors="coerce")
    raw["longitude"] = pd.to_numeric(raw["longitude"], errors="coerce")
    raw = raw.dropna(subset=["community_area", "latitude", "longitude"])

    features = []
    for area, group in raw.groupby("community_area"):
        if len(group) < 8:
            continue
        lat_low, lat_high = group["latitude"].quantile([0.02, 0.98])
        lon_low, lon_high = group["longitude"].quantile([0.02, 0.98])
        clipped = group[
            group["latitude"].between(lat_low, lat_high)
            & group["longitude"].between(lon_low, lon_high)
        ]
        points = clipped[["longitude", "latitude"]].drop_duplicates().to_numpy()
        if len(points) < 3:
            continue
        hull = ConvexHull(points)
        ring = points[hull.vertices].tolist()
        ring.append(ring[0])
        features.append(
            {
                "type": "Feature",
                "properties": {"community_area": str(area)},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        )
    return {"type": "FeatureCollection", "features": features}


@st.cache_resource
def load_models():
    models = {}
    if COUNT_MODEL.exists():
        models["count"] = joblib.load(COUNT_MODEL)
    if RISK_MODEL.exists():
        models["risk"] = joblib.load(RISK_MODEL)
    if TYPE_MODEL.exists():
        models["type"] = joblib.load(TYPE_MODEL)
    return models


@st.cache_data
def load_metrics() -> dict:
    if not METRICS.exists():
        return {}
    return json.loads(METRICS.read_text(encoding="utf-8"))


@st.cache_data
def load_importance() -> pd.DataFrame:
    if not IMPORTANCE.exists():
        return pd.DataFrame(columns=["feature", "importance"])
    return pd.read_csv(IMPORTANCE)


def bucket_label(bucket: int) -> str:
    start = int(bucket) * TIME_BUCKET_HOURS
    end = start + TIME_BUCKET_HOURS
    return f"{start:02d}:00-{end:02d}:00"


def risk_band(probability: float) -> tuple[str, str]:
    if probability >= 0.65:
        return "High Risk", "risk-high"
    if probability >= 0.38:
        return "Medium Risk", "risk-mid"
    return "Low Risk", "risk-low"


def selected_datetime(mode: str, manual_date, manual_bucket: int) -> tuple[datetime, int]:
    if mode == "Current Chicago Time":
        now = datetime.now(CHICAGO_TZ)
        return now, now.hour // TIME_BUCKET_HOURS
    dt = datetime.combine(manual_date, datetime.min.time(), tzinfo=CHICAGO_TZ)
    return dt, manual_bucket


def build_prediction_frame(df: pd.DataFrame, target_dt: datetime, bucket: int) -> pd.DataFrame:
    df = df.copy()
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0

    latest = (
        df[df["time_bucket"] == bucket]
        .sort_values(["community_area", "event_date"])
        .groupby("community_area", as_index=False)
        .tail(1)
        .copy()
    )
    if latest.empty:
        latest = df.sort_values(["community_area", "event_date"]).groupby("community_area", as_index=False).tail(1).copy()
        latest["time_bucket"] = bucket

    latest["event_date"] = pd.Timestamp(target_dt.date())
    latest["day_of_week"] = target_dt.weekday()
    latest["month"] = target_dt.month
    latest["is_weekend"] = int(target_dt.weekday() in [5, 6])
    latest["bucket_sin"] = np.sin(2 * np.pi * bucket / (24 // TIME_BUCKET_HOURS))
    latest["bucket_cos"] = np.cos(2 * np.pi * bucket / (24 // TIME_BUCKET_HOURS))
    latest["month_sin"] = np.sin(2 * np.pi * target_dt.month / 12)
    latest["month_cos"] = np.cos(2 * np.pi * target_dt.month / 12)

    calendar = USFederalHolidayCalendar()
    target_date = pd.Timestamp(target_dt.date())
    holidays = set(
        calendar.holidays(start=target_date - pd.Timedelta(days=1), end=target_date + pd.Timedelta(days=1)).normalize()
    )
    latest["is_us_federal_holiday"] = int(target_date.normalize() in holidays)
    latest["is_day_before_holiday"] = int((target_date + pd.Timedelta(days=1)).normalize() in holidays)
    latest["is_day_after_holiday"] = int((target_date - pd.Timedelta(days=1)).normalize() in holidays)

    weather_cols = ["temperature_2m_mean", "precipitation_sum", "wind_speed_10m_mean"]
    weather_candidates = df[(df["month"] == target_dt.month) & (df["time_bucket"] == bucket)]
    if weather_candidates.empty:
        weather_candidates = df[df["time_bucket"] == bucket]
    for col in weather_cols:
        if col in df.columns:
            latest[col] = float(weather_candidates[col].median())
    for col in FEATURE_COLUMNS:
        if col not in latest.columns:
            latest[col] = 0
    return latest


def attach_area_names(frame: pd.DataFrame, socio: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if not socio.empty:
        out = out.merge(socio[["community_area", "community_area_name"]], on="community_area", how="left")
    else:
        out["community_area_name"] = np.nan

    out["area_label"] = out.apply(
        lambda row: f"{row['community_area']} · {row['community_area_name']}"
        if pd.notna(row.get("community_area_name"))
        else f"Area {row['community_area']}",
        axis=1,
    )
    if not centroids.empty:
        out = out.merge(centroids, on="community_area", how="left")
    return out


def add_predictions(frame: pd.DataFrame, models: dict, metrics: dict) -> pd.DataFrame:
    out = frame.copy()
    x = out[FEATURE_COLUMNS].fillna(0)

    if "count" in models:
        out["predicted_count"] = models["count"].predict(x).clip(min=0)
    else:
        out["predicted_count"] = out["rolling_28_mean"].clip(lower=0)

    if "risk" in models:
        out["risk_probability"] = models["risk"].predict_proba(x)[:, 1]
    else:
        max_count = max(float(out["predicted_count"].max()), 1)
        out["risk_probability"] = (out["predicted_count"] / max_count).clip(0, 1)

    classes = metrics.get("top_crime_type_prediction", {}).get("classes", [])
    if "type" in models and classes:
        proba = models["type"].predict_proba(x)
        top_indices = np.argsort(proba, axis=1)[:, -3:][:, ::-1]
        labels = []
        for row_idx, indices in enumerate(top_indices):
            labels.append(
                " / ".join(
                    f"{classes[i]} {proba[row_idx, i]:.0%}"
                    for i in indices
                    if i < len(classes)
                )
            )
        out["top_type_forecast"] = labels
    else:
        out["top_type_forecast"] = out["top_crime_type"].replace("NO_CRIME", "Insufficient history")

    out[["risk_label", "risk_class"]] = out["risk_probability"].apply(lambda p: pd.Series(risk_band(float(p))))
    return out.sort_values("risk_probability", ascending=False).reset_index(drop=True)


def render_metric(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def make_map(predictions: pd.DataFrame, footprints: dict) -> go.Figure:
    map_df = predictions.dropna(subset=["lat", "lon"]).copy()
    if map_df.empty and not footprints.get("features"):
        return go.Figure()
    if footprints.get("features"):
        fig = px.choropleth_map(
            predictions,
            geojson=footprints,
            locations="community_area",
            featureidkey="properties.community_area",
            color="risk_probability",
            hover_name="area_label",
            hover_data={
                "risk_probability": ":.1%",
                "predicted_count": ":.2f",
                "top_type_forecast": True,
                "community_area": False,
            },
            color_continuous_scale=["#2f7d32", "#f2a93b", "#b42318"],
            map_style="carto-positron",
            zoom=9,
            center={"lat": 41.86, "lon": -87.68},
            opacity=0.68,
            height=590,
        )
        fig.update_traces(marker_line_width=0.7, marker_line_color="#ffffff")
        if not map_df.empty:
            fig.add_trace(
                go.Scattermap(
                    lat=map_df["lat"],
                    lon=map_df["lon"],
                    mode="markers",
                    marker=dict(size=5, color="#1f2933", opacity=0.55),
                    text=map_df["area_label"],
                    hovertemplate="%{text}<extra>Community centroid</extra>",
                    showlegend=False,
                )
            )
    else:
        fig = px.scatter_map(
            map_df,
            lat="lat",
            lon="lon",
            color="risk_probability",
            size="predicted_count",
            hover_name="area_label",
            hover_data={
                "risk_probability": ":.1%",
                "predicted_count": ":.2f",
                "top_type_forecast": True,
                "lat": False,
                "lon": False,
            },
            color_continuous_scale=["#2f7d32", "#f2a93b", "#b42318"],
            size_max=28,
            zoom=9,
            height=590,
        )
    fig.update_layout(
        map_style="carto-positron",
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title="High-risk probability"),
    )
    return fig


df = load_feature_table()
if df.empty:
    st.warning("Feature table not found. Run `python3 src/build_features.py` first.")
    st.stop()

socio = load_socio()
centroids = load_centroids()
footprints = load_area_footprints()
models = load_models()
metrics = load_metrics()
importance = load_importance()

st.markdown('<h1 class="app-title">Urban Crime Risk Alert and Explainable Analytics System</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">An area-level risk forecasting prototype built on Chicago event-level crime data. It predicts 3-hour community risk windows, surfaces current alerts, maps spatial risk, profiles neighborhoods, and explains model signals without making individual-level predictions.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Alert Settings")
    time_mode = st.radio("Forecast Time", ["Current Chicago Time", "Manual Selection"], horizontal=False)
    manual_date = st.date_input("Manual Date", value=df["event_date"].max().date(), disabled=time_mode == "Current Chicago Time")
    manual_bucket = st.slider("Manual 3-Hour Window", 0, 7, 4, format="%d", disabled=time_mode == "Current Chicago Time")
    target_dt, active_bucket = selected_datetime(time_mode, manual_date, manual_bucket)

    base = build_prediction_frame(df, target_dt, active_bucket)
    base = attach_area_names(base, socio, centroids)
    predictions = add_predictions(base, models, metrics)

    area_options = predictions["area_label"].tolist()
    default_idx = 0
    selected_label = st.selectbox("Community", area_options, index=default_idx)
    selected_area = predictions[predictions["area_label"] == selected_label].iloc[0]

    st.divider()
    st.caption("Spatial unit: Chicago community area. Community names come from official socioeconomic data; mapped polygons are event-footprint approximations.")

active_label = bucket_label(active_bucket)
top_area = predictions.iloc[0]
high_count = int((predictions["risk_probability"] >= 0.65).sum())
mid_count = int(((predictions["risk_probability"] >= 0.38) & (predictions["risk_probability"] < 0.65)).sum())
selected_risk_label, selected_risk_class = risk_band(float(selected_area["risk_probability"]))

st.markdown(
    f"""
    <div class="status-strip">
      <div class="status-cell">
        <div class="status-label">Forecast Window</div>
        <div class="status-value">{target_dt.strftime('%Y-%m-%d')} · {active_label}</div>
      </div>
      <div class="status-cell">
        <div class="status-label">Highest-Risk Community</div>
        <div class="status-value">{top_area['area_label']}</div>
      </div>
      <div class="status-cell">
        <div class="status-label">High / Medium Risk Communities</div>
        <div class="status-value"><span class="risk-high">{high_count}</span> / <span class="risk-mid">{mid_count}</span></div>
      </div>
      <div class="status-cell">
        <div class="status-label">Selected Community</div>
        <div class="status-value"><span class="{selected_risk_class}">{selected_risk_label}</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_alert, tab_map, tab_area, tab_model = st.tabs(["Current Alert", "Spatial Map", "Community Profile", "Model Insights"])

with tab_alert:
    left, right = st.columns([1.45, 1], gap="large")
    with left:
        st.subheader("Current Risk Ranking")
        table = predictions[
            [
                "area_label",
                "risk_label",
                "risk_probability",
                "predicted_count",
                "top_type_forecast",
                "rolling_28_mean",
                "area_recent_7_mean",
            ]
        ].head(15)
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "area_label": st.column_config.TextColumn("Community"),
                "risk_label": st.column_config.TextColumn("Risk Level"),
                "risk_probability": st.column_config.ProgressColumn("High-Risk Probability", format="%.1f", min_value=0, max_value=1),
                "predicted_count": st.column_config.NumberColumn("Predicted Incidents", format="%.2f"),
                "top_type_forecast": st.column_config.TextColumn("Top Crime-Type Forecast"),
                "rolling_28_mean": st.column_config.NumberColumn("28-Window Rolling Mean", format="%.2f"),
                "area_recent_7_mean": st.column_config.NumberColumn("Recent 7-Day Area Mean", format="%.2f"),
            },
        )
        st.markdown(
            '<div class="note">Rows are ranked by the high-risk classifier probability. Predicted incident counts come from the Poisson Gradient Boosting regressor.</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Selected Community Alert")
        c1, c2 = st.columns(2)
        with c1:
            render_metric("Risk Level", selected_risk_label)
            render_metric("Predicted Incidents", f"{selected_area['predicted_count']:.2f}")
        with c2:
            render_metric("High-Risk Probability", f"{selected_area['risk_probability']:.1%}")
            render_metric("28-Window Rolling Mean", f"{selected_area['rolling_28_mean']:.2f}")
        st.write(f"**Community:** {selected_area['area_label']}")
        st.write(f"**Forecast Window:** {active_label}")
        st.write(f"**Crime-Type Alert:** {selected_area['top_type_forecast']}")
        st.markdown(
            '<div class="note">Crime-type output is designed as a Top-K risk alert, not as a claim that a specific incident will occur.</div>',
            unsafe_allow_html=True,
        )

with tab_map:
    st.subheader("Chicago Community Risk Map")
    st.plotly_chart(make_map(predictions, footprints), width="stretch")
    st.markdown(
        '<div class="note">The map uses official community names and event-coordinate footprints to approximate area coverage. This is closer to an area-level view than centroid-only markers, but it is not an official administrative boundary layer.</div>',
        unsafe_allow_html=True,
    )

with tab_area:
    st.subheader(f"{selected_area['area_label']} · Historical Trend and Community Context")
    history = df[
        (df["community_area"] == selected_area["community_area"])
        & (df["time_bucket"] == active_bucket)
    ].sort_values("event_date")
    history_named = attach_area_names(history, socio, pd.DataFrame())

    h1, h2 = st.columns([1.35, 1], gap="large")
    with h1:
        trend = px.line(
            history_named,
            x="event_date",
            y=["crime_count", "rolling_28_mean"],
            labels={"value": "Incidents", "event_date": "Date", "variable": "Metric"},
            title=f"{active_label} Historical Incidents vs. Rolling Mean",
        )
        trend.update_layout(margin=dict(l=0, r=0, t=45, b=0), legend_title_text="")
        st.plotly_chart(trend, width="stretch")

        top_types = (
            history[history["top_crime_type"] != "NO_CRIME"]["top_crime_type"]
            .value_counts()
            .head(8)
            .reset_index()
        )
        top_types.columns = ["crime_type", "windows"]
        if not top_types.empty:
            fig_types = px.bar(
                top_types,
                x="windows",
                y="crime_type",
                orientation="h",
                labels={"windows": "Windows", "crime_type": "Crime Type"},
                title="Historical Top Crime Types",
                color="windows",
                color_continuous_scale=["#dbeafe", "#1d4ed8"],
            )
            fig_types.update_layout(margin=dict(l=0, r=0, t=45, b=0), coloraxis_showscale=False)
            st.plotly_chart(fig_types, width="stretch")

    with h2:
        st.write("**Community Socioeconomic Context**")
        socio_row = selected_area
        for col, label in SOCIO_LABELS.items():
            value = socio_row.get(col, np.nan)
            if pd.isna(value):
                continue
            if col == "per_capita_income":
                st.metric(label, f"${value:,.0f}")
            else:
                st.metric(label, f"{value:.1f}")

with tab_model:
    st.subheader("Model Performance and Explainability")
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        count_metrics = metrics.get("count_prediction", {}).get("hist_gradient_boosting_poisson", {})
        risk_metrics = metrics.get("high_risk_prediction", {})
        with m1:
            render_metric("Count MAE", f"{count_metrics.get('mae', 0):.3f}")
        with m2:
            render_metric("Count RMSE", f"{count_metrics.get('rmse', 0):.3f}")
        with m3:
            render_metric("Average Precision", f"{risk_metrics.get('average_precision', 0):.3f}")
        with m4:
            render_metric("Top 10% Capture", f"{risk_metrics.get('top_10pct_predicted_windows_incident_capture', 0):.1%}")

    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        if not importance.empty:
            imp = importance.head(14).sort_values("importance")
            fig_imp = px.bar(
                imp,
                x="importance",
                y="feature",
                orientation="h",
                labels={"importance": "Permutation Importance", "feature": "Feature"},
                title="Key Drivers of Count Prediction",
                color="importance",
                color_continuous_scale=["#e0f2fe", "#0369a1"],
            )
            fig_imp.update_layout(margin=dict(l=0, r=0, t=45, b=0), coloraxis_showscale=False)
            st.plotly_chart(fig_imp, width="stretch")
        else:
            st.info("Feature importance is not available yet.")

    with c2:
        st.write("**Current Modeling Scope**")
        st.markdown(
            """
            - Spatial unit: Chicago community area
            - Time unit: 3-hour window
            - Count model: Poisson Gradient Boosting
            - Risk model: Gradient Boosting Classifier
            - Validation: time-based split to avoid future leakage
            """
        )
        st.write("**Recommended Next Improvements**")
        st.markdown(
            """
            - Replace event-footprint polygons with stable official boundary GeoJSON
            - Add weather, holidays, and POI features
            - Formalize crime-type output as a Top-3 probability distribution
            - Expand to 1-3 years of data for stronger seasonality learning
            """
        )
