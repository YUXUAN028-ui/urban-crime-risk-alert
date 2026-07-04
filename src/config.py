from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

CHICAGO_CRIME_API = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"

RAW_CRIME_CSV = RAW_DIR / "chicago_crimes.csv"
RAW_SOCIOECONOMIC_CSV = RAW_DIR / "chicago_socioeconomic.csv"
RAW_BOUNDARIES_GEOJSON = RAW_DIR / "chicago_community_areas.geojson"
RAW_WEATHER_CSV = RAW_DIR / "chicago_weather_hourly.csv"
FEATURE_TABLE_CSV = PROCESSED_DIR / "crime_area_time_features.csv"
METRICS_JSON = REPORT_DIR / "metrics.json"
FEATURE_IMPORTANCE_CSV = REPORT_DIR / "feature_importance.csv"
REGRESSOR_MODEL = MODEL_DIR / "count_regressor.joblib"
RISK_CLASSIFIER_MODEL = MODEL_DIR / "high_risk_classifier.joblib"
TYPE_CLASSIFIER_MODEL = MODEL_DIR / "crime_type_classifier.joblib"

TIME_BUCKET_HOURS = 3
RISK_QUANTILE = 0.80
RANDOM_STATE = 42

CHICAGO_SOCIOECONOMIC_API = "https://data.cityofchicago.org/resource/kn9c-c2s2.json"
CHICAGO_BOUNDARIES_GEOJSON = "https://data.cityofchicago.org/resource/cauq-8yn6.json?$limit=100"
OPEN_METEO_ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
CHICAGO_LATITUDE = 41.8781
CHICAGO_LONGITUDE = -87.6298


def ensure_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
