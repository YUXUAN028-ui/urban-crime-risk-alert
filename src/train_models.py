import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder

from config import (
    FEATURE_IMPORTANCE_CSV,
    FEATURE_TABLE_CSV,
    METRICS_JSON,
    RANDOM_STATE,
    REGRESSOR_MODEL,
    RISK_CLASSIFIER_MODEL,
    RISK_QUANTILE,
    TYPE_CLASSIFIER_MODEL,
    ensure_dirs,
)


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


def load_features(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run build_features.py first.")
    df = pd.read_csv(path)
    df["event_date"] = pd.to_datetime(df["event_date"])
    df["community_area_num"] = pd.to_numeric(df["community_area"], errors="coerce").fillna(-1)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


def time_split(df: pd.DataFrame, train_ratio: float = 0.8):
    unique_dates = sorted(df["event_date"].unique())
    split_idx = int(len(unique_dates) * train_ratio)
    split_date = unique_dates[split_idx]
    train = df[df["event_date"] < split_date].copy()
    test = df[df["event_date"] >= split_date].copy()
    return train, test, pd.Timestamp(split_date)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def train_count_model(train: pd.DataFrame, test: pd.DataFrame) -> tuple[HistGradientBoostingRegressor, dict]:
    x_train, y_train = train[FEATURE_COLUMNS], train["crime_count"]
    x_test, y_test = test[FEATURE_COLUMNS], test["crime_count"]

    baseline_lag7 = test["count_lag_7"].clip(lower=0)
    baseline_roll28 = test["rolling_28_mean"].clip(lower=0)

    model = HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=250,
        max_leaf_nodes=31,
        learning_rate=0.05,
        l2_regularization=0.01,
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test).clip(min=0)

    metrics = {
        "baseline_lag7": regression_metrics(y_test, baseline_lag7),
        "baseline_rolling28": regression_metrics(y_test, baseline_roll28),
        "hist_gradient_boosting_poisson": regression_metrics(y_test, pred),
    }
    return model, metrics


def train_high_risk_model(train: pd.DataFrame, test: pd.DataFrame) -> tuple[HistGradientBoostingClassifier, dict]:
    threshold = train["crime_count"].quantile(RISK_QUANTILE)
    train_y = (train["crime_count"] >= threshold).astype(int)
    test_y = (test["crime_count"] >= threshold).astype(int)

    model = HistGradientBoostingClassifier(
        max_iter=250,
        max_leaf_nodes=31,
        learning_rate=0.05,
        l2_regularization=0.01,
        random_state=RANDOM_STATE,
    )
    model.fit(train[FEATURE_COLUMNS], train_y)
    proba = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    pred = (proba >= 0.5).astype(int)

    top_decile_cutoff = np.quantile(proba, 0.90)
    top_decile = proba >= top_decile_cutoff
    captured_incidents = float(test.loc[top_decile, "crime_count"].sum() / max(test["crime_count"].sum(), 1))

    metrics = {
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(test_y, proba)),
        "precision": float(precision_score(test_y, pred, zero_division=0)),
        "recall": float(recall_score(test_y, pred, zero_division=0)),
        "f1": float(f1_score(test_y, pred, zero_division=0)),
        "top_10pct_predicted_windows_incident_capture": captured_incidents,
    }
    return model, metrics


def train_type_model(train: pd.DataFrame, test: pd.DataFrame) -> tuple[RandomForestClassifier, dict]:
    train_nonzero = train[train["top_crime_type"] != "NO_CRIME"].copy()
    test_nonzero = test[test["top_crime_type"] != "NO_CRIME"].copy()

    top_types = train_nonzero["top_crime_type"].value_counts().head(10).index
    train_nonzero = train_nonzero[train_nonzero["top_crime_type"].isin(top_types)]
    test_nonzero = test_nonzero[test_nonzero["top_crime_type"].isin(top_types)]

    if train_nonzero.empty or test_nonzero.empty:
        model = RandomForestClassifier(random_state=RANDOM_STATE)
        return model, {"skipped": "Not enough non-zero crime type rows."}

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_nonzero["top_crime_type"])
    y_test = encoder.transform(test_nonzero["top_crime_type"])

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train_nonzero[FEATURE_COLUMNS], y_train)
    pred = model.predict(test_nonzero[FEATURE_COLUMNS])

    metrics = {
        "classes": encoder.classes_.tolist(),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_test,
            pred,
            labels=list(range(len(encoder.classes_))),
            target_names=encoder.classes_,
            zero_division=0,
            output_dict=True,
        ),
    }
    return model, metrics


def save_feature_importance(model, test: pd.DataFrame, output: Path) -> None:
    result = permutation_importance(
        model,
        test[FEATURE_COLUMNS],
        test["crime_count"],
        n_repeats=5,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    importance = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": result.importances_mean}).sort_values(
        "importance", ascending=False
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crime risk models.")
    parser.add_argument("--features", type=Path, default=FEATURE_TABLE_CSV)
    args = parser.parse_args()

    ensure_dirs()
    df = load_features(args.features)
    train, test, split_date = time_split(df)
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}; split date: {split_date.date()}")

    count_model, count_metrics = train_count_model(train, test)
    risk_model, risk_metrics = train_high_risk_model(train, test)
    type_model, type_metrics = train_type_model(train, test)

    joblib.dump(count_model, REGRESSOR_MODEL)
    joblib.dump(risk_model, RISK_CLASSIFIER_MODEL)
    joblib.dump(type_model, TYPE_CLASSIFIER_MODEL)

    save_feature_importance(count_model, test, FEATURE_IMPORTANCE_CSV)

    metrics = {
        "split_date": str(split_date.date()),
        "rows": {"train": int(len(train)), "test": int(len(test))},
        "count_prediction": count_metrics,
        "high_risk_prediction": risk_metrics,
        "top_crime_type_prediction": type_metrics,
    }
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2)[:4000])
    print(f"Saved metrics to {METRICS_JSON}")


if __name__ == "__main__":
    main()
