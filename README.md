# Urban Crime Risk Alert and Explainable Analytics System

An end-to-end urban analytics project that forecasts area-time crime risk in Chicago using event-level crime records, socioeconomic context, holiday signals, and weather features.

The system aggregates incidents into `community area x date x 3-hour window` samples, trains count and high-risk prediction models with time-based validation, and serves an English Streamlit dashboard for current risk alerts, spatial risk mapping, community profiling, Top-3 crime-type alerts, and model explainability.

## Highlights

- **Data scale:** 493,456 Chicago crime incidents from 2024-01-01 to 2025-12-31.
- **Modeling table:** 450,296 `community_area x date x 3-hour window` samples.
- **External features:** US federal holiday flags and Open-Meteo historical weather features.
- **Count model:** Poisson Gradient Boosting Regressor.
- **High-risk model:** Gradient Boosting Classifier.
- **Validation:** time-based split to avoid future information leakage.
- **Dashboard:** interactive Streamlit app with English UI.

## Results

Time-based split date: `2025-08-07`

| Task | Metric | Result |
|---|---:|---:|
| Count prediction | MAE | 0.783 |
| Count prediction | RMSE | 1.096 |
| High-risk detection | Average Precision | 0.653 |
| High-risk detection | Precision | 0.680 |
| High-risk detection | Recall | 0.448 |
| High-risk detection | Top 10% risk-window incident capture | 30.6% |

The top crime-type classifier is included as an auxiliary Top-3 alert signal, not as a precise event-type prediction model.

## Data Sources

- Chicago Crimes - 2001 to Present:  
  https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2
- Socrata API endpoint:  
  https://dev.socrata.com/foundry/data.cityofchicago.org/ijzp-q8t2
- Chicago socioeconomic indicators:  
  https://data.cityofchicago.org/Health-Human-Services/Census-Data-Selected-socioeconomic-indicators-in-C/kn9c-c2s2
- Open-Meteo Historical Weather API:  
  https://open-meteo.com/en/docs/historical-weather-api

## Project Structure

```text
.
├── app/
│   └── streamlit_app.py
├── docs/
│   ├── crime_alert_2024_2025_upgrade_zh.md
│   ├── crime_alert_mvp_implementation_zh.md
│   └── crime_alert_project_interview_guide_zh.md
├── reports/
│   ├── feature_importance.csv
│   └── metrics.json
├── src/
│   ├── build_features.py
│   ├── config.py
│   ├── fetch_crime_years.py
│   ├── fetch_data.py
│   ├── fetch_socioeconomic.py
│   ├── fetch_weather.py
│   └── train_models.py
├── .gitignore
├── README.md
└── requirements.txt
```

Large raw data files, processed feature tables, and trained model artifacts are intentionally ignored by Git. They can be reproduced with the commands below.

## Quick Start

Create an environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

Fetch 2024-2025 Chicago crime records in monthly chunks:

```bash
python src/fetch_crime_years.py --start-date 2024-01-01 --end-date 2025-12-31
```

Fetch external data:

```bash
python src/fetch_socioeconomic.py
python src/fetch_weather.py --start-date 2024-01-01 --end-date 2025-12-31
```

Build the modeling table:

```bash
python src/build_features.py
```

Train models:

```bash
python src/train_models.py
```

Run dashboard:

```bash
python -m streamlit run app/streamlit_app.py
```

## Modeling Pipeline

1. Fetch official event-level Chicago crime records through the Socrata API.
2. Aggregate events into `community_area x date x 3-hour window`.
3. Generate target variables:
   - `crime_count`
   - high-risk flag using `crime_count >= 2`
   - top crime type for non-zero windows
4. Engineer temporal, lag, rolling, socioeconomic, holiday, and weather features.
5. Split data by time, not randomly, to avoid future leakage.
6. Train:
   - Poisson Gradient Boosting for count prediction
   - Gradient Boosting Classifier for high-risk prediction
   - Random Forest for auxiliary crime-type alerting
7. Visualize current predictions, community profiles, and feature importance in Streamlit.

## Why Chicago?

Chicago provides high-quality official open crime data with event-level timestamps, crime categories, geographic coordinates, and community-area identifiers. It also provides community-level socioeconomic indicators, making it suitable for spatio-temporal risk forecasting and explainable urban analytics.

This is a Chicago-specific implementation of a general urban crime risk forecasting framework. The same pipeline can be adapted to another city by replacing the crime source, spatial units, socioeconomic indicators, weather coordinates, and map boundaries.

## Ethics Boundary

This project predicts area-level public safety risk, not individual behavior. Socioeconomic variables are used as area-level contextual features for interpretation and should not be treated as causal proof or used for individual profiling.
