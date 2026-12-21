import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(r"C:\Users\Anubhav Tyagi\Downloads\Exam_Score_Prediction.csv")
MODEL_PATH = BASE_DIR / "exam_score_model.pkl"
REPORT_PATH = BASE_DIR / "model_report.json"

FEATURES = [
    "age",
    "gender",
    "course",
    "study_hours",
    "class_attendance",
    "internet_access",
    "sleep_hours",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]
CATEGORICAL = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty",
]
NUMERIC = [column for column in FEATURES if column not in CATEGORICAL]


def metrics(model, features, target):
    predictions = model.predict(features)
    return {
        "r2": float(r2_score(target, predictions)),
        "mae": float(mean_absolute_error(target, predictions)),
        "rmse": float(mean_squared_error(target, predictions) ** 0.5),
    }


def main():
    data = pd.read_csv(DATA_PATH)
    missing = [column for column in FEATURES + ["exam_score"] if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data[FEATURES + ["exam_score"]].isna().any().any():
        raise ValueError("Dataset contains missing values in model columns")

    features = data[FEATURES]
    target = data["exam_score"]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    sparse_preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                CATEGORICAL,
            ),
        ]
    )
    dense_preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )

    candidates = {
        "ridge": Pipeline(
            [
                ("preprocessor", sparse_preprocessor),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "extra_trees": Pipeline(
            [
                ("preprocessor", dense_preprocessor),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=250,
                        min_samples_leaf=2,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocessor", dense_preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=2,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("preprocessor", sparse_preprocessor),
                (
                    "model",
                    xgb.XGBRegressor(
                        objective="reg:squarederror",
                        n_estimators=500,
                        learning_rate=0.04,
                        max_depth=5,
                        min_child_weight=3,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results = {}
    for name, candidate in candidates.items():
        print(f"Training {name}...", flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            candidate.fit(train_x, train_y)
        results[name] = metrics(candidate, test_x, test_y)
        print(name, results[name], flush=True)

    best_name = max(results, key=lambda name: results[name]["r2"])
    best_model = candidates[best_name]
    bundle = {
        "pipeline": best_model,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "numeric": NUMERIC,
        "model_name": best_name,
    }
    with MODEL_PATH.open("wb") as file:
        pickle.dump(bundle, file)

    report = {
        "dataset": str(DATA_PATH),
        "rows": int(len(data)),
        "train_rows": int(len(train_x)),
        "test_rows": int(len(test_x)),
        "best_model": best_name,
        "results": results,
        "categories": {
            column: sorted(data[column].dropna().unique().tolist())
            for column in CATEGORICAL
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Best model:", best_name, results[best_name])


if __name__ == "__main__":
    main()
