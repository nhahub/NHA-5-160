"""Train, evaluate, and track Yield Prediction models with MLflow."""

from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "yield_clean.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "yield_prediction_bundle.joblib"
RESULTS_PATH = PROJECT_ROOT / "reports" / "yield_benchmark_results.json"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
EXPERIMENT_NAME = "SF_DSS_Yield_Prediction"

CATEGORICAL_FEATURES = ["country", "crop_name"]
NUMERIC_FEATURES = ["year", "rainfall_mm", "pesticides_tonnes", "avg_temp"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COL = "yield_tonnes_per_ha"


def build_preprocessor() -> ColumnTransformer:
    """Create ColumnTransformer for categorical and numeric yield features."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def evaluate_regressor(y_true, y_pred) -> dict[str, float]:
    """Compute regression metrics."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def train_and_select_yield_model() -> list[dict]:
    """Train RF, LightGBM, and MLP regressors, log to MLflow, and save best pipeline."""
    df = pd.read_csv(DATA_PATH)
    X = df[ALL_FEATURES]
    y = df[TARGET_COL].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    regressors = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=-1
        ),
        "LGBMRegressor": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "MLPRegressor": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            early_stopping=True,
            random_state=42,
        ),
    }

    results: list[dict] = []
    best_name = None
    best_pipeline = None
    best_r2 = -np.inf
    best_rmse = np.inf

    for name, regressor in regressors.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", regressor),
            ]
        )

        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            metrics = evaluate_regressor(y_test, y_pred)

            mlflow.log_param("model_type", name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("n_countries", int(df["country"].nunique()))
            mlflow.log_param("n_crops", int(df["crop_name"].nunique()))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")

            row = {"model_name": name, **metrics}
            results.append(row)
            print(
                f"[Yield] {name}: R2={metrics['r2']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}"
            )

            if (metrics["r2"] > best_r2) or (
                np.isclose(metrics["r2"], best_r2) and metrics["rmse"] < best_rmse
            ):
                best_r2 = metrics["r2"]
                best_rmse = metrics["rmse"]
                best_name = name
                best_pipeline = pipeline

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "feature_columns": ALL_FEATURES,
        "supported_countries": sorted(df["country"].unique().tolist()),
        "supported_crops": sorted(df["crop_name"].unique().tolist()),
        "best_r2": best_r2,
        "best_rmse": best_rmse,
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=("xz", 3))
    print(f"Saved best yield model ({best_name}, R2={best_r2:.4f}, RMSE={best_rmse:.4f}) to {BUNDLE_PATH}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    train_and_select_yield_model()
