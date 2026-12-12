"""Train, evaluate, and track Crop Recommendation models with MLflow."""

from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from features_helper import CROP_FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "crop_features.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "crop_recommendation_bundle.joblib"
RESULTS_PATH = PROJECT_ROOT / "reports" / "crop_benchmark_results.json"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
EXPERIMENT_NAME = "SF_DSS_Crop_Recommendation"


def evaluate_classifier(y_true, y_pred) -> dict[str, float]:
    """Compute classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train_and_select_crop_model() -> list[dict]:
    """Train RF, XGBoost, and MLP classifiers, log to MLflow, and save best bundle."""
    df = pd.read_csv(DATA_PATH)
    X = df[CROP_FEATURE_COLUMNS]
    y_raw = df["crop_name"]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    candidates = {
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="mlogloss",
            n_jobs=-1,
        ),
        "MLPClassifier": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=500,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results: list[dict] = []
    best_name = None
    best_model = None
    best_f1 = -1.0

    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            metrics = evaluate_classifier(y_test, y_pred)

            mlflow.log_param("model_type", name)
            mlflow.log_param("n_features", len(CROP_FEATURE_COLUMNS))
            mlflow.log_param("n_classes", len(label_encoder.classes_))
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

            row = {"model_name": name, **metrics}
            results.append(row)
            print(
                f"[Crop] {name}: Accuracy={metrics['accuracy']:.4f}, "
                f"MacroF1={metrics['macro_f1']:.4f}, "
                f"Precision={metrics['macro_precision']:.4f}, "
                f"Recall={metrics['macro_recall']:.4f}"
            )

            if metrics["macro_f1"] > best_f1:
                best_f1 = metrics["macro_f1"]
                best_name = name
                best_model = model

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "label_encoder": label_encoder,
        "feature_columns": list(CROP_FEATURE_COLUMNS),
        "classes": label_encoder.classes_.tolist(),
        "best_macro_f1": best_f1,
    }
    joblib.dump(bundle, BUNDLE_PATH)
    print(f"Saved best crop model ({best_name}, Macro F1={best_f1:.4f}) to {BUNDLE_PATH}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    train_and_select_crop_model()
