"""Generate reports/model_benchmark.md from crop and yield training results."""

from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
CROP_RESULTS = REPORTS_DIR / "crop_benchmark_results.json"
YIELD_RESULTS = REPORTS_DIR / "yield_benchmark_results.json"
BENCHMARK_MD = REPORTS_DIR / "model_benchmark.md"


def generate_benchmark_report() -> None:
    """Create Markdown benchmark report comparing all trained models."""
    crop_data = json.loads(CROP_RESULTS.read_text(encoding="utf-8"))
    yield_data = json.loads(YIELD_RESULTS.read_text(encoding="utf-8"))

    lines = [
        "# Smart Farm Decision Support System (SF-DSS) — Model Benchmark Report",
        "",
        "All experiments are tracked in MLflow (`sqlite:///mlflow.db`). Market prices, costs, and profit metrics are excluded by scope.",
        "",
        "## 1. Crop Recommendation (Classification — 22 Crops)",
        "- **MLflow Experiment:** `SF_DSS_Crop_Recommendation`",
        "- **Dataset:** `data/processed/crop_features.csv` (80/20 stratified split, `random_state=42`, 13 features)",
        f"- **Selected Best Model (by Macro F1):** **{crop_data['best_model']}** -> saved to `models/crop_recommendation_bundle.joblib`",
        "",
        "| Model | Accuracy | Macro F1-Score | Macro Precision | Macro Recall | Selected |",
        "|---|---:|---:|---:|---:|:---:|",
    ]

    for row in sorted(crop_data["results"], key=lambda r: r["macro_f1"], reverse=True):
        selected = "✅" if row["model_name"] == crop_data["best_model"] else ""
        lines.append(
            f"| {row['model_name']} | {row['accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {selected} |"
        )

    lines.extend(
        [
            "",
            "## 2. Yield Prediction (Regression / DL — tonnes/ha)",
            "- **MLflow Experiment:** `SF_DSS_Yield_Prediction`",
            "- **Dataset:** `data/processed/yield_clean.csv` (80/20 split, `random_state=42`, OneHotEncoder + StandardScaler)",
            f"- **Selected Best Model (by R² / RMSE):** **{yield_data['best_model']}** -> saved to `models/yield_prediction_bundle.joblib`",
            "",
            "| Model | R² | RMSE (t/ha) | MAE (t/ha) | Selected |",
            "|---|---:|---:|---:|:---:|",
        ]
    )

    for row in sorted(yield_data["results"], key=lambda r: (-r["r2"], r["rmse"])):
        selected = "✅" if row["model_name"] == yield_data["best_model"] else ""
        lines.append(
            f"| {row['model_name']} | {row['r2']:.4f} | {row['rmse']:.4f} | {row['mae']:.4f} | {selected} |"
        )

    lines.append("")
    BENCHMARK_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved benchmark report to {BENCHMARK_MD}")


if __name__ == "__main__":
    generate_benchmark_report()
