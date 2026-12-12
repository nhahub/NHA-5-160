# Smart Farm Decision Support System (SF-DSS) — Model Benchmark Report

All experiments are tracked in MLflow (`sqlite:///mlflow.db`). Market prices, costs, and profit metrics are excluded by scope.

## 1. Crop Recommendation (Classification — 22 Crops)
- **MLflow Experiment:** `SF_DSS_Crop_Recommendation`
- **Dataset:** `data/processed/crop_features.csv` (80/20 stratified split, `random_state=42`, 13 features)
- **Selected Best Model (by Macro F1):** **RandomForestClassifier** -> saved to `models/crop_recommendation_bundle.joblib`

| Model | Accuracy | Macro F1-Score | Macro Precision | Macro Recall | Selected |
|---|---:|---:|---:|---:|:---:|
| RandomForestClassifier | 0.9909 | 0.9909 | 0.9915 | 0.9909 | ✅ |
| XGBClassifier | 0.9864 | 0.9864 | 0.9878 | 0.9864 |  |
| MLPClassifier | 0.9727 | 0.9724 | 0.9736 | 0.9727 |  |

## 2. Yield Prediction (Regression / DL — tonnes/ha)
- **MLflow Experiment:** `SF_DSS_Yield_Prediction`
- **Dataset:** `data/processed/yield_clean.csv` (80/20 split, `random_state=42`, OneHotEncoder + StandardScaler)
- **Selected Best Model (by R² / RMSE):** **RandomForestRegressor** -> saved to `models/yield_prediction_bundle.joblib`

| Model | R² | RMSE (t/ha) | MAE (t/ha) | Selected |
|---|---:|---:|---:|:---:|
| RandomForestRegressor | 0.9878 | 0.9410 | 0.3472 | ✅ |
| MLPRegressor | 0.9861 | 1.0047 | 0.5067 |  |
| LGBMRegressor | 0.9744 | 1.3629 | 0.7497 |  |
