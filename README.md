# Smart Farm Decision Support System (SF-DSS)

An end-to-end agricultural decision support platform for **Crop Recommendation (Classification)** and **Yield Prediction (Regression)** using soil nutrient metrics, historical FAO crop yields, and live Open-Meteo weather data.

> **Scope:** SF-DSS focuses strictly on agronomic suitability, crop selection, and yield forecasting (`tonnes/ha` and total `tonnes`). Market prices, farming costs, revenue, and profit calculations are intentionally excluded.

---

## 1. System Architecture

- **Backend API (`src/api.py`, Port `8001`):** FastAPI service exposing `/health`, `/metadata`, `/weather`, `/predict`, and `/predictions/history`.
- **Interactive Dashboard (`src/dashboard.py`, Port `8501`):** Streamlit UI featuring:
  - Interactive **Folium** click-on-map location picker + **"Detect My Current Location"** button
  - Multi-unit farm area selector (**Feddan**, **Hectare**, **Qirat**, **Sahm**) converted automatically to hectares
  - Live **Open-Meteo** weather integration with manual weather override sliders
  - **Dynamic Country-Filtered EDA** (all 4 Soil/Climate/Yield visualizations update live per selected country)
  - **SQLite Prediction Log** viewer
- **Database (`data/smart_farm.db`, `sql/schema.sql`):** Normalized relational SQLite database storing `farms`, `soil_samples`, `weather_logs`, `crop_training_data`, `historical_yields`, and `predictions`.

---

## 2. Datasets & Domain Feature Engineering

- **Crop Recommendation Dataset (`data/processed/crop_features.csv`):** 2,200 samples across **22 crops** (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`), enriched via `src/features_helper.py` with domain interaction features:
  - `NPK_sum` (`N + P + K`)
  - `N_to_P_ratio` (`N / P`)
  - `N_to_K_ratio` (`N / K`)
  - `P_to_K_ratio` (`P / K`)
  - `temp_humidity_index` (`temperature * humidity / 100`)
  - `rainfall_temp_ratio` (`rainfall / temperature`)
- **Historical Yield Dataset (`data/processed/yield_clean.csv`):** 28,242 records across **10 crops** and **101 countries** (1990–2013), standardized to `yield_tonnes_per_ha` (`hg/ha_yield / 10000.0`).

---

## 3. MLflow Model Benchmarks

All experiments were tracked in MLflow (`SF_DSS_Crop_Recommendation` and `SF_DSS_Yield_Prediction`).

### Crop Recommendation (22 Crops, 80/20 Stratified Split)
| Model | Accuracy | Macro F1-Score | Macro Precision | Macro Recall | Selected |
|---|---:|---:|---:|---:|:---:|
| `RandomForestClassifier` | **99.09%** | **0.9909** | **0.9915** | **0.9909** | ✅ |
| `XGBClassifier` | 98.64% | 0.9864 | 0.9878 | 0.9864 | |
| `MLPClassifier` | 97.27% | 0.9724 | 0.9736 | 0.9727 | |

### Yield Prediction (`tonnes/ha`, 80/20 Split)
| Model | R² | RMSE (t/ha) | MAE (t/ha) | Selected |
|---|---:|---:|---:|:---:|
| `RandomForestRegressor` | **0.9878** | **0.9410** | **0.3472** | ✅ |
| `MLPRegressor` | 0.9861 | 1.0047 | 0.5067 | |
| `LGBMRegressor` | 0.9744 | 1.3629 | 0.7497 | |

---

## 4. Two-Tier Hybrid Yield Engine (`src/inference.py`)

To guarantee that yield is always predicted for the **exact recommended crop** across all **22 crops** (without cross-crop fallback mismatches):
- **Tier 1 (ML Regression):** Uses `models/yield_prediction_bundle.joblib` (`RandomForestRegressor` + `ColumnTransformer`) for the 10 FAO historical crops (`cassava`, `maize`, `plantains`, `potatoes`, `rice`, `sorghum`, `soybeans`, `sweet potatoes`, `wheat`, `yams`).
- **Tier 2 (FAO Agronomic Baseline + Soil/Climate Adjustment):** Uses FAOSTAT baseline yields (`tonnes/ha`) dynamically adjusted (`0.75x`–`1.25x`) for soil NPK balance, pH optimality, temperature, and moisture/rainfall across the remaining 12+ crops (`muskmelon`, `watermelon`, `banana`, `apple`, `grapes`, `orange`, `papaya`, `mango`, `pomegranate`, `coconut`, `cotton`, `jute`, `coffee`, `chickpea`, `lentil`, `kidneybeans`, `pigeonpeas`, `mungbean`, `mothbeans`, `blackgram`).

---

## 5. Setup & Run Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend (Port `8001`)
```bash
uvicorn src.api:app --reload --port 8001
```
API docs available at `http://127.0.0.1:8001/docs`.

### 3. Start the Streamlit Dashboard (Port `8501`)
```bash
streamlit run src/dashboard.py --server.port 8501
```
Dashboard available at `http://127.0.0.1:8501`.

### 4. Run End-to-End Tests
```bash
python src/test_e2e.py
```
