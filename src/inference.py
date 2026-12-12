"""Shared inference and SQLite persistence service for SF-DSS."""

from datetime import datetime
from pathlib import Path
import sqlite3
import sys
from typing import Any, Optional
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features_helper import build_crop_features
from weather_api import fetch_current_weather

CROP_BUNDLE_PATH = PROJECT_ROOT / "models" / "crop_recommendation_bundle.joblib"
YIELD_BUNDLE_PATH = PROJECT_ROOT / "models" / "yield_prediction_bundle.joblib"
DB_PATH = PROJECT_ROOT / "data" / "smart_farm.db"

FAO_BASELINE_YIELDS: dict[str, float] = {
    "muskmelon": 22.0,
    "watermelon": 28.0,
    "banana": 21.0,
    "apple": 18.0,
    "grapes": 12.0,
    "orange": 16.5,
    "papaya": 38.0,
    "mango": 9.5,
    "pomegranate": 11.0,
    "coconut": 6.5,
    "cotton": 2.2,
    "jute": 2.5,
    "coffee": 0.95,
    "chickpea": 1.1,
    "lentil": 1.05,
    "kidneybeans": 1.2,
    "pigeonpeas": 0.95,
    "mungbean": 0.85,
    "mothbeans": 0.65,
    "blackgram": 0.75,
}

TIER2_YIELD_NOTE = (
    "Yield estimated using FAOSTAT agronomic baseline adjusted for your soil NPK, "
    "pH, and climate conditions (outside the 10-crop ML historical dataset)."
)


def estimate_agronomic_baseline_yield(
    crop_name: str,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    temperature: float,
    rainfall_mm: float,
    moisture: Optional[float] = None,
) -> float:
    """Estimate yield (tonnes/ha) from FAOSTAT baseline adjusted for soil and climate (0.75x-1.25x)."""
    baseline = FAO_BASELINE_YIELDS[crop_name]
    adjustment = 1.0

    # Soil pH optimality
    if 6.0 <= ph <= 7.2:
        adjustment += 0.06
    elif ph < 5.5 or ph > 8.0:
        adjustment -= 0.08

    # Soil NPK balance
    npk_sum = nitrogen + phosphorus + potassium
    if 100.0 <= npk_sum <= 300.0 and min(nitrogen, phosphorus, potassium) >= 20.0:
        adjustment += 0.06
    elif npk_sum < 60.0:
        adjustment -= 0.08
    else:
        adjustment += 0.02

    # Temperature suitability
    if 18.0 <= temperature <= 30.0:
        adjustment += 0.05
    elif temperature < 10.0 or temperature > 38.0:
        adjustment -= 0.08

    # Moisture & rainfall suitability
    effective_moisture = 45.0 if moisture is None else moisture
    if effective_moisture >= 35.0 or rainfall_mm >= 20.0:
        adjustment += 0.04
    elif effective_moisture < 20.0 and rainfall_mm < 5.0:
        adjustment -= 0.06

    multiplier = max(0.75, min(1.25, adjustment))
    return baseline * multiplier


class SFInferenceService:
    """Encapsulates ML model loading, crop/yield inference, and SQLite persistence."""

    def __init__(
        self,
        crop_bundle_path: Path = CROP_BUNDLE_PATH,
        yield_bundle_path: Path = YIELD_BUNDLE_PATH,
        db_path: Path = DB_PATH,
    ) -> None:
        self.crop_bundle_path = crop_bundle_path
        self.yield_bundle_path = yield_bundle_path
        self.db_path = db_path

        self.crop_bundle: dict[str, Any] = joblib.load(self.crop_bundle_path)
        self.yield_bundle: dict[str, Any] = joblib.load(self.yield_bundle_path)

        self.crop_model = self.crop_bundle["model"]
        self.label_encoder = self.crop_bundle["label_encoder"]
        self.crop_feature_columns: list[str] = self.crop_bundle["feature_columns"]
        self.crop_classes: list[str] = self.crop_bundle["classes"]

        self.yield_pipeline = self.yield_bundle["pipeline"]
        self.supported_countries: list[str] = self.yield_bundle["supported_countries"]
        self.supported_yield_crops: list[str] = self.yield_bundle["supported_crops"]

    def check_db_connection(self) -> bool:
        """Verify SQLite database connectivity and schema presence."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("SELECT 1 FROM predictions LIMIT 1;")
            return True
        except sqlite3.Error:
            return False

    def get_metadata(self) -> dict[str, Any]:
        """Return supported countries, yield crops, and recommendation classes."""
        return {
            "crop_model_name": self.crop_bundle.get("model_name"),
            "yield_model_name": self.yield_bundle.get("model_name"),
            "crop_classes": self.crop_classes,
            "supported_yield_crops": self.supported_yield_crops,
            "supported_countries": self.supported_countries,
        }

    def predict_and_log(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run crop recommendation, yield prediction, and persist records to SQLite."""
        use_live_weather = bool(payload.get("use_live_weather", True))
        latitude = float(payload["latitude"])
        longitude = float(payload["longitude"])

        if use_live_weather:
            weather = fetch_current_weather(latitude, longitude)
            temperature = float(weather["temperature_c"])
            humidity = float(weather["relative_humidity_pct"])
            rainfall_mm = float(weather["rainfall_mm"])
            weather_source = str(weather.get("source", "open-meteo"))
        else:
            if (
                payload.get("temperature") is None
                or payload.get("humidity") is None
                or payload.get("rainfall_mm") is None
            ):
                raise ValueError(
                    "Manual weather mode requires 'temperature', 'humidity', and 'rainfall_mm'."
                )
            temperature = float(payload["temperature"])
            humidity = float(payload["humidity"])
            rainfall_mm = float(payload["rainfall_mm"])
            weather_source = "manual"

        # 1. Crop Recommendation (Classification)
        raw_crop_input = pd.DataFrame(
            [
                {
                    "N": float(payload["nitrogen"]),
                    "P": float(payload["phosphorus"]),
                    "K": float(payload["potassium"]),
                    "temperature": temperature,
                    "humidity": humidity,
                    "ph": float(payload["ph"]),
                    "rainfall": rainfall_mm,
                }
            ]
        )
        engineered_df = build_crop_features(raw_crop_input)[self.crop_feature_columns]

        probs = self.crop_model.predict_proba(engineered_df)[0]
        ranked_indices = np.argsort(probs)[::-1]
        ranked_crops = [
            {
                "crop_name": str(self.label_encoder.inverse_transform([idx])[0]),
                "probability": float(probs[idx]),
            }
            for idx in ranked_indices
        ]
        top_3_crops = ranked_crops[:3]
        recommended_crop = ranked_crops[0]["crop_name"]
        confidence = ranked_crops[0]["probability"]

        # 2. Hybrid Yield Engine (Two-Tier: ML Regression or FAO Agronomic Baseline)
        target_yield_crop = payload.get("target_yield_crop")
        supported_set = set(self.supported_yield_crops)
        raw_target = str(target_yield_crop).strip().lower() if target_yield_crop else recommended_crop
        yield_crop = "plantains" if raw_target == "plantains and others" else raw_target

        nitrogen = float(payload["nitrogen"])
        phosphorus = float(payload["phosphorus"])
        potassium = float(payload["potassium"])
        ph_val = float(payload["ph"])
        moisture = payload.get("moisture")
        moisture_val = float(moisture) if moisture is not None else None

        if yield_crop in supported_set:
            # Tier 1: Direct ML Regression Model (10 FAO historical crops)
            year = int(payload.get("year") or datetime.now().year)
            yield_input = pd.DataFrame(
                [
                    {
                        "country": str(payload["country"]).strip(),
                        "crop_name": yield_crop,
                        "year": year,
                        "rainfall_mm": rainfall_mm,
                        "pesticides_tonnes": float(payload["pesticides_tonnes"]),
                        "avg_temp": temperature,
                    }
                ]
            )
            predicted_yield_per_ha = max(0.0, float(self.yield_pipeline.predict(yield_input)[0]))
            yield_note = None
        elif yield_crop in FAO_BASELINE_YIELDS:
            # Tier 2: FAOSTAT Agronomic Baseline + Soil/Climate Adjustment
            predicted_yield_per_ha = estimate_agronomic_baseline_yield(
                crop_name=yield_crop,
                nitrogen=nitrogen,
                phosphorus=phosphorus,
                potassium=potassium,
                ph=ph_val,
                temperature=temperature,
                rainfall_mm=rainfall_mm,
                moisture=moisture_val,
            )
            yield_note = TIER2_YIELD_NOTE
        else:
            all_supported = sorted(supported_set | set(FAO_BASELINE_YIELDS.keys()))
            raise ValueError(
                f"target_yield_crop '{raw_target}' is not supported. Choose from: {all_supported}"
            )

        area_hectares = float(payload["area_hectares"])
        total_estimated_yield_tonnes = predicted_yield_per_ha * area_hectares

        # 3. Persist to SQLite (farms, soil_samples, weather_logs, predictions)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cur = conn.cursor()

            cur.execute(
                """
                INSERT INTO farms (farm_name, country, latitude, longitude, area_hectares)
                VALUES (?, ?, ?, ?, ?);
                """,
                (
                    str(payload["farm_name"]).strip(),
                    str(payload["country"]).strip(),
                    latitude,
                    longitude,
                    area_hectares,
                ),
            )
            farm_id = int(cur.lastrowid)

            cur.execute(
                """
                INSERT INTO soil_samples (farm_id, nitrogen, phosphorus, potassium, ph, moisture)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    farm_id,
                    float(payload["nitrogen"]),
                    float(payload["phosphorus"]),
                    float(payload["potassium"]),
                    float(payload["ph"]),
                    moisture_val,
                ),
            )
            sample_id = int(cur.lastrowid)

            cur.execute(
                """
                INSERT INTO weather_logs (farm_id, temperature, humidity, rainfall_mm, source)
                VALUES (?, ?, ?, ?, ?);
                """,
                (farm_id, temperature, humidity, rainfall_mm, weather_source),
            )
            weather_id = int(cur.lastrowid)

            cur.execute(
                """
                INSERT INTO predictions (
                    farm_id, sample_id, weather_id,
                    recommended_crop, predicted_yield_tonnes_per_ha, total_estimated_yield_tonnes
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    farm_id,
                    sample_id,
                    weather_id,
                    recommended_crop,
                    predicted_yield_per_ha,
                    total_estimated_yield_tonnes,
                ),
            )
            prediction_id = int(cur.lastrowid)
            conn.commit()

        return {
            "prediction_id": prediction_id,
            "farm_id": farm_id,
            "sample_id": sample_id,
            "weather_id": weather_id,
            "farm_name": str(payload["farm_name"]).strip(),
            "country": str(payload["country"]).strip(),
            "area_hectares": area_hectares,
            "weather_used": {
                "temperature_c": temperature,
                "relative_humidity_pct": humidity,
                "rainfall_mm": rainfall_mm,
                "source": weather_source,
            },
            "recommended_crop": recommended_crop,
            "confidence": confidence,
            "top_3_crops": top_3_crops,
            "yield_crop_used": yield_crop,
            "predicted_yield_tonnes_per_ha": round(predicted_yield_per_ha, 4),
            "total_estimated_yield_tonnes": round(total_estimated_yield_tonnes, 4),
            "yield_note": yield_note,
        }

    def get_prediction_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent predictions joined with farm, soil, and weather metadata."""
        query = """
            SELECT
                p.prediction_id,
                p.created_at,
                f.farm_name,
                f.country,
                f.latitude,
                f.longitude,
                f.area_hectares,
                s.nitrogen,
                s.phosphorus,
                s.potassium,
                s.ph,
                s.moisture,
                w.temperature,
                w.humidity,
                w.rainfall_mm,
                w.source AS weather_source,
                p.recommended_crop,
                p.predicted_yield_tonnes_per_ha,
                p.total_estimated_yield_tonnes
            FROM predictions p
            JOIN farms f ON p.farm_id = f.farm_id
            LEFT JOIN soil_samples s ON p.sample_id = s.sample_id
            LEFT JOIN weather_logs w ON p.weather_id = w.weather_id
            ORDER BY p.prediction_id DESC
            LIMIT ?;
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, (limit,)).fetchall()
        return [dict(row) for row in rows]
