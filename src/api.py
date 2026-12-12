"""FastAPI backend for the Smart Farm Decision Support System (SF-DSS).

Configured to run on port 8001 (port 8000 is reserved for another local project).
Launch: uvicorn src.api:app --reload --port 8001
"""

from pathlib import Path
import sys
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import SFInferenceService
from weather_api import WeatherAPIError, fetch_current_weather

app = FastAPI(
    title="Smart Farm Decision Support System (SF-DSS) API",
    description=(
        "Crop Recommendation (Classification) and Yield Prediction (Regression) API "
        "powered by soil metrics, historical yields, and live Open-Meteo weather."
    ),
    version="1.0.0",
)

service = SFInferenceService()


class CropProbability(BaseModel):
    crop_name: str
    probability: float


class WeatherUsed(BaseModel):
    temperature_c: float
    relative_humidity_pct: float
    rainfall_mm: float
    source: str


class PredictRequest(BaseModel):
    farm_name: str = Field(..., min_length=1, examples=["Mansoura Research Farm"])
    country: str = Field(default="Egypt", min_length=1)
    latitude: float = Field(default=31.0409, ge=-90.0, le=90.0)
    longitude: float = Field(default=31.3785, ge=-180.0, le=180.0)
    area_hectares: float = Field(..., gt=0.0, examples=[10.0])

    nitrogen: float = Field(..., ge=0.0, examples=[90.0])
    phosphorus: float = Field(..., ge=0.0, examples=[42.0])
    potassium: float = Field(..., ge=0.0, examples=[43.0])
    ph: float = Field(..., ge=0.0, le=14.0, examples=[6.5])
    moisture: Optional[float] = Field(default=45.0, ge=0.0, le=100.0)
    pesticides_tonnes: float = Field(default=100.0, ge=0.0)

    use_live_weather: bool = Field(default=True)
    temperature: Optional[float] = Field(default=None)
    humidity: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    rainfall_mm: Optional[float] = Field(default=None, ge=0.0)

    target_yield_crop: Optional[str] = Field(default=None)
    year: Optional[int] = Field(default=2026, ge=1960, le=2100)


class PredictResponse(BaseModel):
    prediction_id: int
    farm_id: int
    sample_id: int
    weather_id: int
    farm_name: str
    country: str
    area_hectares: float
    weather_used: WeatherUsed
    recommended_crop: str
    confidence: float
    top_3_crops: list[CropProbability]
    yield_crop_used: str
    predicted_yield_tonnes_per_ha: float
    total_estimated_yield_tonnes: float
    yield_note: Optional[str] = None


@app.get("/health")
def health_check():
    """Verify API status, loaded model bundles, and SQLite database connectivity."""
    db_ok = service.check_db_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "port": 8001,
        "crop_model_loaded": service.crop_model is not None,
        "yield_model_loaded": service.yield_pipeline is not None,
        "database_connected": db_ok,
    }


@app.get("/metadata")
def get_metadata():
    """Return supported countries, yield crops, and recommendation classes."""
    return service.get_metadata()


@app.get("/weather")
def get_weather(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees"),
):
    """Fetch live weather from Open-Meteo for the given coordinates."""
    try:
        return fetch_current_weather(lat, lon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WeatherAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Recommend optimal crop, forecast yield, and persist to SQLite."""
    try:
        return service.predict_and_log(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WeatherAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/predictions/history")
def prediction_history(limit: int = Query(default=50, ge=1, le=500)):
    """Return recent predictions stored in data/smart_farm.db."""
    records = service.get_prediction_history(limit=limit)
    return {"count": len(records), "predictions": records}
