"""End-to-end integration tests for the SF-DSS FastAPI backend and SQLite persistence."""

from pathlib import Path
import sqlite3
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import app

DB_PATH = PROJECT_ROOT / "data" / "smart_farm.db"


def run_e2e_tests() -> None:
    """Verify /health, /metadata, /weather, /predict, /predictions/history, and SQLite rows."""
    client = TestClient(app)

    # 1. /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200, f"/health failed: {health_resp.text}"
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["port"] == 8001
    assert health["crop_model_loaded"] is True
    assert health["yield_model_loaded"] is True
    assert health["database_connected"] is True
    print("[PASS] GET /health:", health)

    # 2. /metadata
    meta_resp = client.get("/metadata")
    assert meta_resp.status_code == 200, f"/metadata failed: {meta_resp.text}"
    meta = meta_resp.json()
    assert len(meta["crop_classes"]) == 22
    assert len(meta["supported_yield_crops"]) == 10
    assert "Egypt" in meta["supported_countries"]
    print(
        f"[PASS] GET /metadata: {len(meta['crop_classes'])} crop classes, "
        f"{len(meta['supported_yield_crops'])} yield crops, {len(meta['supported_countries'])} countries"
    )

    # 3. /weather (Mansoura, Egypt)
    weather_resp = client.get("/weather", params={"lat": 31.0409, "lon": 31.3785})
    assert weather_resp.status_code == 200, f"/weather failed: {weather_resp.text}"
    weather = weather_resp.json()
    assert "temperature_c" in weather and "relative_humidity_pct" in weather and "rainfall_mm" in weather
    print("[PASS] GET /weather (Mansoura, Egypt):", weather)

    # 4. /predict (Live weather, Mansoura, Egypt)
    predict_payload = {
        "farm_name": "Mansoura E2E Test Farm",
        "country": "Egypt",
        "latitude": 31.0409,
        "longitude": 31.3785,
        "area_hectares": 12.5,
        "nitrogen": 90.0,
        "phosphorus": 42.0,
        "potassium": 43.0,
        "ph": 6.5,
        "moisture": 48.0,
        "pesticides_tonnes": 120.0,
        "use_live_weather": True,
    }
    pred_resp = client.post("/predict", json=predict_payload)
    assert pred_resp.status_code == 200, f"/predict (live) failed: {pred_resp.text}"
    pred_data = pred_resp.json()
    assert pred_data["prediction_id"] > 0
    assert len(pred_data["top_3_crops"]) == 3
    assert pred_data["recommended_crop"] == pred_data["yield_crop_used"], (
        f"Expected yield_crop_used == recommended_crop when no override passed, "
        f"got {pred_data['yield_crop_used']} vs {pred_data['recommended_crop']}"
    )
    assert pred_data["predicted_yield_tonnes_per_ha"] >= 0.0
    assert abs(
        pred_data["total_estimated_yield_tonnes"]
        - round(pred_data["predicted_yield_tonnes_per_ha"] * 12.5, 4)
    ) < 0.02
    print(
        f"[PASS] POST /predict (live, same-crop): id={pred_data['prediction_id']}, "
        f"recommended={pred_data['recommended_crop']} ({pred_data['confidence']:.1%}), "
        f"yield_crop={pred_data['yield_crop_used']} -> {pred_data['predicted_yield_tonnes_per_ha']} t/ha "
        f"(total={pred_data['total_estimated_yield_tonnes']} t)"
    )
    print(f"       yield_note: {pred_data['yield_note']}")

    # 4b. /predict with explicit Tier 1 ML override (maize)
    override_payload = {**predict_payload, "target_yield_crop": "maize"}
    override_resp = client.post("/predict", json=override_payload)
    assert override_resp.status_code == 200, f"/predict (override) failed: {override_resp.text}"
    override_data = override_resp.json()
    assert override_data["yield_crop_used"] == "maize"
    assert override_data["yield_note"] is None
    print(
        f"[PASS] POST /predict (Tier 1 ML override 'maize'): "
        f"yield={override_data['predicted_yield_tonnes_per_ha']} t/ha, yield_note={override_data['yield_note']}"
    )

    # 5. Verify SQLite persistence directly
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT p.prediction_id, f.farm_name, f.country, p.recommended_crop,
                   p.predicted_yield_tonnes_per_ha, p.total_estimated_yield_tonnes
            FROM predictions p
            JOIN farms f ON p.farm_id = f.farm_id
            WHERE p.prediction_id = ?;
            """,
            (pred_data["prediction_id"],),
        ).fetchone()
    assert row is not None, "Prediction was not persisted to data/smart_farm.db"
    assert row[1] == "Mansoura E2E Test Farm"
    assert row[2] == "Egypt"
    print("[PASS] SQLite persistence verified:", row)

    # 6. /predictions/history
    hist_resp = client.get("/predictions/history", params={"limit": 5})
    assert hist_resp.status_code == 200, f"/predictions/history failed: {hist_resp.text}"
    hist = hist_resp.json()
    assert hist["count"] >= 1
    assert any(item["prediction_id"] == pred_data["prediction_id"] for item in hist["predictions"])
    print(f"[PASS] GET /predictions/history: returned {hist['count']} recent record(s)")


if __name__ == "__main__":
    run_e2e_tests()
