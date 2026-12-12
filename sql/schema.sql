-- Smart Farm Decision Support System (SF-DSS) Database Schema
-- Scope: Crop Recommendation & Yield Prediction (no market/cost/profit tables)

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS farms (
    farm_id INTEGER PRIMARY KEY AUTOINCREMENT,
    farm_name TEXT NOT NULL,
    country TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    area_hectares REAL NOT NULL CHECK (area_hectares > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS soil_samples (
    sample_id INTEGER PRIMARY KEY AUTOINCREMENT,
    farm_id INTEGER NOT NULL,
    nitrogen REAL NOT NULL,
    phosphorus REAL NOT NULL,
    potassium REAL NOT NULL,
    ph REAL NOT NULL,
    moisture REAL,
    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (farm_id) REFERENCES farms (farm_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS weather_logs (
    weather_id INTEGER PRIMARY KEY AUTOINCREMENT,
    farm_id INTEGER NOT NULL,
    temperature REAL NOT NULL,
    humidity REAL NOT NULL,
    rainfall_mm REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'open-meteo',
    recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (farm_id) REFERENCES farms (farm_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS crop_training_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    N REAL NOT NULL,
    P REAL NOT NULL,
    K REAL NOT NULL,
    temperature REAL NOT NULL,
    humidity REAL NOT NULL,
    ph REAL NOT NULL,
    rainfall REAL NOT NULL,
    crop_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_yields (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    country TEXT NOT NULL,
    crop_name TEXT NOT NULL,
    year INTEGER NOT NULL,
    yield_tonnes_per_ha REAL NOT NULL,
    rainfall_mm REAL NOT NULL,
    pesticides_tonnes REAL NOT NULL,
    avg_temp REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    farm_id INTEGER NOT NULL,
    sample_id INTEGER,
    weather_id INTEGER,
    recommended_crop TEXT NOT NULL,
    predicted_yield_tonnes_per_ha REAL NOT NULL,
    total_estimated_yield_tonnes REAL NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (farm_id) REFERENCES farms (farm_id) ON DELETE CASCADE,
    FOREIGN KEY (sample_id) REFERENCES soil_samples (sample_id) ON DELETE SET NULL,
    FOREIGN KEY (weather_id) REFERENCES weather_logs (weather_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_crop_training_crop_name ON crop_training_data (crop_name);
CREATE INDEX IF NOT EXISTS idx_historical_yields_country_crop_year ON historical_yields (country, crop_name, year);
CREATE INDEX IF NOT EXISTS idx_soil_samples_farm ON soil_samples (farm_id);
CREATE INDEX IF NOT EXISTS idx_weather_logs_farm ON weather_logs (farm_id);
CREATE INDEX IF NOT EXISTS idx_predictions_farm ON predictions (farm_id);
