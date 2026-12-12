"""Shared feature engineering helper for SF-DSS training and inference."""

import numpy as np
import pandas as pd

BASE_CROP_FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

ENGINEERED_CROP_FEATURES = [
    "NPK_sum",
    "N_to_P_ratio",
    "N_to_K_ratio",
    "P_to_K_ratio",
    "temp_humidity_index",
    "rainfall_temp_ratio",
]

CROP_FEATURE_COLUMNS = BASE_CROP_FEATURES + ENGINEERED_CROP_FEATURES


def build_crop_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic soil and climate feature engineering to a DataFrame.

    Expects columns: N, P, K, temperature, humidity, ph, rainfall.
    Returns a DataFrame with all 13 base + engineered feature columns in canonical order
    (preserving `crop_name` at the end if present in the input).
    """
    missing = [col for col in BASE_CROP_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {missing}")

    enriched = df.copy()
    enriched["NPK_sum"] = enriched["N"] + enriched["P"] + enriched["K"]
    enriched["N_to_P_ratio"] = np.where(enriched["P"] > 0, enriched["N"] / enriched["P"], 0.0)
    enriched["N_to_K_ratio"] = np.where(enriched["K"] > 0, enriched["N"] / enriched["K"], 0.0)
    enriched["P_to_K_ratio"] = np.where(enriched["K"] > 0, enriched["P"] / enriched["K"], 0.0)
    enriched["temp_humidity_index"] = (enriched["temperature"] * enriched["humidity"]) / 100.0
    enriched["rainfall_temp_ratio"] = np.where(
        enriched["temperature"] > 0,
        enriched["rainfall"] / enriched["temperature"],
        0.0,
    )

    cols = list(CROP_FEATURE_COLUMNS)
    if "crop_name" in enriched.columns:
        cols.append("crop_name")
    return enriched[cols]
