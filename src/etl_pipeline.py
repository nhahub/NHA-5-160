"""ETL & preprocessing pipeline for the Smart Farm Decision Support System (SF-DSS)."""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CROP_NAME_MAPPING = {
    "rice, paddy": "rice",
    "maize": "maize",
    "plantains and others": "plantains",
}


def standardize_crop_name(series: pd.Series) -> pd.Series:
    """Normalize crop names to lowercase, stripped, and unified canonical labels."""
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.replace(CROP_NAME_MAPPING)


def process_crop_recommendation(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Clean and standardize Crop_recommendation.csv."""
    df = pd.read_csv(input_path)
    df = df.dropna().copy()
    df["crop_name"] = standardize_crop_name(df["label"])
    df = df.drop(columns=["label"])

    ordered_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "crop_name"]
    df = df[ordered_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def process_yield_data(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Clean and standardize yield_df.csv."""
    df = pd.read_csv(input_path)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df.rename(
        columns={
            "Area": "country",
            "Item": "crop_name",
            "Year": "year",
            "average_rain_fall_mm_per_year": "rainfall_mm",
            "pesticides_tonnes": "pesticides_tonnes",
            "avg_temp": "avg_temp",
        }
    )

    df = df.dropna().copy()
    df["country"] = df["country"].astype(str).str.strip()
    df["crop_name"] = standardize_crop_name(df["crop_name"])
    df["year"] = df["year"].astype(int)
    df["yield_tonnes_per_ha"] = df["hg/ha_yield"].astype(float) / 10000.0
    df = df.drop(columns=["hg/ha_yield"])

    ordered_cols = [
        "country",
        "crop_name",
        "year",
        "yield_tonnes_per_ha",
        "rainfall_mm",
        "pesticides_tonnes",
        "avg_temp",
    ]
    df = df[ordered_cols]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def run_etl() -> None:
    """Execute the full Phase 1 ETL pipeline."""
    crop_in = RAW_DIR / "Crop_recommendation.csv"
    crop_out = PROCESSED_DIR / "crop_recommendation_clean.csv"
    yield_in = RAW_DIR / "yield_df.csv"
    yield_out = PROCESSED_DIR / "yield_clean.csv"

    crop_df = process_crop_recommendation(crop_in, crop_out)
    yield_df = process_yield_data(yield_in, yield_out)

    print(f"Saved {crop_out.relative_to(PROJECT_ROOT)}: {len(crop_df)} rows, {crop_df['crop_name'].nunique()} crops")
    print(f"Saved {yield_out.relative_to(PROJECT_ROOT)}: {len(yield_df)} rows, {yield_df['crop_name'].nunique()} crops")

    shared_crops = sorted(set(crop_df["crop_name"]).intersection(set(yield_df["crop_name"])))
    print(f"Shared standardized crops across both datasets: {shared_crops}")


if __name__ == "__main__":
    run_etl()
