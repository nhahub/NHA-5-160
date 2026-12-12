"""Feature engineering and automated EDA summary report generator for SF-DSS."""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

CROP_CLEAN_PATH = PROCESSED_DIR / "crop_recommendation_clean.csv"
YIELD_CLEAN_PATH = PROCESSED_DIR / "yield_clean.csv"
CROP_FEATURES_PATH = PROCESSED_DIR / "crop_features.csv"
SUMMARY_MD_PATH = REPORTS_DIR / "eda_summary.md"


def engineer_crop_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific soil and climate interaction features."""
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

    ordered_cols = [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
        "NPK_sum",
        "N_to_P_ratio",
        "N_to_K_ratio",
        "P_to_K_ratio",
        "temp_humidity_index",
        "rainfall_temp_ratio",
        "crop_name",
    ]
    return enriched[ordered_cols]


def generate_eda_summary(
    crop_features_df: pd.DataFrame,
    yield_df: pd.DataFrame,
    output_path: Path = SUMMARY_MD_PATH,
) -> None:
    """Write an automated Markdown summary of dataset statistics, correlations, and insights."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Crop recommendation correlations (off-diagonal top pairs)
    base_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    corr_matrix = crop_features_df[base_cols].corr()
    corr_pairs = (
        corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        .stack()
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    # Top NPK crops
    npk_by_crop = (
        crop_features_df.groupby("crop_name")[["N", "P", "K", "NPK_sum"]]
        .mean()
        .sort_values("NPK_sum", ascending=False)
    )
    highest_npk_crop = npk_by_crop.index[0]
    lowest_npk_crop = npk_by_crop.index[-1]

    # Yield stats
    yield_by_crop = (
        yield_df.groupby("crop_name")["yield_tonnes_per_ha"]
        .agg(["count", "mean", "median", "max"])
        .sort_values("mean", ascending=False)
    )
    yield_corr = yield_df[["yield_tonnes_per_ha", "rainfall_mm", "pesticides_tonnes", "avg_temp"]].corr()[
        "yield_tonnes_per_ha"
    ]

    # Egypt breakdown
    egypt_df = yield_df[yield_df["country"].str.lower() == "egypt"]
    egypt_by_crop = (
        egypt_df.groupby("crop_name")["yield_tonnes_per_ha"]
        .agg(["count", "mean", "max"])
        .sort_values("mean", ascending=False)
    )

    lines = [
        "# Smart Farm Decision Support System (SF-DSS) — Phase 2 EDA Summary",
        "",
        "## 1. Dataset Overview",
        f"- **Crop Recommendation Dataset (`crop_features.csv`)**: {len(crop_features_df):,} rows, "
        f"{crop_features_df['crop_name'].nunique()} unique crops, {crop_features_df.shape[1] - 1} input features.",
        f"- **Historical Yield Dataset (`yield_clean.csv`)**: {len(yield_df):,} rows, "
        f"{yield_df['crop_name'].nunique()} unique crops across {yield_df['country'].nunique()} countries "
        f"({int(yield_df['year'].min())}–{int(yield_df['year'].max())}).",
        "",
        "## 2. Soil & Climate Correlations (Crop Recommendation)",
        "Top feature correlations (Pearson *r*):",
    ]

    for (f1, f2), r_val in corr_pairs.head(5).items():
        lines.append(f"- `{f1}` vs `{f2}`: **{r_val:.3f}**")

    lines.extend(
        [
            "",
            "## 3. Nutrient (NPK) Insights Across Crops",
            f"- **Highest total NPK requirement**: `{highest_npk_crop}` "
            f"(mean `NPK_sum` = {npk_by_crop.loc[highest_npk_crop, 'NPK_sum']:.1f})",
            f"- **Lowest total NPK requirement**: `{lowest_npk_crop}` "
            f"(mean `NPK_sum` = {npk_by_crop.loc[lowest_npk_crop, 'NPK_sum']:.1f})",
            "",
            "## 4. Historical Yield Statistics (tonnes/ha)",
            "| Crop | Records | Mean Yield (t/ha) | Median Yield (t/ha) | Max Yield (t/ha) |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for crop, row in yield_by_crop.iterrows():
        lines.append(
            f"| {crop} | {int(row['count']):,} | {row['mean']:.2f} | {row['median']:.2f} | {row['max']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Yield Correlations with Climate & Pesticides",
            f"- `rainfall_mm` vs `yield_tonnes_per_ha`: **{yield_corr['rainfall_mm']:.3f}**",
            f"- `avg_temp` vs `yield_tonnes_per_ha`: **{yield_corr['avg_temp']:.3f}**",
            f"- `pesticides_tonnes` vs `yield_tonnes_per_ha`: **{yield_corr['pesticides_tonnes']:.3f}**",
            "",
            "## 5. Egypt Yield Breakdown",
            f"- Total Egypt records: **{len(egypt_df):,}** "
            f"(mean rainfall: {egypt_df['rainfall_mm'].mean():.1f} mm/yr, "
            f"mean temp: {egypt_df['avg_temp'].mean():.2f} °C).",
            "",
            "| Crop (Egypt) | Records | Mean Yield (t/ha) | Max Yield (t/ha) |",
            "|---|---:|---:|---:|",
        ]
    )

    for crop, row in egypt_by_crop.iterrows():
        lines.append(f"| {crop} | {int(row['count']):,} | {row['mean']:.2f} | {row['max']:.2f} |")

    lines.extend(
        [
            "",
            "## 6. Engineered Features (`data/processed/crop_features.csv`)",
            "- `NPK_sum`: Total macronutrient sum (`N + P + K`).",
            "- `N_to_P_ratio`: Ratio of Nitrogen to Phosphorus (`N / P`, 0 if `P == 0`).",
            "- `N_to_K_ratio`: Ratio of Nitrogen to Potassium (`N / K`, 0 if `K == 0`).",
            "- `P_to_K_ratio`: Ratio of Phosphorus to Potassium (`P / K`, 0 if `K == 0`).",
            "- `temp_humidity_index`: Heat-moisture interaction (`temperature * humidity / 100.0`).",
            "- `rainfall_temp_ratio`: Moisture availability per unit temperature (`rainfall / temperature`).",
            "",
            "## 7. Generated Visualizations (`reports/figures/`)",
            "- `soil_climate_correlation.png`",
            "- `npk_by_crop.png`",
            "- `yield_trends_by_crop.png`",
            "- `climate_vs_yield.png`",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_feature_engineering() -> None:
    """Create crop_features.csv and automated eda_summary.md."""
    crop_df = pd.read_csv(CROP_CLEAN_PATH)
    yield_df = pd.read_csv(YIELD_CLEAN_PATH)

    crop_features_df = engineer_crop_features(crop_df)
    crop_features_df.to_csv(CROP_FEATURES_PATH, index=False)
    generate_eda_summary(crop_features_df, yield_df, SUMMARY_MD_PATH)

    print(
        f"Saved {CROP_FEATURES_PATH.relative_to(PROJECT_ROOT)}: "
        f"{crop_features_df.shape[0]} rows, {crop_features_df.shape[1]} columns"
    )
    print(f"Saved {SUMMARY_MD_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_feature_engineering()
