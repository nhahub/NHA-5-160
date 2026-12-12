"""Exploratory Data Analysis (EDA) script for SF-DSS.

Queries processed datasets from data/smart_farm.db and generates
high-resolution visualizations in reports/figures/.
"""

from pathlib import Path
import sqlite3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "smart_farm.db"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

sns.set_theme(style="whitegrid", context="notebook")


def load_tables_from_db(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load crop_training_data and historical_yields from SQLite."""
    with sqlite3.connect(db_path) as conn:
        crop_df = pd.read_sql_query(
            "SELECT N, P, K, temperature, humidity, ph, rainfall, crop_name FROM crop_training_data;",
            conn,
        )
        yield_df = pd.read_sql_query(
            "SELECT country, crop_name, year, yield_tonnes_per_ha, rainfall_mm, pesticides_tonnes, avg_temp "
            "FROM historical_yields;",
            conn,
        )
    return crop_df, yield_df


def plot_soil_climate_correlation(crop_df: pd.DataFrame, out_path: Path) -> None:
    """Plot correlation heatmap of N, P, K, temperature, humidity, pH, and rainfall."""
    cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    corr = crop_df[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Soil & Climate Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_npk_by_crop(crop_df: pd.DataFrame, out_path: Path) -> None:
    """Plot average N, P, K requirements across the 22 recommended crops."""
    npk_means = (
        crop_df.groupby("crop_name")[["N", "P", "K"]]
        .mean()
        .assign(total=lambda d: d.sum(axis=1))
        .sort_values("total", ascending=True)
        .drop(columns=["total"])
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    npk_means.plot(
        kind="barh",
        ax=ax,
        color=["#2ca02c", "#ff7f0e", "#1f77b4"],
        width=0.75,
    )
    ax.set_title("Average N, P, K Requirements Across 22 Crops", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Nutrient Level (kg/ha equivalent)")
    ax.set_ylabel("Crop")
    ax.legend(title="Nutrient", labels=["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_yield_trends_by_crop(yield_df: pd.DataFrame, out_path: Path) -> None:
    """Plot distribution and average yield (tonnes/ha) across the 10 historical crops."""
    order = (
        yield_df.groupby("crop_name")["yield_tonnes_per_ha"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    sns.boxplot(
        data=yield_df,
        y="crop_name",
        x="yield_tonnes_per_ha",
        order=order,
        palette="viridis",
        hue="crop_name",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Yield Distribution by Crop", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Yield (tonnes / ha)")
    axes[0].set_ylabel("Crop")

    mean_yields = yield_df.groupby("crop_name")["yield_tonnes_per_ha"].mean().reindex(order)
    sns.barplot(
        x=mean_yields.values,
        y=mean_yields.index,
        palette="viridis",
        hue=mean_yields.index,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Average Yield by Crop", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Mean Yield (tonnes / ha)")
    axes[1].set_ylabel("")

    for idx, val in enumerate(mean_yields.values):
        axes[1].text(val + 0.3, idx, f"{val:.2f}", va="center", fontsize=9)

    fig.suptitle("Historical Crop Yield Analysis (10 Crops)", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_climate_vs_yield(yield_df: pd.DataFrame, out_path: Path) -> None:
    """Plot rainfall, temperature, and pesticides vs. yield with an Egypt highlight."""
    egypt_df = yield_df[yield_df["country"].str.lower() == "egypt"].copy()
    global_sample = yield_df.sample(n=min(4000, len(yield_df)), random_state=42)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Rainfall vs Yield
    ax = axes[0, 0]
    ax.scatter(
        global_sample["rainfall_mm"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.25,
        s=15,
        color="#4c72b0",
        label="Global (sample)",
    )
    if not egypt_df.empty:
        ax.scatter(
            egypt_df["rainfall_mm"],
            egypt_df["yield_tonnes_per_ha"],
            alpha=0.8,
            s=30,
            color="#d62728",
            label="Egypt",
        )
    ax.set_title("Rainfall vs. Yield", fontweight="bold")
    ax.set_xlabel("Annual Rainfall (mm)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    # 2. Average Temp vs Yield
    ax = axes[0, 1]
    ax.scatter(
        global_sample["avg_temp"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.25,
        s=15,
        color="#55a868",
        label="Global (sample)",
    )
    if not egypt_df.empty:
        ax.scatter(
            egypt_df["avg_temp"],
            egypt_df["yield_tonnes_per_ha"],
            alpha=0.8,
            s=30,
            color="#d62728",
            label="Egypt",
        )
    ax.set_title("Average Temperature vs. Yield", fontweight="bold")
    ax.set_xlabel("Average Temperature (°C)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    # 3. Pesticides vs Yield (log1p x-scale for readability)
    ax = axes[1, 0]
    ax.scatter(
        global_sample["pesticides_tonnes"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.25,
        s=15,
        color="#8172b3",
        label="Global (sample)",
    )
    if not egypt_df.empty:
        ax.scatter(
            egypt_df["pesticides_tonnes"],
            egypt_df["yield_tonnes_per_ha"],
            alpha=0.8,
            s=30,
            color="#d62728",
            label="Egypt",
        )
    ax.set_xscale("symlog")
    ax.set_title("Pesticides vs. Yield (symlog scale)", fontweight="bold")
    ax.set_xlabel("Pesticides (tonnes)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    # 4. Dedicated Egypt breakdown by crop
    ax = axes[1, 1]
    if not egypt_df.empty:
        egypt_crop_means = (
            egypt_df.groupby("crop_name")["yield_tonnes_per_ha"]
            .mean()
            .sort_values(ascending=True)
        )
        egypt_crop_means.plot(kind="barh", ax=ax, color="#d62728", alpha=0.85)
        for idx, val in enumerate(egypt_crop_means.values):
            ax.text(val + 0.3, idx, f"{val:.2f}", va="center", fontsize=9)
        ax.set_title("Egypt Breakdown: Mean Yield by Crop", fontweight="bold")
        ax.set_xlabel("Mean Yield (tonnes / ha)")
        ax.set_ylabel("Crop")
    else:
        ax.text(0.5, 0.5, "No Egypt records found", ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle(
        "Climate & Pesticide Drivers vs. Crop Yield (with Egypt Highlight)",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> list[Path]:
    """Run all EDA visualizations and return generated file paths."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    crop_df, yield_df = load_tables_from_db()

    outputs = [
        FIGURES_DIR / "soil_climate_correlation.png",
        FIGURES_DIR / "npk_by_crop.png",
        FIGURES_DIR / "yield_trends_by_crop.png",
        FIGURES_DIR / "climate_vs_yield.png",
    ]

    plot_soil_climate_correlation(crop_df, outputs[0])
    plot_npk_by_crop(crop_df, outputs[1])
    plot_yield_trends_by_crop(yield_df, outputs[2])
    plot_climate_vs_yield(yield_df, outputs[3])

    for path in outputs:
        print(f"Generated figure: {path.relative_to(PROJECT_ROOT)}")
    return outputs


if __name__ == "__main__":
    run_eda()
