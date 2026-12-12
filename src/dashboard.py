"""Interactive Streamlit Dashboard for the Smart Farm Decision Support System (SF-DSS).

Communicates with the FastAPI backend on http://127.0.0.1:8001 by default,
with graceful fallback to local SFInferenceService if the API is offline.
Launch: streamlit run src/dashboard.py --server.port 8501
"""

from pathlib import Path
import sys
from typing import Any
import folium
from folium.plugins import LocateControl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inference import SFInferenceService
from weather_api import fetch_current_weather

API_BASE_URL = "http://127.0.0.1:8001"
YIELD_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "yield_clean.csv"
CROP_FEATURES_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "crop_features.csv"
RAW_CROP_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "Crop_recommendation.csv"

AREA_UNIT_TO_HA = {
    "Feddan (فدان)": 0.42008333,
    "Hectare (هكتار)": 1.0,
    "Qirat (قيراط)": 0.01750347,
    "Sahm (سهم)": 0.00072931,
}

st.set_page_config(
    page_title="Smart Farm Decision Support System (SF-DSS)",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource
def get_local_service() -> SFInferenceService:
    """Lazily initialize local inference service for offline-API fallback."""
    return SFInferenceService()


@st.cache_data(ttl=300)
def load_yield_analytics_df() -> pd.DataFrame:
    """Load processed historical yield data for interactive analytics."""
    return pd.read_csv(YIELD_CSV_PATH)


@st.cache_data(ttl=300)
def load_crop_features_df() -> pd.DataFrame:
    """Load processed crop features dataset with fallback to raw Crop_recommendation.csv."""
    if CROP_FEATURES_CSV_PATH.exists():
        return pd.read_csv(CROP_FEATURES_CSV_PATH)
    raw_df = pd.read_csv(RAW_CROP_CSV_PATH)
    if "label" in raw_df.columns and "crop_name" not in raw_df.columns:
        raw_df = raw_df.rename(columns={"label": "crop_name"})
    raw_df["crop_name"] = raw_df["crop_name"].astype(str).str.strip().str.lower()
    return raw_df


def build_soil_climate_correlation_fig(
    crop_df: pd.DataFrame, country_df: pd.DataFrame, selected_country: str
) -> plt.Figure:
    """Figure 1: Soil & Climate correlation heatmap filtered to selected country's climate envelope."""
    min_temp = float(country_df["avg_temp"].min())
    max_temp = float(country_df["avg_temp"].max())
    min_rain = float(country_df["rainfall_mm"].min())
    max_rain = float(country_df["rainfall_mm"].max())

    filtered = crop_df[
        (crop_df["temperature"] >= min_temp - 5.0)
        & (crop_df["temperature"] <= max_temp + 5.0)
        & (crop_df["rainfall"] >= max(0.0, min_rain - 150.0))
        & (crop_df["rainfall"] <= max_rain + 150.0)
    ]

    if len(filtered) < 30:
        plot_df = crop_df
        subtitle = "Global Climate Baseline (<30 matching climate rows)"
    else:
        plot_df = filtered
        subtitle = (
            f"Climate filter: {min_temp - 5.0:.1f}–{max_temp + 5.0:.1f} °C, "
            f"{max(0.0, min_rain - 150.0):.0f}–{max_rain + 150.0:.0f} mm (n={len(plot_df)})"
        )

    cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    corr = plot_df[cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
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
    ax.set_title(
        f"Soil & Climate Feature Correlation Heatmap ({selected_country})\n{subtitle}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    fig.tight_layout()
    return fig


def build_npk_by_crop_fig(
    crop_df: pd.DataFrame, country_df: pd.DataFrame, selected_country: str
) -> plt.Figure:
    """Figure 2: Average N, P, K requirements across 22 crops with country crops highlighted at top."""
    country_crops = set(country_df["crop_name"].astype(str).str.strip().str.lower().unique())
    npk_means = crop_df.groupby("crop_name")[["N", "P", "K"]].mean().copy()
    npk_means["total"] = npk_means.sum(axis=1)
    npk_means["is_country_crop"] = npk_means.index.to_series().str.lower().isin(country_crops)

    # barh plots first row at bottom and last row at top -> put is_country_crop=True at bottom of df (top of chart)
    npk_means = npk_means.sort_values(["is_country_crop", "total"], ascending=[True, True])
    display_labels = [
        f"★ {crop}" if is_match else crop
        for crop, is_match in zip(npk_means.index, npk_means["is_country_crop"])
    ]
    plot_data = npk_means[["N", "P", "K"]].copy()
    plot_data.index = display_labels

    fig, ax = plt.subplots(figsize=(9, 7))
    plot_data.plot(kind="barh", ax=ax, color=["#2ca02c", "#ff7f0e", "#1f77b4"], width=0.75)
    ax.set_title(
        f"Average N, P, K Requirements (★ = Cultivated in {selected_country})",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Mean Nutrient Level")
    ax.set_ylabel("Crop")
    ax.legend(title="Nutrient", labels=["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"])
    fig.tight_layout()
    return fig


def build_yield_trends_fig(country_df: pd.DataFrame, selected_country: str) -> plt.Figure:
    """Figure 3: Historical crop yield distribution & mean bar chart for selected_country."""
    order = (
        country_df.groupby("crop_name")["yield_tonnes_per_ha"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    sns.boxplot(
        data=country_df,
        y="crop_name",
        x="yield_tonnes_per_ha",
        order=order,
        palette="viridis",
        hue="crop_name",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Yield Distribution", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Yield (tonnes / ha)")
    axes[0].set_ylabel("Crop")

    mean_yields = country_df.groupby("crop_name")["yield_tonnes_per_ha"].mean().reindex(order)
    sns.barplot(
        x=mean_yields.values,
        y=mean_yields.index,
        palette="viridis",
        hue=mean_yields.index,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Average Yield", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean Yield (tonnes / ha)")
    axes[1].set_ylabel("")

    x_offset = max(mean_yields.max() * 0.02, 0.2) if not mean_yields.empty else 0.2
    for idx, val in enumerate(mean_yields.values):
        axes[1].text(val + x_offset, idx, f"{val:.2f}", va="center", fontsize=8.5)

    fig.suptitle(f"Historical Crop Yield Analysis — {selected_country}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def build_climate_vs_yield_fig(
    yield_df: pd.DataFrame, country_df: pd.DataFrame, selected_country: str
) -> plt.Figure:
    """Figure 4: Climate & pesticide drivers vs yield with selected_country highlighted."""
    global_sample = yield_df.sample(n=min(4000, len(yield_df)), random_state=42)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0, 0]
    ax.scatter(
        global_sample["rainfall_mm"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.22,
        s=12,
        color="#4c72b0",
        label="Global (sample)",
    )
    ax.scatter(
        country_df["rainfall_mm"],
        country_df["yield_tonnes_per_ha"],
        alpha=0.85,
        s=25,
        color="#d62728",
        label=selected_country,
    )
    ax.set_title("Rainfall vs. Yield", fontweight="bold")
    ax.set_xlabel("Annual Rainfall (mm)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    ax = axes[0, 1]
    ax.scatter(
        global_sample["avg_temp"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.22,
        s=12,
        color="#55a868",
        label="Global (sample)",
    )
    ax.scatter(
        country_df["avg_temp"],
        country_df["yield_tonnes_per_ha"],
        alpha=0.85,
        s=25,
        color="#d62728",
        label=selected_country,
    )
    ax.set_title("Average Temperature vs. Yield", fontweight="bold")
    ax.set_xlabel("Average Temperature (°C)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    ax = axes[1, 0]
    ax.scatter(
        global_sample["pesticides_tonnes"],
        global_sample["yield_tonnes_per_ha"],
        alpha=0.22,
        s=12,
        color="#8172b3",
        label="Global (sample)",
    )
    ax.scatter(
        country_df["pesticides_tonnes"],
        country_df["yield_tonnes_per_ha"],
        alpha=0.85,
        s=25,
        color="#d62728",
        label=selected_country,
    )
    ax.set_xscale("symlog")
    ax.set_title("Pesticides vs. Yield (symlog scale)", fontweight="bold")
    ax.set_xlabel("Pesticides (tonnes)")
    ax.set_ylabel("Yield (tonnes / ha)")
    ax.legend()

    ax = axes[1, 1]
    country_crop_means = (
        country_df.groupby("crop_name")["yield_tonnes_per_ha"].mean().sort_values(ascending=True)
    )
    country_crop_means.plot(kind="barh", ax=ax, color="#d62728", alpha=0.85)
    x_offset = max(country_crop_means.max() * 0.02, 0.2) if not country_crop_means.empty else 0.2
    for idx, val in enumerate(country_crop_means.values):
        ax.text(val + x_offset, idx, f"{val:.2f}", va="center", fontsize=8.5)
    ax.set_title(f"{selected_country} Breakdown: Mean Yield by Crop", fontweight="bold")
    ax.set_xlabel("Mean Yield (tonnes / ha)")
    ax.set_ylabel("Crop")

    fig.suptitle(
        f"Climate & Pesticide Drivers vs. Crop Yield ({selected_country} Highlight)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def check_api_online(base_url: str) -> bool:
    """Check whether the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{base_url}/health", timeout=2.0)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def fetch_metadata(base_url: str, api_online: bool) -> dict[str, Any]:
    """Fetch supported countries and crops from API or local service."""
    if api_online:
        try:
            resp = requests.get(f"{base_url}/metadata", timeout=5.0)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            pass
    return get_local_service().get_metadata()


def run_prediction(base_url: str, api_online: bool, payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Run prediction via FastAPI or fallback to local SFInferenceService."""
    if api_online:
        try:
            resp = requests.post(f"{base_url}/predict", json=payload, timeout=15.0)
            if resp.status_code == 200:
                return resp.json(), "FastAPI (http://127.0.0.1:8001)"
            detail = resp.json().get("detail", resp.text)
            raise RuntimeError(f"API Error ({resp.status_code}): {detail}")
        except requests.RequestException:
            pass
    result = get_local_service().predict_and_log(payload)
    return result, "Local Inference Fallback"


def fetch_history(base_url: str, api_online: bool, limit: int = 50) -> list[dict[str, Any]]:
    """Load prediction history from FastAPI or local SQLite."""
    if api_online:
        try:
            resp = requests.get(f"{base_url}/predictions/history", params={"limit": limit}, timeout=5.0)
            resp.raise_for_status()
            return resp.json().get("predictions", [])
        except requests.RequestException:
            pass
    return get_local_service().get_prediction_history(limit=limit)


def render_agronomic_feedback(payload: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Generate concise agronomic feedback based on soil and weather inputs."""
    notes: list[str] = []
    ph = payload["ph"]
    if ph < 5.5:
        notes.append(f"Soil pH ({ph:.1f}) is acidic; consider agricultural lime if growing neutral-pH crops.")
    elif ph > 7.8:
        notes.append(f"Soil pH ({ph:.1f}) is alkaline; monitor micronutrient availability (Fe, Zn).")
    else:
        notes.append(f"Soil pH ({ph:.1f}) is within the optimal neutral agricultural range (5.5–7.8).")

    npk_total = payload["nitrogen"] + payload["phosphorus"] + payload["potassium"]
    notes.append(
        f"Total macronutrient index (N+P+K = {npk_total:.0f}): "
        f"N={payload['nitrogen']:.0f}, P={payload['phosphorus']:.0f}, K={payload['potassium']:.0f}."
    )

    weather = result["weather_used"]
    if weather["rainfall_mm"] < 5.0:
        notes.append(
            f"Current rainfall is low ({weather['rainfall_mm']:.1f} mm); "
            "irrigation scheduling is recommended for moisture-sensitive crops."
        )
    return notes


def main() -> None:
    st.title("🌱 Smart Farm Decision Support System (SF-DSS)")
    st.caption(
        "Crop Recommendation (Classification) & Yield Prediction (Regression) using Soil, "
        "Historical Yields, and Live Open-Meteo Weather."
    )

    api_online = check_api_online(API_BASE_URL)
    metadata = fetch_metadata(API_BASE_URL, api_online)
    countries = metadata.get("supported_countries", ["Egypt"])
    yield_crops = metadata.get("supported_yield_crops", ["maize", "rice", "wheat"])

    # Sidebar Controls
    with st.sidebar:
        st.header("Farm & Field Inputs")
        if api_online:
            st.success("Backend: FastAPI Online (:8001)")
        else:
            st.info("Backend: Local Inference Mode (:8001 offline)")

        farm_name = st.text_input("Farm Name", value="Mansoura Research Farm")
        default_country_idx = countries.index("Egypt") if "Egypt" in countries else 0
        country = st.selectbox("Country", options=countries, index=default_country_idx)

        if "lat" not in st.session_state:
            st.session_state.lat = 31.0409
        if "lon" not in st.session_state:
            st.session_state.lon = 31.3785

        if st.button("📍 Detect My Current Location", use_container_width=True):
            try:
                geo_resp = requests.get("http://ip-api.com/json/", timeout=5.0)
                geo_resp.raise_for_status()
                geo_data = geo_resp.json()
                if geo_data.get("status") == "success" and "lat" in geo_data and "lon" in geo_data:
                    st.session_state.lat = float(geo_data["lat"])
                    st.session_state.lon = float(geo_data["lon"])
                    st.rerun()
                else:
                    st.warning("Could not determine current location from IP geolocation.")
            except requests.RequestException as exc:
                st.warning(f"Location detection failed: {exc}")

        location_map = folium.Map(
            location=[st.session_state.lat, st.session_state.lon],
            zoom_start=10,
        )
        LocateControl(auto_start=False).add_to(location_map)
        folium.Marker(
            location=[st.session_state.lat, st.session_state.lon],
            tooltip="Selected Farm Location",
            popup=f"Lat: {st.session_state.lat:.4f}, Lon: {st.session_state.lon:.4f}",
            icon=folium.Icon(color="green", icon="leaf"),
        ).add_to(location_map)

        map_state = st_folium(
            location_map,
            height=240,
            use_container_width=True,
            key="farm_location_map",
        )
        last_clicked = map_state.get("last_clicked") if isinstance(map_state, dict) else None
        if last_clicked and "lat" in last_clicked and "lng" in last_clicked:
            clicked_lat = round(float(last_clicked["lat"]), 6)
            clicked_lon = round(float(last_clicked["lng"]), 6)
            if (
                clicked_lat != round(st.session_state.lat, 6)
                or clicked_lon != round(st.session_state.lon, 6)
            ):
                st.session_state.lat = clicked_lat
                st.session_state.lon = clicked_lon
                st.rerun()

        with st.expander("Advanced: Exact GPS Coordinates", expanded=False):
            col_lat, col_lon = st.columns(2)
            with col_lat:
                input_lat = st.number_input(
                    "Latitude",
                    min_value=-90.0,
                    max_value=90.0,
                    value=float(st.session_state.lat),
                    format="%.4f",
                )
            with col_lon:
                input_lon = st.number_input(
                    "Longitude",
                    min_value=-180.0,
                    max_value=180.0,
                    value=float(st.session_state.lon),
                    format="%.4f",
                )
            if round(input_lat, 4) != round(st.session_state.lat, 4) or round(input_lon, 4) != round(
                st.session_state.lon, 4
            ):
                st.session_state.lat = float(input_lat)
                st.session_state.lon = float(input_lon)
                st.rerun()

        latitude = float(st.session_state.lat)
        longitude = float(st.session_state.lon)

        col_area, col_unit = st.columns([1.2, 1.0])
        with col_area:
            area_value = st.number_input(
                "Farm Area",
                min_value=0.01,
                max_value=1000000.0,
                value=10.0,
                step=0.5,
            )
        with col_unit:
            area_unit = st.selectbox(
                "Area Unit",
                options=list(AREA_UNIT_TO_HA.keys()),
                index=0,
            )
        area_hectares = float(area_value) * AREA_UNIT_TO_HA[area_unit]
        st.caption(f"Converted area: {area_hectares:.4f} ha")

        st.divider()
        st.subheader("Weather Source")
        use_live_weather = st.checkbox("Fetch Live Weather (Open-Meteo API)", value=True)

        if use_live_weather:
            if st.button("Preview Live Weather"):
                try:
                    preview = fetch_current_weather(latitude, longitude)
                    st.write(
                        f"**{preview['temperature_c']:.1f} °C** | "
                        f"Humidity **{preview['relative_humidity_pct']:.0f}%** | "
                        f"Rain **{preview['rainfall_mm']:.1f} mm**"
                    )
                except Exception as exc:
                    st.error(f"Weather fetch failed: {exc}")
            temperature = None
            humidity = None
            rainfall_mm = None
        else:
            temperature = st.slider("Temperature (°C)", min_value=-5.0, max_value=50.0, value=24.0, step=0.5)
            humidity = st.slider("Relative Humidity (%)", min_value=5.0, max_value=100.0, value=65.0, step=1.0)
            rainfall_mm = st.slider("Rainfall (mm)", min_value=0.0, max_value=400.0, value=50.0, step=5.0)

        st.divider()
        st.subheader("Soil & Crop Inputs")
        nitrogen = st.slider("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
        phosphorus = st.slider("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
        potassium = st.slider("Potassium (K)", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
        ph = st.slider("Soil pH", min_value=3.0, max_value=10.0, value=6.5, step=0.1)
        moisture = st.slider("Soil Moisture (%)", min_value=0.0, max_value=100.0, value=45.0, step=1.0)
        pesticides_tonnes = st.number_input("Pesticides (tonnes)", min_value=0.0, max_value=500000.0, value=100.0, step=10.0)

        yield_override = st.selectbox(
            "Yield Crop Override (Optional)",
            options=["Auto (Match Recommendation)"] + yield_crops,
            index=0,
        )
        target_yield_crop = None if yield_override.startswith("Auto") else yield_override

        run_btn = st.button("🚀 Run Recommendation & Yield Forecast", type="primary", use_container_width=True)

    tab1, tab2, tab3 = st.tabs(
        [
            "🌾 Smart Recommendation & Yield Forecast",
            "📊 Soil, Climate & Historical Analytics",
            "🗄️ Farm Prediction History (SQL Log)",
        ]
    )

    # Tab 1: Recommendation & Yield Forecast
    with tab1:
        if run_btn:
            payload = {
                "farm_name": farm_name,
                "country": country,
                "latitude": latitude,
                "longitude": longitude,
                "area_hectares": area_hectares,
                "nitrogen": nitrogen,
                "phosphorus": phosphorus,
                "potassium": potassium,
                "ph": ph,
                "moisture": moisture,
                "pesticides_tonnes": pesticides_tonnes,
                "use_live_weather": use_live_weather,
                "temperature": temperature,
                "humidity": humidity,
                "rainfall_mm": rainfall_mm,
                "target_yield_crop": target_yield_crop,
            }
            try:
                result, mode_used = run_prediction(API_BASE_URL, api_online, payload)
                st.session_state["last_result"] = result
                st.session_state["last_payload"] = payload
                st.session_state["last_mode"] = mode_used
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        if "last_result" in st.session_state:
            result = st.session_state["last_result"]
            last_payload = st.session_state["last_payload"]
            weather_used = result["weather_used"]

            st.caption(
                f"Prediction ID #{result['prediction_id']} | Execution: {st.session_state['last_mode']}"
            )
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Recommended Crop",
                result["recommended_crop"].title(),
                f"{result['confidence']:.1%} confidence",
            )
            k2.metric(
                f"Predicted Yield ({result['yield_crop_used'].title()})",
                f"{result['predicted_yield_tonnes_per_ha']:.2f} t/ha",
            )
            k3.metric(
                "Total Farm Output",
                f"{result['total_estimated_yield_tonnes']:.2f} tonnes",
                f"{result['area_hectares']:.1f} ha",
            )
            k4.metric(
                f"Weather ({weather_used['source']})",
                f"{weather_used['temperature_c']:.1f} °C",
                f"RH {weather_used['relative_humidity_pct']:.0f}% | Rain {weather_used['rainfall_mm']:.1f} mm",
            )

            if result.get("yield_note"):
                st.info(result["yield_note"])

            col_chart, col_notes = st.columns([1.2, 1.0])
            with col_chart:
                st.subheader("Top-3 Crop Recommendations")
                top3_df = pd.DataFrame(result["top_3_crops"])
                top3_df["probability_pct"] = (top3_df["probability"] * 100.0).round(2)
                st.bar_chart(top3_df.set_index("crop_name")["probability_pct"])

            with col_notes:
                st.subheader("Agronomic Feedback")
                for note in render_agronomic_feedback(last_payload, result):
                    st.markdown(f"- {note}")
        else:
            st.info("Configure farm, soil, and weather inputs in the sidebar and click **Run Recommendation & Yield Forecast**.")

    # Tab 2: Historical & EDA Analytics
    with tab2:
        st.subheader("Soil, Climate & Historical Yield Analytics")
        yield_df = load_yield_analytics_df()
        crop_features_df = load_crop_features_df()
        country_options = sorted(yield_df["country"].unique().tolist())

        selected_country = st.selectbox(
            "Highlight Country",
            options=country_options,
            index=country_options.index("Egypt") if "Egypt" in country_options else 0,
            key="analytics_highlight_country",
        )

        country_df = yield_df[yield_df["country"] == selected_country]
        global_crop_avg = yield_df.groupby("crop_name")["yield_tonnes_per_ha"].mean().rename("Global Mean (t/ha)")
        country_crop_avg = country_df.groupby("crop_name")["yield_tonnes_per_ha"].mean().rename(
            f"{selected_country} Mean (t/ha)"
        )
        comparison_df = pd.concat([country_crop_avg, global_crop_avg], axis=1).dropna()

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown(f"**{selected_country} vs. Global Mean Yield by Crop (t/ha)**")
            st.bar_chart(comparison_df)
        with c_right:
            st.markdown(f"**{selected_country} Yield Trend Over Time (1990–2013)**")
            trend_df = (
                country_df.pivot_table(
                    index="year", columns="crop_name", values="yield_tonnes_per_ha", aggfunc="mean"
                )
                .sort_index()
            )
            st.line_chart(trend_df)

        st.divider()
        st.subheader(f"Dynamic EDA Figures — {selected_country}")

        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            fig1 = build_soil_climate_correlation_fig(crop_features_df, country_df, selected_country)
            st.pyplot(fig1)
            plt.close(fig1)
        with row1_col2:
            fig2 = build_npk_by_crop_fig(crop_features_df, country_df, selected_country)
            st.pyplot(fig2)
            plt.close(fig2)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            fig3 = build_yield_trends_fig(country_df, selected_country)
            st.pyplot(fig3)
            plt.close(fig3)
        with row2_col2:
            fig4 = build_climate_vs_yield_fig(yield_df, country_df, selected_country)
            st.pyplot(fig4)
            plt.close(fig4)

    # Tab 3: Farm Prediction History
    with tab3:
        st.subheader("Saved Predictions in SQLite (`data/smart_farm.db`)")
        if st.button("🔄 Refresh History"):
            st.rerun()
        history_rows = fetch_history(API_BASE_URL, api_online, limit=50)
        if history_rows:
            hist_df = pd.DataFrame(history_rows)
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.info("No predictions logged yet. Run a forecast in Tab 1 to populate the database.")


if __name__ == "__main__":
    main()
