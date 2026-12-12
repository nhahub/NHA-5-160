"""Weather API ingestion module using the free Open-Meteo API."""

from typing import Any
import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherAPIError(RuntimeError):
    """Raised when fetching or parsing weather data fails."""


def fetch_current_weather(
    latitude: float,
    longitude: float,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Fetch current temperature (C), relative humidity (%), and rainfall/precipitation (mm).

    Args:
        latitude: Geographic latitude in decimal degrees (-90 to 90).
        longitude: Geographic longitude in decimal degrees (-180 to 180).
        timeout: HTTP request timeout in seconds.

    Returns:
        Dictionary with normalized current weather metrics.

    Raises:
        ValueError: If latitude or longitude is out of valid range.
        WeatherAPIError: If the API request fails or returns unexpected data.
    """
    if not (-90.0 <= latitude <= 90.0):
        raise ValueError(f"Latitude must be between -90 and 90, got {latitude}")
    if not (-180.0 <= longitude <= 180.0):
        raise ValueError(f"Longitude must be between -180 and 180, got {longitude}")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain",
        "timezone": "auto",
    }

    try:
        response = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise WeatherAPIError(f"Failed to fetch weather from Open-Meteo: {exc}") from exc
    except ValueError as exc:
        raise WeatherAPIError(f"Invalid JSON response from Open-Meteo: {exc}") from exc

    current = payload.get("current")
    if not isinstance(current, dict):
        raise WeatherAPIError("Open-Meteo response missing 'current' weather object.")

    required_keys = ("temperature_2m", "relative_humidity_2m", "precipitation")
    missing = [k for k in required_keys if k not in current or current[k] is None]
    if missing:
        raise WeatherAPIError(f"Open-Meteo response missing required fields: {missing}")

    precipitation_mm = float(current["precipitation"])
    rain_mm = float(current.get("rain") if current.get("rain") is not None else precipitation_mm)

    return {
        "latitude": float(payload.get("latitude", latitude)),
        "longitude": float(payload.get("longitude", longitude)),
        "temperature_c": float(current["temperature_2m"]),
        "relative_humidity_pct": float(current["relative_humidity_2m"]),
        "precipitation_mm": precipitation_mm,
        "rainfall_mm": rain_mm,
        "observed_at": current.get("time"),
        "source": "open-meteo",
    }


if __name__ == "__main__":
    # Test coordinates for Mansoura, Egypt
    mansoura_lat, mansoura_lon = 31.0409, 31.3785
    weather = fetch_current_weather(mansoura_lat, mansoura_lon)
    print("Current weather for Mansoura, Egypt:")
    for key, value in weather.items():
        print(f"  {key}: {value}")
