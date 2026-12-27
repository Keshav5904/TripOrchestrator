"""
weather_tool.py  -  weather using the OpenWeather API (plain API call, no MCP).

.env key needed: OPENWEATHER_API_KEY
"""

import os
from collections import defaultdict

import requests
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_URL = "https://api.openweathermap.org/data/2.5"


def fetch(endpoint, city):
    """Call the OpenWeather API and return the answer as a dictionary.
    units=metric means temperatures are in Celsius."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENWEATHER_API_KEY is missing in the .env file")

    params = {"q": city, "appid": api_key, "units": "metric"}
    response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=15)

    if response.status_code == 404:
        raise ValueError(f"City '{city}' not found")
    response.raise_for_status()
    return response.json()


def get_current_weather(city):
    """Weather right now: temperature, conditions, humidity, wind."""
    data = fetch("weather", city)
    return (
        f"Current weather in {data['name']}: "
        f"{data['weather'][0]['description']}, "
        f"{data['main']['temp']}°C (feels like {data['main']['feels_like']}°C), "
        f"humidity {data['main']['humidity']}%, "
        f"wind {data['wind']['speed']} m/s."
    )


def get_weather(city):
    """Short forecast (up to 5 days), one line per day."""
    data = fetch("forecast", city)

    # OpenWeather sends a forecast every 3 hours. We group them by DATE
    # so the LLM gets one short line per day instead of 40 lines.
    days = defaultdict(list)
    for item in data["list"]:
        days[item["dt_txt"].split(" ")[0]].append(item)

    lines = [f"Forecast for {data['city']['name']}:"]
    for date, items in days.items():
        temps = [i["main"]["temp"] for i in items]
        rain_chance = max(i.get("pop", 0) for i in items) * 100  # "pop" = chance of rain (0 to 1)
        conditions = items[len(items) // 2]["weather"][0]["description"]  # a midday-ish reading
        lines.append(f"{date}: {conditions}, {min(temps):.0f}-{max(temps):.0f}°C, rain chance {rain_chance:.0f}%")

    return "\n".join(lines)