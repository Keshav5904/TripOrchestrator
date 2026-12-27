"""
weather_server.py  -  our OWN MCP server (it gives weather tools to the agents).

HOW IT WORKS:
    1. This file is started automatically by mcp_client.py (transport = "stdio").
    2. It offers 2 tools:  get_current_weather(city)  and  get_forecast(city)
    3. Each tool calls the OpenWeather API and returns short, easy-to-read text.

You normally do NOT run this file yourself. mcp_client.py starts it.
(To test it, run tests/test_weather_server.py)

.env key needed: OPENWEATHER_API_KEY

IMPORTANT: a stdio MCP server talks through the terminal, so never use print()
in this file. Extra prints would break the connection. Return text instead.
"""

import os
from collections import defaultdict

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()  # read OPENWEATHER_API_KEY from the .env file

API_KEY = os.getenv("OPENWEATHER_API_KEY")
BASE_URL = "https://api.openweathermap.org/data/2.5"

# Create the MCP server. "weather" is just its display name.
mcp = FastMCP("weather")


async def fetch(endpoint, city):
    """Call the OpenWeather API and return the data as a dictionary.
    units=metric means temperatures are in Celsius."""
    if not API_KEY:
        raise RuntimeError("OPENWEATHER_API_KEY is missing in the .env file")

    params = {"q": city, "appid": API_KEY, "units": "metric"}
    async with httpx.AsyncClient(timeout=15) as http:
        response = await http.get(f"{BASE_URL}/{endpoint}", params=params)

    if response.status_code == 404:
        raise ValueError(f"City '{city}' not found")
    response.raise_for_status()  # any other error (like a wrong key) stops here
    return response.json()


# @mcp.tool() turns a normal function into an MCP tool.
# The docstring is shown to the AI so it knows WHEN to use the tool.
@mcp.tool()
async def get_current_weather(city: str) -> str:
    """Get the current weather for a city (temperature, conditions, humidity, wind)."""
    data = await fetch("weather", city)

    return (
        f"Current weather in {data['name']}: "
        f"{data['weather'][0]['description']}, "
        f"{data['main']['temp']}°C (feels like {data['main']['feels_like']}°C), "
        f"humidity {data['main']['humidity']}%, "
        f"wind {data['wind']['speed']} m/s."
    )


@mcp.tool()
async def get_forecast(city: str) -> str:
    """Get a short weather forecast (up to 5 days) for a city, one line per day."""
    data = await fetch("forecast", city)

    # OpenWeather sends a forecast every 3 hours. We group them by DATE
    # so the AI gets one short line per day instead of 40 lines.
    days = defaultdict(list)
    for item in data["list"]:
        date = item["dt_txt"].split(" ")[0]  # "2027-01-20 12:00:00" -> "2027-01-20"
        days[date].append(item)

    lines = [f"Forecast for {data['city']['name']}:"]
    for date, items in days.items():
        temps = [i["main"]["temp"] for i in items]
        rain_chance = max(i.get("pop", 0) for i in items) * 100  # "pop" = chance of rain (0 to 1)
        conditions = items[len(items) // 2]["weather"][0]["description"]  # a midday-ish reading

        lines.append(
            f"{date}: {conditions}, {min(temps):.0f}-{max(temps):.0f}°C, "
            f"rain chance {rain_chance:.0f}%"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")  # wait for the client to send tool requests