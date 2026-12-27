"""
flight_tool.py  -  flight search using SerpAPI Google Flights (plain API call, no MCP).

.env key needed: SERPAPI_API_KEY
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv(override=True)


def describe(option):
    """Turn ONE flight option (a big dictionary) into one short line of text."""
    legs = option.get("flights", [])  # one entry per flight segment (more than one = stopover)
    if not legs:
        return None

    first, last = legs[0], legs[-1]
    airlines = ", ".join(dict.fromkeys(leg.get("airline", "?") for leg in legs))  # no duplicates
    numbers = ", ".join(leg.get("flight_number", "?") for leg in legs)
    stops = len(legs) - 1

    return (
        f"{airlines} ({numbers}): "
        f"{first.get('departure_airport', {}).get('id')} {first.get('departure_airport', {}).get('time')} -> "
        f"{last.get('arrival_airport', {}).get('id')} {last.get('arrival_airport', {}).get('time')}, "
        f"{option.get('total_duration')} min, {stops} stop(s), price INR {option.get('price', 'n/a')}"
    )


def search_flights(origin_code, destination_code, depart_date, return_date, travelers=1):
    """Search round-trip flights on Google Flights.
    origin_code / destination_code : airport codes like DEL or GOI
    depart_date / return_date      : 'YYYY-MM-DD', must be in the future
    Returns a few short lines of text, one per flight option."""
    api_key = os.getenv("SERPAPI_API_KEY")
    if not api_key:
        raise RuntimeError("SERPAPI_API_KEY is missing in the .env file")

    params = {
        "engine": "google_flights",
        "departure_id": origin_code,
        "arrival_id": destination_code,
        "outbound_date": depart_date,
        "return_date": return_date,
        "type": "1",          # 1 = round trip
        "adults": travelers,
        "currency": "INR",
        "hl": "en",
        "api_key": api_key,
    }
    response = requests.get("https://serpapi.com/search.json", params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    if "error" in data:  # SerpAPI reports problems inside the JSON
        return f"Flight search error: {data['error']}"

    lines = []
    for group in ("best_flights", "other_flights"):
        for option in data.get(group, [])[:5]:  # at most 5 per group keeps the text short
            line = describe(option)
            if line:
                lines.append(f"[{group}] {line}")

    insights = data.get("price_insights", {})
    if insights:
        lines.append(f"Price insight: lowest INR {insights.get('lowest_price')}, level: {insights.get('price_level')}")

    return "\n".join(lines) or "No flights found."