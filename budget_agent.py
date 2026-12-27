"""Budget agent: plain Python maths, no LLM."""
import json
import re
from datetime import date
from statistics import median

FOOD_AND_TRAVEL = 2000      # INR per person per day (my assumption)
DEFAULT_ROOM_PRICE = 2000   # INR per room per night, if no price is found


def cheapest_flight(flight_text):
    """Cheapest round-trip price for all travelers, or None."""
    try:
        options = json.loads(flight_text)["best_flights"]
        prices = [o["price"] for o in options if o.get("price")]
    except (ValueError, KeyError, TypeError):
        # Plain-text flight list: each line ends with "INR 12345"
        found = re.findall(r"INR\s*([\d,]*\d)\s*$", str(flight_text), re.M)
        prices = [int(p.replace(",", "")) for p in found]
    return min(prices) if prices else None


def room_price(hotel_text):
    """Middle value of the prices mentioned in the hotel search, or the default."""
    found = re.findall(r"(?:₹|INR|Rs\.?)\s*([\d,]*\d)", str(hotel_text))
    prices = [int(p.replace(",", "")) for p in found]
    prices = [p for p in prices if 500 <= p <= 20000]  # ignore odd numbers
    return (int(median(prices)), "from search results") if prices else (DEFAULT_ROOM_PRICE, "default")


def budget_agent(state):
    travelers = state.get("travelers", 1)
    nights = (date.fromisoformat(state["return_date"]) - date.fromisoformat(state["departure_date"])).days
    rooms = (travelers + 1) // 2  # 2 people per room
    price, source = room_price(state.get("hotel_results", ""))
    hotel = price * rooms * nights
    food = FOOD_AND_TRAVEL * travelers * (nights + 1)
    flight = cheapest_flight(state.get("flight_results", ""))
    total = hotel + food + (flight or 0)

    match = re.search(r"INR\s*([\d,]*\d)", state["user_query"])
    budget = int(match.group(1).replace(",", "")) if match else None

    if budget is None:
        result = "Budget not given"
    elif total > budget:
        result = f"Over budget by INR {total - budget:,}"
    elif flight is None:
        result = "Cannot confirm, flight price is missing"
    else:
        result = f"Within budget, INR {budget - total:,} left"

    lines = [
        f"Flights: INR {flight:,} (cheapest option, all travelers)" if flight else "Flights: price not available",
        f"Hotel (estimate): INR {hotel:,} = {price:,} x {rooms} room(s) x {nights} night(s), price {source}",
        f"Food, local travel and tickets (estimate): INR {food:,}",
        f"Total: INR {total:,}" + ("" if flight else " (without flights)"),
        f"Result: {result}",
    ]
    return {"budget_analysis": "\n".join(lines)}