"""
TripOrchestrator VERSION 2: same graph as main.py, but flights, hotels and weather
now come from MCP servers. Everything else is reused from main.py.
"""
import asyncio
import json
import re
import traceback

from langchain_core.messages import AIMessage

import main as v1                # your working version
from mcp_client import client    # the three MCP servers


# Regions have no airport of their own, so use the nearest main city
REGIONS = {"kashmir": "Srinagar", "ladakh": "Leh", "kerala": "Kochi", "rajasthan": "Jaipur"}


def main_city(place):
    return REGIONS.get(place.strip().lower(), place)


def call_tool(server, name, args):
    """Call one MCP tool and return its reply as plain text."""
    async def run():
        tools = await client.get_tools(server_name=server)
        tool = next(t for t in tools if t.name == name)
        result = await tool.ainvoke(args)
        if isinstance(result, list):  # MCP replies arrive as a list of text blocks
            return "\n".join(b.get("text", "") for b in result if isinstance(b, dict))
        return str(result)

    return asyncio.run(run())  # MCP is async, your graph is not: this bridges the two


def flight_agent(state):
    """Step 1: round-trip flights from the SerpAPI MCP server."""
    try:
        origin = v1.get_airport_code(main_city(state["origin"]))
        destination = v1.get_airport_code(main_city(state["destination"]))
        if not (origin and destination):
            raise ValueError("airport code not found")

        reply = call_tool("serpapi", "search", {"params": {
            "engine": "google_flights",
            "departure_id": origin,
            "arrival_id": destination,
            "outbound_date": state["departure_date"],
            "return_date": state["return_date"],
            "type": "1",  # 1 = round trip
            "adults": state.get("travelers", 1),
            "currency": "INR",
        }, "mode": "compact"})

        found = json.loads(reply)
        options = found.get("best_flights", []) + found.get("other_flights", [])
        lines = []
        for option in options[:5]:  # keep only what the LLM needs
            legs = option["flights"]
            names = ", ".join(f"{f.get('airline', '')} {f.get('flight_number', '')}" for f in legs)
            lines.append(
                f"{names}: leaves {legs[0]['departure_airport']['time']}, "
                f"arrives {legs[-1]['arrival_airport']['time']}, stops {len(legs) - 1}, "
                f"INR {option.get('price', 'not available')}"
            )
        if not lines:
            raise ValueError(found.get("error", "no flights found"))

        data = (f"Round trip {origin}-{destination}. Price is the total for all travelers. "
                "Times are for the outbound flight only.\n" + "\n".join(lines))
    except Exception as error:
        traceback.print_exc()
        data = f"Flight data unavailable ({type(error).__name__}). Do not invent flights."

    return {"flight_results": data, "messages": [AIMessage(content="Flight results fetched")]}


def hotel_agent(state):
    """Step 2: hotel suggestions from the Tavily MCP server."""
    try:
        reply = call_tool("tavily", "tavily_search",
                          {"query": f"Best budget hotels in {state['destination']} with price per night"})
        results = json.loads(reply)["results"][:5]
        data = v1.clip("\n\n".join(f"{r['title']}\n{r['content'][:600]}" for r in results))
    except Exception as error:
        # Only the error type: the Tavily URL contains your API key
        data = f"Hotel data unavailable ({type(error).__name__}). Do not invent hotels."

    rooms = (state.get("travelers", 1) + 1) // 2  # 2 people per room
    data += f"\n\nBook {rooms} room(s), 2 people per room. Multiply the room price by {rooms}."

    return {"hotel_results": data, "messages": [AIMessage(content="Hotel information fetched")]}


def weather_agent(state):
    """Step 3: forecast from your own weather MCP server."""
    try:
        data = call_tool("weather", "get_forecast", {"city": main_city(state["destination"])})
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", data)
        if dates and max(dates) < state["departure_date"]:
            data = ("Forecast not available yet for the travel dates. "
                    "Say this clearly and do not guess the weather.")
        data = v1.clip(data)
    except Exception as error:
        data = f"Weather data unavailable ({type(error).__name__}). Do not invent weather."

    return {"weather_results": data, "messages": [AIMessage(content="Weather information fetched")]}


# Swap the three agents inside main.py, then rebuild the same graph
v1.flight_agent = flight_agent
v1.hotel_agent = hotel_agent
v1.weather_agent = weather_agent
v1.app = v1.build_graph(v1.checkpointer)

app, conn = v1.app, v1.conn  # so frontend.py can import them from here

if __name__ == "__main__":
    v1.main()