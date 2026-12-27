"""
TripOrchestrator - a team of AI agents that plans a trip.

Flow:  flight -> hotel -> weather -> itinerary -> final
Each step is an "agent" (a small function). They share one notebook (the STATE).
Tools come from MCP servers (see mcp_client.py).
Everything is async because MCP tools are async.
"""

import os
import re
import sys
import uuid
import asyncio
import operator
import traceback
from datetime import datetime, date
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver  # async version of PostgresSaver
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq

from mcp_client import search_flights, search_hotels, get_weather


# =====================================================================
# 1. SETUP
# =====================================================================
load_dotenv()  # read GROQ_API_KEY, DATABASE_URL ... from the .env file

# Windows only: async Postgres crashes without this line
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

try:
    sys.stdout.reconfigure(encoding="utf-8")  # print special characters properly
except Exception:
    pass

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3, max_tokens=3000)

MAX_CHARS = 4000  # maximum length of tool data we send to the LLM
DATE_FORMATS = ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%d/%m/%Y", "%d-%m-%Y")

# Regex patterns (compiled once). They read dates and the route from text.
ROUTE_PATTERN = re.compile(r"Trip from (.+?) to (.+?)\.\s", re.IGNORECASE)
SHORT_RANGE_PATTERN = re.compile(r"(\d{1,2})\s*[-–]\s*(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")  # 20-24 Jan 2027
RANGE_SPLIT_PATTERN = re.compile(r"\s+(?:to|through)\s+|\s+[-–—]\s+", re.IGNORECASE)       # 20 Jan to 24 Jan

# Google Flights needs airport codes. Common cities are here; others are asked from the LLM.
AIRPORT_CODES = {
    "delhi": "DEL", "new delhi": "DEL", "mumbai": "BOM", "goa": "GOI",
    "bengaluru": "BLR", "bangalore": "BLR", "kolkata": "CCU", "chennai": "MAA",
    "hyderabad": "HYD", "pune": "PNQ", "ahmedabad": "AMD", "jaipur": "JAI",
    "kochi": "COK", "udaipur": "UDR", "varanasi": "VNS", "srinagar": "SXR",
    "leh": "IXL", "lucknow": "LKO", "chandigarh": "IXC", "amritsar": "ATQ",
    "dubai": "DXB", "singapore": "SIN", "bangkok": "BKK",
}

# Rules so the LLM does not make up facts (this reduces "hallucination")
RULES = """
STRICT RULES:
1. The budget is the TOTAL for ALL travelers combined, never per person.
2. Use ONLY the flight, hotel and weather data provided. Never invent airlines,
   flight numbers, hotel names, fares or weather. If a price is missing, write
   "price not available" or give a rough range labelled "(estimate)".
3. If the flight data is unavailable or has no prices, say so clearly.
4. Plan exactly the number of days requested. No extra "Day 0".
5. Multiply per-person costs (flights, entry fees, meals) by the number of travelers.
6. End with ONE cost table that adds up correctly. Compare the total with the
   budget and clearly say whether it is within budget. If it is not, suggest
   specific cuts.
7. Do not repeat the same table twice.
8. Keep the plan MEDIUM length and easy to read. For each day give one short
   line each for morning, afternoon and evening (place plus rough cost), and
   a daily cost subtotal. Add only a short list of hotel options and 5 quick
   tips. No packing list and no weather backup plan.
9. The weather data is a short-range forecast and may not cover the travel
   dates. Use it only as a hint and say so if the dates are not covered.
"""


# =====================================================================
# 2. STATE = the shared notebook every agent reads and writes
# =====================================================================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]  # "add" = new messages are appended
    user_query: str
    origin: str
    destination: str
    departure_date: str   # stored as YYYY-MM-DD
    return_date: str      # stored as YYYY-MM-DD
    travelers: int
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str
    llm_calls: int        # how many times the LLM was used


# =====================================================================
# 3. HELPER FUNCTIONS
# =====================================================================
def clip(text, limit=MAX_CHARS):
    """Cut very long text so we do not overload the LLM."""
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "\n...[shortened]"


def extract_route(query):
    """Read origin and destination from 'Trip from Delhi to Goa. ...'"""
    match = ROUTE_PATTERN.search(query + " ")
    return (match.group(1).strip(), match.group(2).strip()) if match else (None, None)


def parse_one_date(value):
    """Try each known format on ONE date. Returns a datetime or None."""
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(value.strip(), date_format)
        except ValueError:
            continue
    return None


def parse_travel_dates(date_text):
    """'20-24 Jan 2027' -> ('2027-01-20', '2027-01-24'). Returns (None, None) if invalid."""
    date_text = date_text.strip()
    short_match = SHORT_RANGE_PATTERN.fullmatch(date_text)

    if short_match:
        # Short style: build two full dates from the pieces
        day1, day2, month, year = short_match.groups()
        parts = [f"{day1} {month} {year}", f"{day2} {month} {year}"]
    else:
        # Long style: "20 Jan 2027 to 24 Jan 2027"
        parts = RANGE_SPLIT_PATTERN.split(date_text)

    if len(parts) != 2:
        return None, None

    start, end = parse_one_date(parts[0]), parse_one_date(parts[1])
    if not start or not end or start > end:  # both must be valid, start must not be after end
        return None, None
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


async def get_airport_code(city):
    """City name -> airport code (Delhi -> DEL).
    1) look in our dictionary (free)  2) if not found, ask the LLM."""
    known = AIRPORT_CODES.get(city.strip().lower())
    if known:
        return known

    reply = await llm.ainvoke(
        f"Give the main commercial airport IATA code for the city '{city}'. "
        "Reply with ONLY the 3 capital letters, or UNKNOWN."
    )
    code = reply.content.strip().upper()
    return code if re.fullmatch(r"[A-Z]{3}", code) else None  # accept only a real 3-letter code


async def call_llm(system_prompt, task, state, draft=None):
    """Used by both LLM agents: builds one prompt from task, rules and collected data."""
    prompt = f"""
{task}

{RULES}

User request:
{state['user_query']}

Flight data:
{state['flight_results']}

Hotel data:
{state['hotel_results']}

Weather data:
{state['weather_results']}
"""
    if draft:  # only the final agent reviews a draft
        prompt += f"\nDraft itinerary:\n{draft}\n"

    return await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])


# =====================================================================
# 4. AGENTS (each agent = one step of the graph)
# =====================================================================
async def flight_agent(state: TravelState):
    """Step 1: get flights from Google Flights (SerpAPI MCP)."""
    origin, destination = state.get("origin"), state.get("destination")

    if not (origin and destination):  # fall back to reading the query text
        origin, destination = extract_route(state["user_query"])

    try:
        if not (origin and destination):
            data = "Flight data unavailable: could not read origin and destination. Do not invent flights."
        elif not (state.get("departure_date") and state.get("return_date")):
            data = "Flight data unavailable: dates are invalid. Do not invent flights."
        else:
            origin_code = await get_airport_code(origin)
            destination_code = await get_airport_code(destination)

            if not (origin_code and destination_code):
                data = "Flight data unavailable: could not find airport codes. Do not invent flights."
            else:
                raw = await search_flights(
                    origin_code, destination_code,
                    state["departure_date"], state["return_date"], state.get("travelers", 1),
                )
                print("[flight_agent]", origin_code, "->", destination_code, "\n", str(raw)[:500])
                data = clip(raw)
    except Exception as error:  # if the tool fails, the plan still continues
        traceback.print_exc()
        data = f"Flight data unavailable ({error}). Do not invent flights."

    return {"flight_results": data, "messages": [AIMessage(content="Flight results fetched")]}


async def hotel_agent(state: TravelState):
    """Step 2: get hotels from Tavily (MCP)."""
    try:
        data = clip(await search_hotels(f"Best budget hotels for {state['user_query']}"))
    except Exception as error:
        data = f"Hotel data unavailable ({error}). Do not invent hotels."

    return {"hotel_results": data, "messages": [AIMessage(content="Hotel information fetched")]}


async def weather_agent(state: TravelState):
    """Step 3: get the forecast from our weather MCP server."""
    destination = state.get("destination") or extract_route(state["user_query"])[1]
    try:
        data = clip(await get_weather(destination))
    except Exception as error:
        data = f"Weather data unavailable ({error}). Do not invent weather."

    return {"weather_results": data, "messages": [AIMessage(content="Weather information fetched")]}


async def itinerary_agent(state: TravelState):
    """Step 4: the LLM writes the first draft of the plan."""
    response = await call_llm(
        "You are an expert, honest travel planner who never invents facts.",
        "Create a day-by-day travel itinerary.",
        state,
    )
    return {"itinerary": response.content, "messages": [response], "llm_calls": state.get("llm_calls", 0) + 1}


async def final_agent(state: TravelState):
    """Step 5: a second LLM call reviews the draft, fixes budget or math mistakes, gives the final plan."""
    response = await call_llm(
        "You are a careful reviewer who checks budgets and removes invented details.",
        "Review the draft itinerary and produce the FINAL travel plan.\n"
        "Fix any budget or math mistakes. Shorten the draft to a clear, "
        "medium-length plan. Keep the cost table.",
        state,
        draft=state["itinerary"],
    )
    return {"messages": [response], "llm_calls": state.get("llm_calls", 0) + 1}


# =====================================================================
# 5. GRAPH = connects the agents in order
# =====================================================================
def build_graph(checkpointer):
    """Nodes = agents, edges = arrows between them.
    The checkpointer saves progress to Postgres. frontend.py can reuse this function."""
    graph = StateGraph(TravelState)

    graph.add_node("flight_agent", flight_agent)
    graph.add_node("hotel_agent", hotel_agent)
    graph.add_node("weather_agent", weather_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("final_agent", final_agent)

    # Runs one after another: flight -> hotel -> weather -> itinerary -> final
    graph.add_edge(START, "flight_agent")
    graph.add_edge("flight_agent", "hotel_agent")
    graph.add_edge("hotel_agent", "weather_agent")
    graph.add_edge("weather_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_agent")
    graph.add_edge("final_agent", END)

    return graph.compile(checkpointer=checkpointer)


# =====================================================================
# 6. USER INPUT (terminal)
# =====================================================================
def ask_text(question):
    """Keep asking until the user types something."""
    while True:
        answer = input(question).strip()
        if answer:
            return answer
        print("  Please type something.")


def ask_number(question):
    """Keep asking until the user types a positive number."""
    while True:
        answer = input(question).strip().replace(",", "")
        if answer.isdigit() and int(answer) > 0:
            return int(answer)
        print("  Please type a number, like 4.")


def collect_trip_details():
    """Ask the user for the trip details and return the starting state for the graph."""
    origin = ask_text("Departure city: ")
    destination = ask_text("Destination: ")

    while True:  # keep asking until the dates are valid and in the future
        dates = ask_text("Travel dates (e.g. 20-24 Jan 2027): ")
        departure_date, return_date = parse_travel_dates(dates)
        if not (departure_date and return_date):
            print("  Invalid dates. Please use 20-24 Jan 2027.")
        elif date.fromisoformat(departure_date) < date.today():
            print("  Dates must be in the future (flight search needs future dates).")
        else:
            break

    days = ask_number("Number of days: ")
    travelers = ask_number("Number of travelers: ")
    budget = ask_number("TOTAL budget for everyone, in INR: ")
    notes = input("Any preferences? (optional, press Enter to skip): ").strip()

    user_query = (
        f"Trip from {origin} to {destination}. Dates: {dates}. Duration: {days} days. "
        f"Travelers: {travelers}. TOTAL budget for all travelers combined: INR {budget} "
        f"(about INR {budget // travelers} per person). Preferences: {notes or 'none'}."
    )

    return {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "origin": origin,
        "destination": destination,
        "departure_date": departure_date,
        "return_date": return_date,
        "travelers": travelers,
        "flight_results": "", "hotel_results": "", "weather_results": "",
        "itinerary": "", "llm_calls": 0,
    }


# =====================================================================
# 7. MAIN (terminal version)
# =====================================================================
async def main():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in your .env file")

    try:
        initial_state = collect_trip_details()
        config = {"configurable": {"thread_id": f"run_{uuid.uuid4().hex[:8]}"}}  # unique id per run

        # "async with" opens the database and ALWAYS closes it at the end
        # (this replaces the old conn + conn.close())
        async with AsyncPostgresSaver.from_conn_string(database_url) as checkpointer:
            await checkpointer.setup()  # creates the checkpoint tables if missing
            app = build_graph(checkpointer)

            print("\nPlanning your trip, please wait...\n")
            result = await app.ainvoke(initial_state, config=config)

        print("FINAL RESPONSE:\n")
        print(result["messages"][-1].content)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as error:
        traceback.print_exc()
        print(f"\nSomething went wrong: {type(error).__name__}: {error}")


if __name__ == "__main__":
    asyncio.run(main())