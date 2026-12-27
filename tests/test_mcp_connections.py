"""
test_mcp_connections.py  -  a quick health check for the 3 MCP servers.

Run this BEFORE main.py to see which tool works and which does not.
Run it from the project root folder:

    python tests/test_mcp_connections.py

It replaces the old AviationStack test file.
"""

import sys
import asyncio
from pathlib import Path
from datetime import date, timedelta

# Make "import mcp_client" work even though this file is inside the tests/ folder
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_client import search_hotels, search_flights, get_weather


async def check(name, coroutine):
    """Run one test, print PASS or FAIL, and show the first 300 characters of the result."""
    print(f"\n--- {name} ---")
    try:
        result = await coroutine
        print("PASS")
        print(str(result)[:300])
    except Exception as error:
        print("FAIL:", type(error).__name__, error)


async def main():
    # Flight search needs FUTURE dates, so we use "30 days from today"
    depart = (date.today() + timedelta(days=30)).isoformat()
    back = (date.today() + timedelta(days=34)).isoformat()

    await check("Tavily (hotels)", search_hotels("Best budget hotels in Goa"))
    await check("SerpAPI (flights DEL -> GOI)", search_flights("DEL", "GOI", depart, back, 1))
    await check("Weather (forecast for Goa)", get_weather("Goa"))


if __name__ == "__main__":
    asyncio.run(main())