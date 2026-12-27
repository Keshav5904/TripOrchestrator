"""
test_weather_server.py  -  checks that our weather MCP server works.

Run from the project root folder:

    python tests/test_weather_server.py

What happens: mcp_client.py starts servers/weather_server.py,
then we call both weather tools and print the results.
"""

import sys
import asyncio
from pathlib import Path

# Make "import mcp_client" work even though this file is inside the tests/ folder
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_client import get_weather, get_current_weather


async def main():
    city = "Goa"

    print(f"--- Current weather in {city} ---")
    print(await get_current_weather(city))

    print(f"\n--- Forecast for {city} ---")
    print(await get_weather(city))


if __name__ == "__main__":
    asyncio.run(main())