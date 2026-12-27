import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

WEATHER_SERVER = Path(__file__).parent / "servers" / "weather_server.py"

client = MultiServerMCPClient({
    "weather": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(WEATHER_SERVER)],
    },
    "tavily": {
        "transport": "streamable_http",
        "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={os.getenv('TAVILY_API_KEY')}",
    },
    "serpapi": {
        "transport": "streamable_http",
        "url": "https://mcp.serpapi.com/mcp",
        "headers": {"Authorization": f"Bearer {os.getenv('SERPAPI_API_KEY')}"},
    },
})


async def main():
    print("Checking servers...")
    for server in ["weather", "tavily", "serpapi"]:
        try:
            tools = await client.get_tools(server_name=server)
            print(f"{server}: OK ->", [tool.name for tool in tools])
        except Exception as error:
            print(f"{server}: FAILED ({type(error).__name__})")


if __name__ == "__main__":
    asyncio.run(main())