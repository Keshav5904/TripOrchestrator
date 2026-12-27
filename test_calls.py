import asyncio
from mcp_client import client

async def test(server, name, args):
    try:
        tools = await client.get_tools(server_name=server)
        tool = next(t for t in tools if t.name == name)
        result = await tool.ainvoke(args)
        print(f"\n--- {server} ---\n{str(result)[:500]}")
    except Exception as error:
        print(f"\n--- {server} FAILED: {type(error).__name__} ---")

async def main():
    await test("weather", "get_forecast", {"city": "Goa"})
    await test("tavily", "tavily_search", {"query": "best hotels in Goa"})
    await test("serpapi", "search", {"params": {
        "engine": "google_flights", "departure_id": "DEL", "arrival_id": "GOI",
        "outbound_date": "2027-01-15", "type": "2", "currency": "INR"},
        "mode": "compact"})

asyncio.run(main())