"""
hotel_tool.py  -  hotel search using the Tavily API (plain API call, no MCP).

.env key needed: TAVILY_API_KEY
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv(override=True)


def search_hotels(query):
    """Search the web for hotels. Example query: 'Best budget hotels in Goa'.
    Returns short, easy-to-read text for the LLM."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is missing in the .env file")

    # Send the question to Tavily's search API
    response = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": 5, "search_depth": "basic"},
        timeout=30,
    )
    response.raise_for_status()  # stops with a clear error if the key is wrong

    # Turn the results into short text: title, link, and the first 300 characters
    lines = []
    for item in response.json().get("results", []):
        lines.append(f"- {item.get('title')}\n  {item.get('url')}\n  {str(item.get('content', ''))[:300]}")

    return "\n".join(lines) or "No hotel results found."