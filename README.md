# TripOrchestrator: Multi-Agent Travel Planner with LangGraph, MCP, Supervisor, Guardrails and HITL

TripOrchestrator is a travel planning assistant built as a team of AI agents. You describe your trip in plain English, a supervisor picks the agents needed, and you approve the draft before the final plan is written.

![Workflow](workflow.svg)

## Key ideas

- Multi-agent coordination using LangGraph and MCP
- A supervisor agent that runs only the agents a request needs
- An input guardrail that checks each request
- Human-in-the-loop approval, with change requests
- State and trip history saved in PostgreSQL

## Features

- Streamlit web app with a prompt box and live agent status
- Flight options and fares through the SerpAPI MCP server
- Hotel suggestions through the Tavily MCP server
- Weather forecasts through a custom MCP server
- Budget estimate calculated in Python
- Saved trips and downloadable plans

## Tech stack

Python, LangGraph, MCP, Streamlit, PostgreSQL, Groq, SerpAPI, Tavily, OpenWeather

## Contents

- `frontend_mcp.py`: Streamlit web app
- `trip_hitl.py`: graph with human approval
- `trip_supervisor.py`: supervisor agent
- `trip_budget.py`, `budget_agent.py`: budget agent
- `trip_mcp.py`, `mcp_client.py`: MCP agents and client
- `servers/weather_server.py`: custom weather MCP server
- `prompt_box.py`: prompt box and guardrail
- `main.py`, `tools/`: base agents, prompts and database
- `tests/`: MCP test scripts

## Prerequisites

- Python 3.10 or newer
- PostgreSQL
- API keys for Groq, SerpAPI, Tavily and OpenWeather

## Quick start (Windows)

1. Clone the repository

```powershell
git clone https://github.com/Keshav5904/TripOrchestrator.git
cd TripOrchestrator
```

2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Install dependencies

```powershell
pip install -r requirements.txt
```

4. Add your keys and database URL

```powershell
copy .env.example .env
```

5. Run the app

```powershell
streamlit run frontend_mcp.py
```

The weather MCP server starts automatically, so you don't need to run it separately.

## Try it

- `4 day trip from Delhi to Goa next month for 2 people under 50k`
- `Only hotels in Goa from Delhi, 27 to 30 Dec, 2 people, budget 20000`

## Contributing

Issues and pull requests are welcome.

## Author

Keshav Khanna

