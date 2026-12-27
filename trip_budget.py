"""MCP version + budget agent:  flight -> hotel -> weather -> budget -> itinerary -> final"""
from langgraph.graph import StateGraph, START, END

import trip_mcp  # your MCP agents (it also sets them up inside main.py)
import main as v1
from budget_agent import budget_agent


class BudgetState(v1.TravelState, total=False):
    budget_analysis: str  # the one new field


# Give both LLM agents the Python numbers
original_call_llm = v1.call_llm


def call_llm(system_prompt, task, state, draft=None):
    task += ("\n\nUse exactly these calculated numbers in the COST SUMMARY. They replace your own maths, "
             "and daily costs must not add up to more than the food and travel amount:\n"
             + state.get("budget_analysis", ""))
    task += ("\n\nTiming rules: Day 1 activities must start after the flight's arrival time. "
             "If it lands at night, Day 1 is only airport to hotel. "
             "Each day total must equal the sum of that day's costs, even if it is small.")
    return original_call_llm(system_prompt, task, state, draft)


v1.call_llm = call_llm


def itinerary_agent(state: BudgetState):
    return v1.itinerary_agent(state)


def final_agent(state: BudgetState):
    return v1.final_agent(state)


def build_graph(checkpointer):
    graph = StateGraph(BudgetState)
    steps = [("flight_agent", trip_mcp.flight_agent), ("hotel_agent", trip_mcp.hotel_agent),
             ("weather_agent", trip_mcp.weather_agent), ("budget_agent", budget_agent),
             ("itinerary_agent", itinerary_agent), ("final_agent", final_agent)]
    previous = START
    for name, agent in steps:
        graph.add_node(name, agent)
        graph.add_edge(previous, name)
        previous = name
    graph.add_edge(previous, END)
    return graph.compile(checkpointer=checkpointer)


app, conn = build_graph(v1.checkpointer), v1.conn
v1.app = app  # so v1.main() runs the new graph

if __name__ == "__main__":
    v1.main()