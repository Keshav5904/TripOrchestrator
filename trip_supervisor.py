"""Supervisor version: the supervisor picks the agents, and only those run.
supervisor -> (flight, hotel, weather, budget, itinerary as needed) -> final"""
import json
import re

from langgraph.graph import StateGraph, START, END

import trip_budget            # budget agent (it also loads the MCP agents)
import trip_mcp
import main as v1
from budget_agent import budget_agent

ORDER = ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"]


class SupervisorState(trip_budget.BudgetState, total=False):
    selected_agents: list
    supervisor_reasoning: str


def supervisor(state):
    prompt = (
        "You are the supervisor of a travel planner. Choose the agents this request needs, from: "
        f"{', '.join(ORDER)}. A general trip planning request needs ALL of them. Leave some out only if "
        'the user clearly asks for less, such as "only hotels". Reply with ONLY JSON: '
        '{"selected_agents": [], "reasoning": "one short line"}\n\nRequest: ' + state["user_query"])
    try:
        reply = v1.llm.invoke(prompt).content
        choice = json.loads(re.search(r"\{.*\}", reply, re.S).group())
        picked = [a for a in ORDER if a in choice["selected_agents"]]
        reason = str(choice.get("reasoning", ""))
    except Exception:
        picked, reason = [], ""
    if not picked:  # if unsure, run everything
        picked, reason = list(ORDER), "Running all agents."
    if "budget_agent" in picked:  # the budget needs flight and hotel prices
        picked = [a for a in ORDER if a in picked or a in ("flight_agent", "hotel_agent")]
    print("[supervisor]", picked, "-", reason)
    return {"selected_agents": picked,
            "supervisor_reasoning": f"Selected: {', '.join(picked)}\n{reason}",
            "llm_calls": state.get("llm_calls", 0) + 1}


def next_after(current):
    """Route to the next selected agent, or to the final agent."""
    def route(state):
        start = ORDER.index(current) + 1 if current in ORDER else 0
        return next((a for a in ORDER[start:] if a in state["selected_agents"]), "final_agent")
    return route


budget_call_llm = v1.call_llm  # the version that adds the budget numbers


def call_llm(system_prompt, task, state, draft=None):
    picked = state.get("selected_agents", ORDER)
    if len(picked) == len(ORDER):
        return budget_call_llm(system_prompt, task, state, draft)
    task += ("\n\nThe user asked only for these parts: " + ", ".join(picked) + ". This overrides the layout: "
             "write only the sections for those parts, with no other sections.")
    use = budget_call_llm if "budget_agent" in picked else trip_budget.original_call_llm
    return use(system_prompt, task, state, draft)


v1.call_llm = call_llm


def itinerary_agent(state: SupervisorState):
    return v1.itinerary_agent(state)


def final_agent(state: SupervisorState):
    return v1.final_agent(state)


def build_graph(checkpointer):
    graph = StateGraph(SupervisorState)
    agents = {"flight_agent": trip_mcp.flight_agent, "hotel_agent": trip_mcp.hotel_agent,
              "weather_agent": trip_mcp.weather_agent, "budget_agent": budget_agent,
              "itinerary_agent": itinerary_agent}
    graph.add_node("supervisor", supervisor)
    graph.add_node("final_agent", final_agent)
    graph.add_edge(START, "supervisor")
    for name, agent in agents.items():
        graph.add_node(name, agent)
    for name in ["supervisor", *ORDER]:
        graph.add_conditional_edges(name, next_after(name), [*ORDER, "final_agent"])
    graph.add_edge("final_agent", END)
    return graph.compile(checkpointer=checkpointer)


app, conn = build_graph(v1.checkpointer), v1.conn
v1.app = app

if __name__ == "__main__":
    v1.main()