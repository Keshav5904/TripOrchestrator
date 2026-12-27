"""Human-in-the-loop version: the graph pauses after the draft until you approve it."""
import uuid

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

import trip_supervisor as sup
import trip_mcp
import main as v1
from budget_agent import budget_agent

ORDER = sup.ORDER
MAX_CHANGES = 2  # stops endless loops and saves API calls


class HitlState(sup.SupervisorState, total=False):
    run_now: list      # agents still to run in this round
    feedback: str      # the change you asked for
    changes: int       # how many change rounds were used
    approved: bool


def supervisor(state):
    result = sup.supervisor(state)
    return {**result, "run_now": result["selected_agents"]}


def human_review(state: HitlState):
    used = state.get("changes", 0)
    # interrupt() pauses here. The answer arrives when the graph is resumed.
    answer = interrupt({"draft": state["itinerary"], "changes_left": MAX_CHANGES - used})
    if answer["action"] == "approve" or used >= MAX_CHANGES:
        return {"approved": True, "run_now": []}

    feedback = answer["feedback"]
    rerun = {"itinerary_agent"}
    if any(word in feedback.lower() for word in ("hotel", "stay", "room", "resort", "hostel")):
        rerun |= {"hotel_agent", "budget_agent"}
    return {"approved": False, "feedback": feedback, "changes": used + 1,
            "run_now": [a for a in ORDER if a in rerun and a in state["selected_agents"]]}


def next_after(current):
    def route(state):
        start = ORDER.index(current) + 1 if current in ORDER else 0
        following = next((a for a in ORDER[start:] if a in state["run_now"]), None)
        if following:
            return following
        needs_review = "itinerary_agent" in state["selected_agents"] and not state.get("approved")
        return "human_review" if needs_review else "final_agent"
    return route


def hotel_agent(state: HitlState):
    if state.get("feedback"):  # search again with what you asked for
        state = {**state, "destination": f"{state['destination']} ({state['feedback']})"}
    return trip_mcp.hotel_agent(state)


previous_call_llm = v1.call_llm


def call_llm(system_prompt, task, state, draft=None):
    if state.get("feedback"):
        task += "\n\nThe traveller reviewed the draft and asked for this change. Apply it: " + state["feedback"]
    return previous_call_llm(system_prompt, task, state, draft)


v1.call_llm = call_llm


def itinerary_agent(state: HitlState):
    return v1.itinerary_agent(state)


def final_agent(state: HitlState):
    return v1.final_agent(state)


def build_graph(checkpointer):
    graph = StateGraph(HitlState)
    nodes = {"supervisor": supervisor, "flight_agent": trip_mcp.flight_agent, "hotel_agent": hotel_agent,
             "weather_agent": trip_mcp.weather_agent, "budget_agent": budget_agent,
             "itinerary_agent": itinerary_agent, "human_review": human_review, "final_agent": final_agent}
    for name, node in nodes.items():
        graph.add_node(name, node)
    targets = [*ORDER, "human_review", "final_agent"]
    graph.add_edge(START, "supervisor")
    for name in ["supervisor", *ORDER, "human_review"]:
        graph.add_conditional_edges(name, next_after(name), targets)
    graph.add_edge("final_agent", END)
    return graph.compile(checkpointer=checkpointer)


app, conn = build_graph(v1.checkpointer), v1.conn

if __name__ == "__main__":  # terminal version
    config = {"configurable": {"thread_id": f"run_{uuid.uuid4().hex[:8]}"}}
    result = app.invoke(v1.collect_trip_details(), config)
    while "__interrupt__" in result:
        print("\nDRAFT:\n", result["__interrupt__"][0].value["draft"])
        change = input("\nPress Enter to approve, or type a change: ").strip()
        answer = {"action": "change", "feedback": change} if change else {"action": "approve"}
        result = app.invoke(Command(resume=answer), config)
    print("\nFINAL RESPONSE:\n", result["messages"][-1].content)
    conn.close()