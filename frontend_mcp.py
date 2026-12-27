# TripOrchestrator - Streamlit front end.   RUN: streamlit run frontend_mcp.py
# Flow: Plan a Trip streams the 6 agents -> result kept in st.session_state["result"] -> Results only READS it
# -> My Trips reads PostgreSQL. Thread id per trip: "<user>__<date-time>". The User ID is not a login.
import ast, html, json, os, re, time, uuid
from datetime import date, datetime, timedelta

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from brand import show_brand
from prompt_box import prompt_box
from travel_art import show_travel_art

load_dotenv()
st.set_page_config(page_title="TripOrchestrator", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")
BRAND, TAGLINE = "TripOrchestrator", "Your AI Travel Team That Searches, Plans and Delivers."
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # same default as main.py

# The six LangGraph nodes in run order. Names MUST match graph.add_node(...) in trip_budget.py.
AGENTS = [  # (node, name, role, what it does)
    ("supervisor", "Supervisor", "Decides", "Reads your request and picks the agents it needs."),
    ("flight_agent", "Flight Agent", "Flight search", "Searches flight options for your route and dates."),
    ("hotel_agent", "Hotel Agent", "Hotel discovery", "Finds hotel options with Tavily search."),
    ("weather_agent", "Weather Agent", "Destination weather", "Fetches the forecast for your destination."),
    ("budget_agent", "Budget Agent", "Cost check", "Adds up flights, hotel and food, then compares with your budget."),
    ("itinerary_agent", "Itinerary Agent", "Draft planner", "Writes the first day-by-day itinerary."),
    ("human_review", "Your Approval", "Human check", "Pauses so you can approve the draft or ask for changes."),
    ("final_agent", "Final Agent", "Reviewer", "Reviews the draft, fixes budget maths, writes the final plan."),
]
NODE_ORDER = [a[0] for a in AGENTS]
STATE_KEY = {"supervisor": "supervisor_reasoning", "flight_agent": "flight_results", "hotel_agent": "hotel_results",
             "weather_agent": "weather_results", "budget_agent": "budget_analysis",
             "itinerary_agent": "itinerary"}
PLACEHOLDER_MSGS = {"Flight results fetched", "Hotel information fetched", "Weather information fetched"}
UNAVAILABLE = ("Flight data unavailable", "Hotel data unavailable", "Weather data unavailable")  # written by the agents
FEATURES = [
    ("Intelligent trip planning", "Turns cities, dates, group size and budget into one request for the agents."),
    ("Flight search", "The Flight Agent looks up flight options for your route and dates."),
    ("Hotel discovery", "The Hotel Agent searches the web for stay options that suit a budget trip."),
    ("Weather insights", "The Weather Agent fetches a forecast. It may not cover your exact dates."),
    ("Itinerary generation", "Morning, afternoon and evening plans for every day."),
    ("Budget checking", "The Budget Agent adds up the costs and compares them with your budget."),
    ("Trip history", "Every plan is saved in PostgreSQL under your User ID."),
]

# DARK THEME (CSS). "!important" is needed to win over Streamlit's own colours.
st.markdown("<style>" + (Path(__file__).parent / "theme.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

def esc(value):
    return html.escape(str(value), quote=True)
def redact(text):
    text = re.sub(r"(\w+://)[^:@/\s]+:[^@/\s]+@", r"\1***:***@", str(text))
    return re.sub(r"(?i)(api[_-]?key|token|password)(\s*[=:]\s*)[\"']?[^&\s\"',]+", r"\1\2[hidden]", text)

def init_state():
    for key, value in {"nav_page": "Home", "user_id": "user_keshav", "result": None}.items():
        st.session_state.setdefault(key, value)

def current_user():
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(st.session_state.get("user_id", "")).strip()) or "guest"
def go(page):  # button callback: open another page
    st.session_state["nav_page"] = page

def when(iso):
    try:
        return datetime.fromisoformat(str(iso)).astimezone().strftime("%d %b %Y, %H:%M")
    except Exception:
        return "unknown time"

def head(title, sub="", big=True):
    tag, cls = ("h1", "head") if big else ("h3", "sect")
    st.markdown(f'<div class="{cls}"><{tag}>{esc(title)}</{tag}>{f"<p>{esc(sub)}</p>" if sub else ""}</div>', unsafe_allow_html=True)

def show_raw(text):
    st.code(redact(text) or "No output.", language=None)

def show_error(error):
    st.error(error[1])
    with st.expander("Technical details (for debugging)"):
        st.code(error[0], language=None)

def friendly_error(exc):
    detail = redact(f"{type(exc).__name__}: {exc}")
    for words, advice in ((("429", "rate limit"), "Groq rate limit reached. Wait a minute and try again."),
                          (("api_key", "401", "authentication"), "An API key is missing or invalid. Check your .env file."),
                          (("psycopg", "connection"), "Database connection failed. Is PostgreSQL running?")):
        if any(w in detail.lower() for w in words):
            return detail, advice
    return detail, "Something went wrong while planning. Open the technical details to see what the backend reported."

@st.cache_resource(show_spinner="Starting the backend...")
def load_backend():
    try:
        import trip_hitl as backend
        return backend, None
    except Exception as exc:
        return None, redact(f"{type(exc).__name__}: {exc}")

BACKEND, BACKEND_ERROR = load_backend()
APP = BACKEND.app if BACKEND is not None else None  # the compiled LangGraph graph

def backend_down():
    if APP is not None:
        return False
    st.error("The backend could not start. Check your .env file (API keys, DATABASE_URL) and that PostgreSQL is running.")
    with st.expander("Technical details (for debugging)"):
        st.code(BACKEND_ERROR or "Unknown error", language=None)
    return True
from plan_parser import (budget_status, parse_flights, parse_hotels, parse_plan,
                         query_facts, strip_marks)

def trip_title(result):
    f = query_facts(result.get("query"))
    return f"{f['origin']} to {f['destination']}" if f["origin"] and f["destination"] else "Travel plan"
def plan_text(result):
    return (result.get("final_plan") or result.get("itinerary") or "").strip()

def pipeline_html(statuses=None, timings=None):
    boxes = []
    for i, (node, name, role, desc) in enumerate(AGENTS, 1):
        cls = "static" if statuses is None else statuses.get(node, "waiting")
        secs = (timings or {}).get(node)
        stat = f"Step {i} of {len(AGENTS)}" if statuses is None else cls.title() + (f" · {secs:.1f}s" if secs else "")
        boxes.append(f'<div class="pnode {cls}"><div class="pnum">{i:02d}</div><div class="pname">{esc(name)}</div>'
                     f'<div class="prole">{esc(role)}</div><div class="pdesc">{esc(desc)}</div>'
                     f'<div class="pstat"><span class="sdot"></span>{esc(stat)}</div></div>')
    return f'<div class="pipe">{"".join(boxes)}</div>'

def show_section(title, lines, cost=False):
    if not lines:
        return
    rows = []
    for line in lines:
        text = strip_marks(line) if cost else line
        m = re.match(r"^(.+?)\s*(?::|\s[-–—]\s)\s*(.+)$", text) if cost else None
        if m:
            strong = " strong" if m.group(1).strip().lower() in ("total", "result") else ""
            rows.append(f'<div class="crow{strong}"><span>{esc(m.group(1))}</span><b>{esc(m.group(2))}</b></div>')
        else:
            b = re.match(r"^[-•*]\s+(.*)$", line)
            rows.append(f'<div class="line b">{esc(b.group(1))}</div>' if b else f'<div class="line">{esc(text)}</div>')
    st.markdown(f'<div class="sec"><h4>{esc(title)}</h4>{"".join(rows)}</div>', unsafe_allow_html=True)

def show_day(day):
    slots = "".join(f'<div class="slot{" total" if label.lower() in ("day total", "total") else ""}">'
                    f'<span class="slabel">{esc(label)}</span><span class="stext">{esc(text)}</span></div>'
                    for label, text in day["slots"])
    st.markdown(f'<div class="daycard"><div><span class="daynum">Day {day["n"]}</span><b>{esc(day["title"])}</b></div>{slots}</div>',
                unsafe_allow_html=True)

def show_flight(f):
    st.markdown(f'<div class="fcard"><b>{esc(f["airline"])} {esc(f["number"])}</b><div class="froute">'
                f'<div><b>{esc(f["dep"] or "Time not given")}</b><span>{esc(f["from"])}</span></div>'
                f'<div><b>{esc(f["arr"] or "Time not given")}</b><span>{esc(f["to"])}</span></div></div>'
                f'<div class="finfo">{esc(f["info"])}</div></div>', unsafe_allow_html=True)

def show_hotel(h):
    link = (f'<a href="{esc(h["url"])}" target="_blank" rel="noopener noreferrer">Open source page</a>'
            if h["url"].startswith(("http://", "https://")) else "")
    st.markdown(f'<div class="fcard"><b>{esc(h["name"])}</b><div class="finfo">{esc(h["text"])}</div>{link}</div>', unsafe_allow_html=True)

def show_overview(result, plan, key):
    f = query_facts(result.get("query"))
    items = [("From", f["origin"]), ("To", f["destination"]), ("Dates", f["dates"]), ("Duration", f["duration"]),
             ("Travelers", f["travelers"]), ("Total budget", f"INR {f['budget']}" if f["budget"] else "")]
    head(plan["title"] or trip_title(result), big=False)
    st.markdown('<div class="stats">' + "".join(f'<div class="stat"><span>{l}</span><b>{esc(v or "n/a")}</b></div>'
                                                for l, v in items) + '</div>', unsafe_allow_html=True)
    kind, text = budget_status(plan["sections"].get("COST"))
    if kind:
        {"ok": st.success, "over": st.warning, "info": st.info}[kind](
            {"ok": "Within budget. ", "over": "Over budget. ", "info": "Budget check: "}[kind] + text)
    show_section("Trip summary", plan["sections"].get("SUMMARY"))
    slug = re.sub(r"[^a-z0-9]+", "_", trip_title(result).lower()).strip("_") or "travel_plan"
    st.download_button("Download plan (Markdown)", f"# {BRAND} - {trip_title(result)}\n\n{plan_text(result)}\n",
                       file_name=f"{slug}.md", mime="text/markdown", key=key)

def show_days_and_costs(plan):
    for day in plan["days"]:
        show_day(day)
    show_section("Cost summary", plan["sections"].get("COST"), cost=True)
    show_section("How to save money", plan["sections"].get("SAVE"))
    show_section("Quick tips", plan["sections"].get("TIPS"))

def render_final_plan(result):
    if not plan_text(result):
        st.warning("No plan text was generated. Open the technical details above for errors.")
        return
    plan = parse_plan(plan_text(result))
    show_overview(result, plan, "dl_plan")
    if not any(k != "OTHER" for k in plan["sections"]):  # the model ignored the layout: show the text as it is
        st.markdown(plan_text(result).replace("\n", "  \n"))
        return
    show_section("Flights", plan["sections"].get("FLIGHTS"))
    show_section("Hotels", plan["sections"].get("HOTELS"))
    show_days_and_costs(plan)

def build_query(r):
    days = (r["return_date"] - r["depart_date"]).days + 1
    prefs = list(r["interests"]) + ([f"special requirements: {r['special']}"] if r["special"] else [])
    return (f"Trip from {r['origin']} to {r['destination']}. "
            f"Dates: {r['depart_date']:%d %b %Y} to {r['return_date']:%d %b %Y}. Duration: {days} days. "
            f"Travelers: {r['travelers']}. TOTAL budget for all travelers combined: INR {r['budget']:,} "
            f"(about INR {r['budget'] // r['travelers']:,} per person). Preferences: {', '.join(prefs) or 'none'}."
            f" Original request (the details above take priority): {r.get('prompt') or 'none'}")

def tool_status(text):  # failed when an agent wrote its "data unavailable" message
    return "failed" if str(text or "").startswith(UNAVAILABLE) else "completed"

def run_pipeline(req):
    query = build_query(req)
    thread_id = f"{current_user()}__{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"  # one thread per trip
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=query)], "user_query": query,
              "origin": req["origin"], "destination": req["destination"],
              "departure_date": req["depart_date"].isoformat(), "return_date": req["return_date"].isoformat(),
              "travelers": req["travelers"],
              "flight_results": "", "hotel_results": "", "weather_results": "", "budget_analysis": "",
              "itinerary": "", "llm_calls": 0}
    result = {"thread_id": thread_id, "created_at": datetime.now().isoformat(), "query": query,
              "flight_results": "", "hotel_results": "", "weather_results": "", "budget_analysis": "",
              "itinerary": "", "final_plan": "", "llm_calls": 0, "statuses": {n: "waiting" for n in NODE_ORDER},
              "timings": {}, "errors": {}, "total_seconds": 0, "error": None, "pending": None}
    return stream_graph(inputs, config, result)

def stream_graph(inputs, config, result):  # used for a new trip and to continue after your approval
    statuses, timings, errors = result["statuses"], result["timings"], result["errors"]
    result["pending"], result["error"] = None, None
    box = st.empty()  # one placeholder that we redraw after every agent

    def paint():
        box.markdown(pipeline_html(statuses, timings), unsafe_allow_html=True)

    resuming = isinstance(inputs, Command)
    statuses["human_review" if resuming else NODE_ORDER[0]] = "running"
    paint()
    t_start = t_step = time.perf_counter()
    try:
        for chunk in APP.stream(inputs, config=config, stream_mode="updates"):
            if "__interrupt__" in chunk:  # the graph paused for your approval
                result["pending"] = chunk["__interrupt__"][0].value
                statuses["human_review"] = "waiting"
                paint()
                continue
            for node, update in chunk.items():
                if node not in statuses:
                    continue
                update = update or {}
                now = time.perf_counter()
                timings[node], t_step = now - t_step, now
                statuses[node] = "completed"
                if node == "final_agent":  # the final plan is the last message
                    msgs = update.get("messages") or []
                    result["final_plan"] = getattr(msgs[-1], "content", "") if msgs else ""
                elif node in STATE_KEY:
                    key = STATE_KEY[node]
                    result[key] = update.get(key, "")
                    statuses[node] = tool_status(result[key])
                    errors.pop(node, None)
                    if statuses[node] == "failed":
                        errors[node] = result[key]
                if node == "supervisor":  # mark the agents it did not pick
                    picked = update["selected_agents"]
                    for name in NODE_ORDER[1:-2]:
                        if name not in picked:
                            statuses[name] = "skipped"
                    if "itinerary_agent" not in picked:
                        statuses["human_review"] = "skipped"
                if node == "human_review" and not update.get("approved"):  # run some agents again
                    for name in [*update["run_now"], "human_review"]:
                        statuses[name] = "waiting"
                result["llm_calls"] = update.get("llm_calls", result["llm_calls"])
                later = NODE_ORDER[NODE_ORDER.index(node) + 1:] if node != "human_review" else NODE_ORDER
                nxt = next((n for n in later if statuses[n] == "waiting"), None)
                if nxt:
                    statuses[nxt] = "running"
                paint()
    except Exception as exc:  # LLM / API / database error: mark the running agent as failed
        result["error"] = friendly_error(exc)
        for node, status in statuses.items():
            if status == "running":
                statuses[node], errors[node] = "failed", result["error"][0]
        paint()
    result["total_seconds"] += time.perf_counter() - t_start
    st.session_state["result"] = result  # other pages read this without calling anything again
    st.session_state.pop("trips_cache", None)  # make My Trips re-read PostgreSQL
    return result

def approval_box(result):
    pending = result["pending"]
    head("Your approval is needed", "Read the draft, then approve it or ask for a change.", big=False)
    st.markdown(clean_draft(pending["draft"]))
    left = pending["changes_left"]
    change = st.text_input("What should change?", placeholder="For example: cheaper hotels, or more beaches",
                           key=f"fb_{result['thread_id']}_{left}", disabled=left < 1)
    a, b = st.columns(2)
    approve = a.button("Approve", type="primary")
    redo = b.button(f"Request changes ({left} left)", disabled=left < 1)
    if redo and not change.strip():
        st.warning("Type the change you want first.")
    if approve or (redo and change.strip()):
        answer = {"action": "approve"} if approve else {"action": "change", "feedback": change.strip()}
        config = {"configurable": {"thread_id": result["thread_id"]}}
        with st.spinner("Continuing your plan..."):
            stream_graph(Command(resume=answer), config, result)
        st.rerun()

def clean_draft(text):
    return str(text).replace("$", "\\$").replace("\n", "  \n")

def result_from_state(thread_id, ts, vals):
    msgs = vals.get("messages") or []
    last = str(getattr(msgs[-1], "content", "")) if msgs else ""
    itinerary = vals.get("itinerary") or ""
    done = vals.get("llm_calls") and last not in (itinerary, vals.get("user_query"))
    final = last if (last and done and last not in PLACEHOLDER_MSGS) else ""
    texts = {"supervisor": vals.get("supervisor_reasoning"), "flight_agent": vals.get("flight_results"), "hotel_agent": vals.get("hotel_results"),
             "weather_agent": vals.get("weather_results"), "budget_agent": vals.get("budget_analysis"),
             "itinerary_agent": itinerary, "final_agent": final}
    statuses = {n: (tool_status(v) if v else "waiting") for n, v in texts.items()}
    return {"supervisor_reasoning": vals.get("supervisor_reasoning", ""), "thread_id": thread_id, "created_at": ts or "", "query": vals.get("user_query", ""),
            "flight_results": vals.get("flight_results", ""), "hotel_results": vals.get("hotel_results", ""),
            "weather_results": vals.get("weather_results", ""), "budget_analysis": vals.get("budget_analysis", ""),
            "itinerary": itinerary, "final_plan": final,
            "llm_calls": vals.get("llm_calls", 0), "statuses": statuses, "timings": {},
            "errors": {n: v for n, v in texts.items() if v and statuses[n] == "failed"}, "total_seconds": None, "error": None}

def fetch_trips(uid):
    checkpointer = getattr(APP, "checkpointer", None)
    if checkpointer is None:
        raise RuntimeError("The graph was compiled without a checkpointer.")
    trips = {}
    for tup in checkpointer.list(None, limit=400):  # newest checkpoint first
        tid = tup.config["configurable"]["thread_id"]
        if tid != uid and not tid.startswith(uid + "__"):
            continue  # belongs to another user
        if tid not in trips:  # the newest checkpoint of a trip is its final state
            trips[tid] = result_from_state(tid, tup.checkpoint.get("ts"), tup.checkpoint.get("channel_values") or {})
    return list(trips.values())

def get_trips(force=False):
    uid, cache = current_user(), st.session_state.get("trips_cache")
    if force or not cache or cache["uid"] != uid:
        try:
            trips, err = (fetch_trips(uid), None) if APP is not None else ([], "The backend is not running.")
        except Exception as exc:
            trips, err = [], redact(f"{type(exc).__name__}: {exc}")
        cache = st.session_state["trips_cache"] = {"uid": uid, "trips": trips, "error": err}
    return cache["trips"], cache["error"]
def backend_limit():
    return getattr(BACKEND, "MAX_CHANGES", 2)

def cb_open_trip(thread_id):
    for trip in get_trips()[0]:
        if trip["thread_id"] == thread_id:
            paused = APP.get_state({"configurable": {"thread_id": thread_id}})
            if paused.next == ("human_review",):  # saved while waiting: you can still approve it
                left = backend_limit() - paused.values.get("changes", 0)
                trip["pending"] = {"draft": paused.values.get("itinerary", ""), "changes_left": left}
                trip["statuses"]["human_review"] = "waiting"
                trip["total_seconds"] = 0
            st.session_state["result"] = trip
            break
    st.session_state["nav_page"] = "Plan a Trip"

def page_home():
    st.markdown('<div class="hero"><span class="pill">Multi-agent AI travel planner</span><h1>Your next adventure starts here.</h1>'
                '<p>A supervisor picks the right agents to search flights and hotels, check the weather and budget, draft a day-by-day itinerary '
                'and review it, so you get one plan that adds up.</p></div>', unsafe_allow_html=True)
    backend_down()
    st.button("Plan a new trip", type="primary", on_click=go, args=("Plan a Trip",))
    head("Meet your AI agent team", "The agents run one after another and share one LangGraph state, saved to PostgreSQL.", big=False)
    st.markdown(pipeline_html(), unsafe_allow_html=True)
    head("What it does", big=False)
    st.markdown('<div class="grid">' + "".join(f'<div class="card"><b>{t}</b><p>{d}</p></div>' for t, d in FEATURES) + '</div>', unsafe_allow_html=True)

def page_plan():
    head("Plan a trip", "Tell the agents where you are going. They search, plan and check the budget for you.")
    if backend_down():
        return
    show_travel_art()
    ss = st.session_state
    req = prompt_box()  # typed request, already checked and confirmed
    if req:  # run the agents
        head("Agent pipeline", "Live status, straight from LangGraph.", big=False)
        with st.spinner("The agents are working. This usually takes under a minute."):
            result = run_pipeline(req)
        if result["error"]:
            show_error(result["error"])
        elif not result["pending"]:
            st.success("Your travel plan is ready. Scroll down to read it, or open Results for flight and hotel cards and agent details.")
            st.button("Open full results", key="open_results", type="primary", on_click=go, args=("Results",))
    result = ss["result"]
    if result and not req:  # reopened trip, or coming back to this page
        head("Agent pipeline", big=False)
        st.markdown(pipeline_html(result["statuses"], result["timings"]), unsafe_allow_html=True)
    if result and result.get("pending"):
        if result["error"] and req is None:
            show_error(result["error"])
        approval_box(result)
    elif result and (not result["error"] or plan_text(result)):
        render_final_plan(result)

def data_tab(result, node, key, parser, card, label):
    raw, err = result.get(key, ""), result["errors"].get(node)
    items = parser(raw) if raw and not err else []
    if err:
        st.error(redact(err))
    elif items:
        for item in items:
            card(item)
    elif raw:
        st.info(f"The {label} data is not in a format the cards can read. Raw output:")
        show_raw(raw)
    else:
        st.warning(f"The {label.title()} Agent returned nothing for this trip.")

def page_results():
    head("Results", "Everything the agents found and wrote for your latest trip.")
    result = st.session_state["result"]
    if not result:
        st.markdown('<div class="empty"><b>No results yet</b><p class="muted">Generate a plan and the results will show up here.</p></div>', unsafe_allow_html=True)
        st.button("Plan a trip", key="empty_results", type="primary", on_click=go, args=("Plan a Trip",))
        return
    if result.get("error"):
        show_error(result["error"])
    if result.get("pending"):
        st.info("This trip is waiting for your approval.")
        st.button("Review the draft", on_click=go, args=("Plan a Trip",))
        return
    plan = parse_plan(plan_text(result))
    tab_ov, tab_fh, tab_it, tab_ag = st.tabs(["Overview", "Flights and hotels", "Itinerary and costs", "AI agents"])

    with tab_ov:
        render_final_plan(result)
    with tab_fh:
        head("Flights", big=False)
        data_tab(result, "flight_agent", "flight_results", parse_flights, show_flight, "flight")
        show_section("Flights in your final plan", plan["sections"].get("FLIGHTS"))
        head("Hotels", big=False)
        show_section("Recommended in your final plan", plan["sections"].get("HOTELS"))
        data_tab(result, "hotel_agent", "hotel_results", parse_hotels, show_hotel, "hotel")
        with st.expander("Destination weather (forecast may not cover your dates)"):
            show_raw(result.get("weather_results", "")) if not result["errors"].get("weather_agent") else st.error(redact(result["errors"]["weather_agent"]))
    with tab_it:
        show_days_and_costs(plan)
        if not plan["days"]:
            st.warning("No day-by-day section was found in the plan.")
    with tab_ag:
        st.markdown(pipeline_html(result["statuses"], result["timings"]), unsafe_allow_html=True)
        total = result.get("total_seconds")
        m1, m2, m3 = st.columns(3)
        m1.metric("LLM calls", result["llm_calls"])
        m2.metric("Total time", f"{total:.1f} s" if total else "n/a")
        m3.metric("Model", MODEL_NAME)
        st.caption("LLM calls counts the Itinerary and Final agents, as main.py counts them. Thread id (this trip's key in PostgreSQL):")
        st.code(result["thread_id"], language=None)
        outputs = {n: result.get(k, "") for n, k in {**STATE_KEY, "human_review": "feedback", "final_agent": "final_plan"}.items()}
        for node, name, role, desc in AGENTS:
            with st.expander(f"{name} - {role}"):
                st.caption(desc)
                if result["errors"].get(node):
                    st.error(redact(result["errors"][node]))
                show_raw(outputs[node])

def page_my_trips():
    head("My trips", f"Plans saved under User ID '{current_user()}'. Change the ID in the sidebar to see another history.")
    top_left, top_right = st.columns([5, 1])
    trips, err = get_trips(force=top_right.button("Refresh"))
    top_left.caption(f"{len(trips)} saved trip(s)")
    if err:
        st.warning("Could not read the database. Check that PostgreSQL is running.")
        with st.expander("Technical details (for debugging)"):
            st.code(err, language=None)
    elif not trips:
        st.markdown('<div class="empty"><b>No trips saved yet</b><p class="muted">Plan your first trip and it will be saved here under this User ID.</p></div>', unsafe_allow_html=True)
        st.button("Plan a trip", key="empty_trips", type="primary", on_click=go, args=("Plan a Trip",))
    for trip in trips:
        f, has_plan = query_facts(trip["query"]), bool(plan_text(trip))
        status = '<span class="chip ok">Plan available</span>' if trip["final_plan"] else '<span class="chip off">No final plan</span>'
        chips = "".join(f'<span class="chip">{esc(c)}</span>' for c in (
            f["dates"] or "Dates n/a", f"{f['travelers'] or 'n/a'} traveler(s)", f"INR {f['budget'] or 'n/a'}", f"Saved {when(trip['created_at'])}"))
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.markdown(f'<b style="font-size:1.1rem">{esc(trip_title(trip))}</b><br>{chips}{status}', unsafe_allow_html=True)
            right.button("Reopen trip", key=f"trip_{trip['thread_id']}", on_click=cb_open_trip,
                         args=(trip["thread_id"],), disabled=not has_plan)

PAGES = {"Home": page_home, "Plan a Trip": page_plan, "Results": page_results, "My Trips": page_my_trips}

def sidebar():
    with st.sidebar:
        show_brand(TAGLINE)
        ok = APP is not None
        st.markdown(f'<div style="font-weight:600;margin-bottom:1rem"><span class="dot" style="background:{"#22C58B" if ok else "#F06B75"}"></span>'
                    f'{"Backend connected" if ok else "Backend not running"}</div>', unsafe_allow_html=True)
        st.radio("Pages", list(PAGES), key="nav_page", label_visibility="collapsed")
        st.divider()
        st.text_input("User ID", key="user_id", help="Your trips are stored in PostgreSQL under this ID. It is not a password.")
        st.caption(f"Model: {MODEL_NAME}")
        st.caption("Local portfolio project")

init_state()
sidebar()
PAGES[st.session_state["nav_page"]]()  # draw the selected page