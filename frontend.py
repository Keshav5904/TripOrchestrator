# TripOrchestrator - Streamlit front end.   RUN: streamlit run frontend.py   (main.py must be in the same folder)
# Flow: Plan a Trip streams the 5 agents -> result kept in st.session_state["result"] -> Results only READS it
# -> My Trips reads PostgreSQL. Thread id per trip: "<user>__<date-time>". The User ID is not a login.
import ast, html, json, os, re, time, uuid
from datetime import date, datetime, timedelta

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv()
st.set_page_config(page_title="TripOrchestrator", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")
BRAND, TAGLINE = "TripOrchestrator", "Your AI Travel Team That Searches, Plans and Delivers."
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # same default as main.py

# The five LangGraph nodes in run order. Names MUST match graph.add_node(...) in main.py.
AGENTS = [  # (node, name, role, what it does)
    ("flight_agent", "Flight Agent", "Flight search", "Searches flight options for your route and dates."),
    ("hotel_agent", "Hotel Agent", "Hotel discovery", "Finds hotel options with Tavily search."),
    ("weather_agent", "Weather Agent", "Destination weather", "Fetches the forecast for your destination."),
    ("itinerary_agent", "Itinerary Agent", "Draft planner", "Writes the first day-by-day itinerary."),
    ("final_agent", "Final Agent", "Reviewer", "Reviews the draft, fixes budget maths, writes the final plan."),
]
NODE_ORDER = [a[0] for a in AGENTS]
STATE_KEY = {"flight_agent": "flight_results", "hotel_agent": "hotel_results",
             "weather_agent": "weather_results", "itinerary_agent": "itinerary"}
PLACEHOLDER_MSGS = {"Flight results fetched", "Hotel information fetched", "Weather information fetched"}
UNAVAILABLE = ("Flight data unavailable", "Hotel data unavailable", "Weather data unavailable")  # written by main.py
FEATURES = [
    ("Intelligent trip planning", "Turns cities, dates, group size and budget into one request for the agents."),
    ("Flight search", "The Flight Agent looks up flight options for your route and dates."),
    ("Hotel discovery", "The Hotel Agent searches the web for stay options that suit a budget trip."),
    ("Weather insights", "The Weather Agent fetches a forecast. It may not cover your exact dates."),
    ("Itinerary generation", "Morning, afternoon and evening plans for every day."),
    ("Budget checking", "The Final Agent re-checks the maths against your total budget."),
    ("Trip history", "Every plan is saved in PostgreSQL under your User ID."),
]

# DARK THEME (CSS). "!important" is needed to win over Streamlit's own colours.
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{color-scheme:dark;--bg:#080D16;--bg2:#0C1422;--card:#111C2D;--card2:#15243A;--blue:#3185E8;--blue2:#56B4FF;--text:#F1F5FC;--text2:#B4C2D6;--line:#24354C;--ok:#22C58B;--warn:#F5B942;--err:#F06B75}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background-color:var(--bg)!important;font-family:'Inter',sans-serif!important}
.stApp :is(p,h1,h2,h3,h4,label,li,button,input,textarea){font-family:'Inter',sans-serif!important}
.stApp{background-image:radial-gradient(1000px 500px at 85% -10%,rgba(49,133,232,.2),transparent 60%)!important}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div{background-color:#090F1A!important;border-right:1px solid var(--line)}
[data-testid="stHeader"],[data-testid="stBottom"]{background:transparent!important}[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important}
.block-container{max-width:1150px;padding-top:2rem}hr{border-color:var(--line)!important}
body,body *{color:var(--text)!important}h1,h2,h3,h4{font-weight:700;letter-spacing:-.01em}[data-testid="stCaptionContainer"] *{color:var(--text2)!important}body a,body a *{color:var(--blue2)!important}
input::placeholder,textarea::placeholder{color:#8FA1BA!important;-webkit-text-fill-color:#8FA1BA!important;opacity:1!important}input,textarea{-webkit-text-fill-color:var(--text)!important}
/* form fields */
.stApp :is([data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-testid="stDateInputField"],[data-testid="stTextAreaRootElement"],[data-testid="stMultiSelect"] div[role="group"],[data-testid="stSelectbox"] div[role="combobox"],[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-baseweb="select"]>div){background-color:#0D1929!important;border:1px solid var(--line)!important;border-radius:10px!important}
/* browser autofill / typing state: keep the box dark and the text light */
.stApp input:-webkit-autofill,.stApp input:-webkit-autofill:hover,.stApp input:-webkit-autofill:focus,.stApp textarea:-webkit-autofill{-webkit-box-shadow:0 0 0 1000px #0D1929 inset!important;box-shadow:0 0 0 1000px #0D1929 inset!important;-webkit-text-fill-color:#F1F5FC!important;caret-color:#F1F5FC!important;transition:background-color 9999s}
.stApp :is([data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="textarea"],[data-testid="stTextInputRootElement"],[data-testid="stTextAreaRootElement"]):focus-within{background-color:#0D1929!important}
.stApp [data-testid="stNumberInputStepDown"],.stApp [data-testid="stNumberInputStepUp"]{background-color:var(--card2)!important}
.stApp [data-testid="stExpander"] :is(details,summary){background:transparent!important}
.stApp input,.stApp textarea{background:transparent!important}.stApp [data-testid="stForm"]{background-color:var(--card)!important;border:1px solid var(--line)!important;border-radius:16px;padding:1.4rem 1.5rem}
[data-testid="stDateInputCalendar"],[role="listbox"],div:has(>[role="listbox"]){background-color:var(--card2)!important}[data-testid="stDateInputCalendar"] [aria-selected="true"] *{background-color:var(--blue)!important;color:#fff!important}
/* buttons */
.stApp :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"])>button{background:var(--card2)!important;border:1px solid var(--line)!important;border-radius:10px;font-weight:600}
.stApp :is(.stButton,.stDownloadButton,[data-testid="stFormSubmitButton"])>button:hover{border-color:var(--blue2)!important}
.stApp button[kind^="primary"],.stApp button[data-testid^="stBaseButton-primary"]{background:linear-gradient(135deg,#3185E8,#1f62b8)!important;border:none!important}.stApp :is(button[kind^="primary"],button[data-testid^="stBaseButton-primary"]) *{color:#fff!important}
/* metrics, expanders, tabs, alerts, code */
.stApp [data-testid="stMetric"],.stApp [data-testid="stExpander"]{background-color:var(--card)!important;border:1px solid var(--line)!important;border-radius:14px;padding:.6rem 1rem}.stApp [data-testid="stExpander"]{padding:0}
.stApp [data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--line)!important;border-radius:14px}.stApp [data-testid="stMetricValue"] *{color:var(--blue2)!important}
.stApp button[role="tab"]{background:transparent!important;font-weight:600}.stApp button[role="tab"] *{color:var(--text2)!important}.stApp button[role="tab"][aria-selected="true"] *{color:var(--blue2)!important}.stApp [data-baseweb="tab-highlight"]{background-color:var(--blue2)!important}
.stApp [data-testid="stAlert"],.stApp [data-testid="stAlertContainer"]{background-color:var(--card2)!important;border-radius:12px}.stApp [data-testid="stAlert"]{border:1px solid var(--line)!important}
.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentError"]){border-color:var(--err)!important}.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]){border-color:var(--warn)!important}.stApp [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]){border-color:var(--ok)!important}
.stApp [data-testid="stCode"],.stApp [data-testid="stCode"] :is(pre,code,span,div){background-color:var(--bg2)!important;white-space:pre-wrap!important;word-break:break-word}.stApp [data-testid="stCode"]{border:1px solid var(--line);border-radius:12px;max-height:420px;overflow:auto}
/* sidebar navigation pills */
.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"]{width:100%;padding:.65rem 1rem;border-radius:10px;border:1px solid transparent;cursor:pointer}
.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child{display:none!important}.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:1.02rem!important;font-weight:600;margin:0}
.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{background-color:var(--card)!important;border-color:var(--line)}
.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked){background:linear-gradient(135deg,#3185E8,#1f62b8)!important}.stApp [data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) *{color:#fff!important}
.brand{display:flex;align-items:center;gap:.8rem;margin-bottom:.4rem}.logo{width:44px;height:44px;border-radius:12px;background:linear-gradient(135deg,#3185E8,#1f62b8);display:flex;align-items:center;justify-content:center;font-size:1.4rem}
.stApp .tag,.stApp .muted{color:var(--text2)!important}.tag{font-size:.9rem;margin:0 0 .9rem}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:.5rem}
/* headers, hero, cards */
.stApp .head h1{font-size:2.05rem;font-weight:800;margin:0 0 .3rem;padding:0}.stApp .head p{margin:0 0 1rem;color:var(--text2)!important;max-width:680px}.stApp .sect h3{margin:1.5rem 0 .2rem}.sect p{margin:0 0 .6rem}
.hero{border-radius:20px;border:1px solid var(--line);padding:3rem 2.4rem;margin-bottom:1.4rem;background:linear-gradient(120deg,rgba(49,133,232,.3),rgba(8,13,22,.92) 60%),url('https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=1400&q=70') center/cover,#0C1422}
.stApp .hero h1{font-size:2.7rem;font-weight:800;line-height:1.15;margin:.7rem 0 .6rem;color:#fff!important}.stApp .hero p{color:#d3dff0!important;font-size:1.1rem;max-width:620px;margin:0;line-height:1.55}
.stApp .pill{background:rgba(49,133,232,.25);border:1px solid rgba(86,180,255,.55);color:var(--blue2)!important;padding:.25rem .9rem;border-radius:20px;font-size:.85rem;font-weight:600}
.grid,.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.9rem;margin-bottom:1rem}.stats{grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
.card,.sec,.fcard,.stat,.daycard{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1.05rem 1.25rem;margin-bottom:.8rem}.card{border-top:2px solid var(--blue);margin:0}.stat{margin:0;padding:.8rem 1rem}
.stApp :is(.card p,.fcard span,.finfo,.stat span,.crow span,.slabel,.chip){color:var(--text2)!important}.card p{margin:.35rem 0 0;font-size:.92rem;line-height:1.5}.stat span{font-size:.82rem;display:block}.stat b{display:block;font-size:1.05rem;overflow-wrap:anywhere}
.sec h4{margin:0 0 .6rem}.line{margin:.3rem 0;line-height:1.6;overflow-wrap:anywhere}.line.b{padding-left:1.1rem;position:relative}.line.b::before{content:"";position:absolute;left:.15rem;top:.66em;width:6px;height:6px;border-radius:50%;background:var(--blue2)}
.crow{display:flex;justify-content:space-between;gap:1rem;padding:.45rem 0;border-bottom:1px solid var(--line)}.crow:last-child{border:none}.stApp .crow.strong :is(span,b){color:var(--blue2)!important;font-weight:700}
.daycard{border-left:3px solid var(--blue)}.stApp .daynum{color:var(--blue2)!important;font-weight:800;margin-right:.8rem}.slot{display:flex;gap:1rem;padding:.4rem 0;border-top:1px solid var(--line)}.slabel{flex:0 0 96px;font-weight:600}.stext{flex:1;overflow-wrap:anywhere}
.slot.total{background:rgba(49,133,232,.1);border-radius:8px;padding:.45rem .6rem}.froute{display:grid;grid-template-columns:1fr 1fr;gap:1rem}.fcard span{display:block;font-size:.9rem}.finfo{font-size:.88rem;margin-top:.6rem}
.chip{display:inline-block;background:var(--bg2);border:1px solid var(--line);border-radius:20px;padding:.15rem .75rem;font-size:.84rem;margin:.35rem .4rem 0 0}.stApp .chip.ok{color:var(--ok)!important;border-color:var(--ok)}.stApp .chip.off{color:var(--warn)!important;border-color:var(--warn)}
.empty{text-align:center;border:1px dashed var(--line);border-radius:16px;padding:2.2rem 1rem;margin:.8rem 0 1rem;background:var(--bg2)}.empty p{margin:.4rem 0 0}/* agent pipeline */
.pipe{display:grid;grid-template-columns:repeat(auto-fit,minmax(172px,1fr));gap:.9rem;margin:.6rem 0 1.2rem}.pnode{position:relative;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1rem}
.pnode:not(:last-child)::after{content:"›";position:absolute;right:-.78rem;top:50%;transform:translateY(-50%);color:#3b5578!important;font-size:1.5rem}
.pnode.running{border-color:var(--blue2);box-shadow:0 0 22px rgba(86,180,255,.25)}.pnode.completed{border-color:rgba(34,197,139,.7)}.pnode.failed{border-color:var(--err)}
.stApp .pnum,.stApp .prole{color:var(--blue2)!important;font-weight:700;font-size:.88rem}.pname{font-weight:700}.stApp .pdesc{color:var(--text2)!important;font-size:.85rem;line-height:1.45;margin:.3rem 0;min-height:3.9em}
.pstat{font-size:.86rem;font-weight:600;margin-top:.5rem}.sdot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#51647f;margin-right:.45rem}
.pnode.running .sdot{background:var(--blue2);animation:pulse 1.4s infinite}.pnode.completed .sdot{background:var(--ok)}.pnode.failed .sdot{background:var(--err)}@keyframes pulse{50%{opacity:.3}}
.stApp .pnode.completed .pstat{color:var(--ok)!important}.stApp .pnode.failed .pstat{color:var(--err)!important}.stApp .pnode.running .pstat{color:var(--blue2)!important}
@media (max-width:900px){.pnode::after{display:none}.froute{grid-template-columns:1fr}.slot{flex-direction:column;gap:.1rem}.hero{padding:2rem 1.4rem}}
</style>""", unsafe_allow_html=True)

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
        import main as backend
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
SECTIONS = {
    "SUMMARY": ("TRIP SUMMARY", "SUMMARY", "TRIP OVERVIEW"), "FLIGHTS": ("FLIGHTS", "FLIGHT OPTIONS"),
    "HOTELS": ("HOTELS", "HOTEL OPTIONS", "ACCOMMODATION"), "COST": ("COST SUMMARY", "BUDGET SUMMARY", "COST BREAKDOWN"),
    "SAVE": ("HOW TO SAVE MONEY", "SAVE MONEY"), "TIPS": ("QUICK TIPS", "TRAVEL TIPS", "TIPS"),
    "DAYS": ("DAY-BY-DAY ITINERARY", "DAILY ITINERARY", "ITINERARY"),
}
DAY_RE = re.compile(r"^day\s*(\d+)\s*[-–—:.)]*\s*(.*)$", re.I)
SLOT_RE = re.compile(r"^(morning|afternoon|evening|night|food|meals?|transport|day total|total|stay|hotel)\s*(?::|\s[-–—]\s)\s*(.*)$", re.I)

def clean(line):
    return re.sub(r"\*\*|__|`", "", line).strip()
def strip_marks(raw):
    return re.sub(r"^(?:#+\s*|[-•*]\s+)+", "", clean(raw))
def section_of(line):
    key = re.sub(r"[#*`_]", "", line).strip().rstrip(":").strip().upper()
    if key.startswith("TRAVEL ITINERARY"):
        return "TITLE"
    return next((name for name, aliases in SECTIONS.items() if key in aliases), None)

def parse_plan(text):
    """Final Agent text -> {'title', 'sections': {NAME: [lines]}, 'days': [{'n','title','slots'}]}.
    A line like 'DAY 2 - 21 Jan' switches to the DAYS section by itself (main.py has no ITINERARY heading)."""
    plan, current = {"title": "", "sections": {}, "days": []}, "OTHER"
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        name = section_of(raw)
        if name == "TITLE":
            plan["title"] = re.sub(r"^[#*\s]*TRAVEL ITINERARY\s*:?\s*", "", clean(raw), flags=re.I)
        elif name:
            current = name
        else:
            current = "DAYS" if DAY_RE.match(strip_marks(raw)) else current
            plan["sections"].setdefault(current, []).append(clean(raw))
    for raw in plan["sections"].get("DAYS", []):
        line, day = strip_marks(raw), DAY_RE.match(strip_marks(raw))
        if day:
            plan["days"].append({"n": int(day.group(1)), "title": day.group(2).strip(), "slots": []})
        elif plan["days"]:
            slot = SLOT_RE.match(line)
            plan["days"][-1]["slots"].append((slot.group(1).capitalize(), slot.group(2)) if slot else ("Note", line))
    return plan

def budget_status(cost_lines):
    for line in cost_lines or []:
        m = re.match(r"^result\s*(?::|[-–—])\s*(.*)$", strip_marks(line), re.I)
        if m:
            text = m.group(1).strip()
            low = text.lower()
            if re.search(r"\bover\b|exceed|not within|above", low):
                return "over", text
            return ("ok" if ("within" in low or "under" in low) else "info"), text
    return None, ""

def items_of(raw, *keys):
    s = str(raw).replace("...[shortened]", "").strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(s)
        except Exception:
            continue
        if isinstance(obj, dict):
            return [x for k in keys for x in (obj.get(k) or [])]
        return obj if isinstance(obj, list) else []
    return []

def parse_flights(raw):
    """Google Flights (SerpAPI) JSON: best_flights + other_flights -> simple dicts.
    If main.py's clip() cut the text, it cannot be read and the raw text is shown instead."""
    flights = []
    for opt in items_of(raw, "best_flights", "other_flights"):
        legs = [l for l in (opt.get("flights") or []) if isinstance(l, dict)] if isinstance(opt, dict) else []
        if not legs:
            continue
        dep, arr = legs[0].get("departure_airport") or {}, legs[-1].get("arrival_airport") or {}
        price, mins = opt.get("price"), opt.get("total_duration")
        info = ["Non-stop" if len(legs) == 1 else f"{len(legs) - 1} stop(s)",
                f"{mins // 60}h {mins % 60:02d}m" if isinstance(mins, int) else "",
                f"Price: {price} (as given by the data source)" if price else "Price not provided by the data source"]
        flights.append({"airline": legs[0].get("airline") or "Airline not given", "number": legs[0].get("flight_number") or "",
                        "from": f"{dep.get('name') or ''} ({dep.get('id') or '?'})", "to": f"{arr.get('name') or ''} ({arr.get('id') or '?'})",
                        "dep": str(dep.get("time") or ""), "arr": str(arr.get("time") or ""), "info": " · ".join(x for x in info if x)})
    return flights

def parse_hotels(raw):
    return [{"name": r.get("title") or "Search result", "url": str(r.get("url") or ""),
             "text": str(r.get("content") or "")[:300]} for r in items_of(raw, "results")
            if isinstance(r, dict) and (r.get("title") or r.get("content"))]

def query_facts(query):
    def pick(pattern):
        m = re.search(pattern, query or "", re.S)
        return m.group(1).strip() if m else ""
    return {"origin": pick(r"Trip from (.+?) to "), "destination": pick(r" to (.+?)\.\s+Dates"),
            "dates": pick(r"Dates:\s*(.+?)\.\s+Duration"), "duration": pick(r"Duration:\s*(.+?)\.\s+Travelers"),
            "travelers": pick(r"Travelers:\s*(\d+)"), "budget": pick(r"INR\s*([\d,]+)")}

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

def validate_request(r):
    errors = []
    if not r["origin"] or not r["destination"]:
        errors.append("Enter a departure city and a destination.")
    elif r["origin"].lower() == r["destination"].lower():
        errors.append("Departure and destination are the same.")
    if r["return_date"] < r["depart_date"]:
        errors.append("Return date must be on or after the departure date.")
    if r["depart_date"] < date.today():
        errors.append("The departure date is in the past.")
    return errors

def build_query(r):
    days = (r["return_date"] - r["depart_date"]).days + 1
    prefs = list(r["interests"]) + ([f"special requirements: {r['special']}"] if r["special"] else [])
    return (f"Trip from {r['origin']} to {r['destination']}. "
            f"Dates: {r['depart_date']:%d %b %Y} to {r['return_date']:%d %b %Y}. Duration: {days} days. "
            f"Travelers: {r['travelers']}. TOTAL budget for all travelers combined: INR {r['budget']:,} "
            f"(about INR {r['budget'] // r['travelers']:,} per person). Preferences: {', '.join(prefs) or 'none'}.")

def tool_status(text):  # failed when main.py wrote its "data unavailable" message
    return "failed" if str(text or "").startswith(UNAVAILABLE) else "completed"

def run_pipeline(req):
    query = build_query(req)
    thread_id = f"{current_user()}__{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"  # one thread per trip
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=query)], "user_query": query,
              "origin": req["origin"], "destination": req["destination"],
              "departure_date": req["depart_date"].isoformat(), "return_date": req["return_date"].isoformat(),
              "travelers": req["travelers"],
              "flight_results": "", "hotel_results": "", "weather_results": "", "itinerary": "", "llm_calls": 0}
    statuses = {n: "waiting" for n in NODE_ORDER}
    timings, errors = {}, {}
    out = {"flight_results": "", "hotel_results": "", "weather_results": "", "itinerary": "", "final_plan": ""}
    llm_calls, error = 0, None
    box = st.empty()  # one placeholder that we redraw after every agent

    def paint():
        box.markdown(pipeline_html(statuses, timings), unsafe_allow_html=True)

    statuses[NODE_ORDER[0]] = "running"  # the graph is linear, so agent 1 starts at once
    paint()
    t_start = t_step = time.perf_counter()
    try:
        for chunk in APP.stream(inputs, config=config, stream_mode="updates"):
            for node, update in chunk.items():
                if node not in statuses:
                    continue
                update = update or {}
                now = time.perf_counter()
                timings[node], t_step = now - t_step, now
                if node == "final_agent":  # the final plan is the last message
                    msgs = update.get("messages") or []
                    out["final_plan"] = getattr(msgs[-1], "content", "") if msgs else ""
                    statuses[node] = "completed"
                else:
                    out[STATE_KEY[node]] = update.get(STATE_KEY[node], "")
                    statuses[node] = tool_status(out[STATE_KEY[node]])
                    if statuses[node] == "failed":  # main.py continues without data when a tool fails
                        errors[node] = out[STATE_KEY[node]]
                llm_calls = update.get("llm_calls", llm_calls)
                nxt = NODE_ORDER.index(node) + 1
                if nxt < len(NODE_ORDER):
                    statuses[NODE_ORDER[nxt]] = "running"
                paint()
    except Exception as exc:  # LLM / API / database error: mark the running agent as failed
        error = friendly_error(exc)
        for node, status in statuses.items():
            if status == "running":
                statuses[node], errors[node] = "failed", error[0]
        paint()
    result = {"thread_id": thread_id, "created_at": datetime.now().isoformat(), "query": query, **out,
              "llm_calls": llm_calls, "statuses": statuses, "timings": timings, "errors": errors,
              "total_seconds": time.perf_counter() - t_start, "error": error}
    st.session_state["result"] = result  # STEP 5 - other pages read this without calling anything again
    st.session_state.pop("trips_cache", None)  # make My Trips re-read PostgreSQL
    return result

def result_from_state(thread_id, ts, vals):
    msgs = vals.get("messages") or []
    last = str(getattr(msgs[-1], "content", "")) if msgs else ""
    itinerary = vals.get("itinerary") or ""
    final = last if (last and itinerary and last != itinerary and last not in PLACEHOLDER_MSGS) else ""
    texts = {"flight_agent": vals.get("flight_results"), "hotel_agent": vals.get("hotel_results"),
             "weather_agent": vals.get("weather_results"), "itinerary_agent": itinerary, "final_agent": final}
    statuses = {n: (tool_status(v) if v else "waiting") for n, v in texts.items()}
    return {"thread_id": thread_id, "created_at": ts or "", "query": vals.get("user_query", ""),
            "flight_results": vals.get("flight_results", ""), "hotel_results": vals.get("hotel_results", ""),
            "weather_results": vals.get("weather_results", ""), "itinerary": itinerary, "final_plan": final,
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
def cb_open_trip(thread_id):
    for trip in get_trips()[0]:
        if trip["thread_id"] == thread_id:
            st.session_state["result"] = trip
            break
    st.session_state["nav_page"] = "Plan a Trip"

def page_home():
    st.markdown('<div class="hero"><span class="pill">Multi-agent AI travel planner</span><h1>Your next adventure starts here.</h1>'
                '<p>Five AI agents search flights and hotels, check the weather, draft a day-by-day itinerary '
                'and review the budget, so you get one plan that adds up.</p></div>', unsafe_allow_html=True)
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
    ss = st.session_state
    with st.expander("Trip request form", expanded=ss["result"] is None):
        with st.form("plan_form"):
            c1, c2 = st.columns(2)
            origin = c1.text_input("Departure city", placeholder="Delhi")
            dest = c2.text_input("Destination", placeholder="Bali")
            start = date.today() + timedelta(days=30)
            c3, c4, c5, c6 = st.columns(4)
            dep = c3.date_input("Departure date", value=start)
            ret = c4.date_input("Return date", value=start + timedelta(days=4))
            trav = c5.number_input("Travelers", min_value=1, max_value=9, value=2, help="Google Flights supports up to 9 travelers per search.")
            budget = c6.number_input("Total budget for everyone (INR)", min_value=1000, value=50000, step=1000,
                                     help="One budget for all travelers combined, not per person.")
            interests = st.multiselect("Preferences", ["Culture and history", "Food", "Adventure", "Beaches",
                                                       "Nature", "Shopping", "Nightlife", "Relaxation"])
            special = st.text_area("Special requirements", height=70, placeholder="For example: vegetarian food")
            submitted = st.form_submit_button("Generate my travel plan", type="primary")
        st.caption("Plans longer than about 7 days may be cut short by max_tokens in main.py.")

    req = None
    if submitted:  # read the form and check it
        req = {"origin": origin.strip(), "destination": dest.strip(), "depart_date": dep, "return_date": ret,
               "travelers": int(trav), "budget": int(budget), "interests": interests, "special": special.strip()}
        errors = validate_request(req)
        if errors:
            st.error(" ".join(errors))
            req = None
    if req:  # run the agents
        head("Agent pipeline", "Live status, straight from LangGraph.", big=False)
        with st.spinner("The agents are working. This usually takes under a minute."):
            result = run_pipeline(req)
        if result["error"]:
            show_error(result["error"])
        else:
            st.success("Your travel plan is ready. Scroll down to read it, or open Results for flight and hotel cards and agent details.")
            st.button("Open full results", key="open_results", type="primary", on_click=go, args=("Results",))
    result = ss["result"]
    if result and not req:  # reopened trip, or coming back to this page
        head("Agent pipeline", big=False)
        st.markdown(pipeline_html(result["statuses"], result["timings"]), unsafe_allow_html=True)
    if result and (not result["error"] or plan_text(result)):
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
    plan = parse_plan(plan_text(result))
    tab_ov, tab_fh, tab_it, tab_ag = st.tabs(["Overview", "Flights and hotels", "Itinerary and costs", "AI agents"])

    with tab_ov:
        if plan_text(result):
            show_overview(result, plan, "dl_results")
        else:
            st.warning("No plan text was generated for this trip.")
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
        outputs = {n: result.get(k, "") for n, k in {**STATE_KEY, "final_agent": "final_plan"}.items()}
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
        st.markdown(f'<div class="brand"><div class="logo">✈️</div><b style="font-size:1.25rem">{BRAND}</b></div><p class="tag">{TAGLINE}</p>', unsafe_allow_html=True)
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