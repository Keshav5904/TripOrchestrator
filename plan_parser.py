"""Turns the plan and tool text into data for the screen."""
import ast
import json
import re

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

