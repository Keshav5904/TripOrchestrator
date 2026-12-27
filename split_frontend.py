"""Run once: python split_frontend.py
Reads frontend.py (never changes it) and creates frontend_mcp.py, theme.css and plan_parser.py."""
import re
from pathlib import Path

code = Path("frontend.py").read_text(encoding="utf-8")


def cut(text, start, end):
    """Return (text before, text from start up to end, text from end)."""
    a = text.index(start)
    b = text.index(end, a)
    return text[:a], text[a:b], text[b:]


# 1. Move the theme (CSS) into theme.css, unchanged
start, end = 'st.markdown("""<style>', '</style>""", unsafe_allow_html=True)'
before, css, after = cut(code, start, end)
Path("theme.css").write_text(css[len(start):].lstrip("\n"), encoding="utf-8")
load_css = ('st.markdown("<style>" + (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")'
            ' + "</style>", unsafe_allow_html=True)')
code = before + load_css + after[len(end):]

# 2. Move the text-reading functions into plan_parser.py, unchanged
before, parser, after = cut(code, "SECTIONS = {", "def trip_title(")
Path("plan_parser.py").write_text(
    '"""Turns the plan and tool text into data for the screen."""\nimport ast\nimport json\nimport re\n\n'
    + parser, encoding="utf-8")
code = before + (
    "from plan_parser import (budget_status, parse_flights, parse_hotels, parse_plan,\n"
    "                         query_facts, strip_marks)\n\n") + after

# 3. Use the MCP backend
code = code.replace("import main as backend", "import trip_mcp as backend")
code = code.replace("import streamlit as st", "from pathlib import Path\n\nimport streamlit as st")
code = code.replace("streamlit run frontend.py   (main.py must be in the same folder)",
                    "streamlit run frontend_mcp.py")
# 4. Show the full plan on the Results > Overview tab (the download button stays)
code, changed = re.subn(r"(with tab_ov:\n).*?(\n    with tab_fh:)",
                        r"\1        render_final_plan(result)\2", code, flags=re.S)
if not changed:
    print("Warning: could not find the Overview tab, so it was not changed.")

Path("frontend_mcp.py").write_text(code, encoding="utf-8")
print("Done: frontend_mcp.py, theme.css, plan_parser.py")