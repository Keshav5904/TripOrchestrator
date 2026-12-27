"""Logo and wordmark for the sidebar. The logo is drawn in code: one plane, connected by orbiting agents."""
import base64

import streamlit as st

# Simple line icons for the menu, in page order: Home, Plan a Trip, Results, My Trips
ICONS = [
    "<path d='M3 11l9-8 9 8M5 10v10h14V10'/>",
    "<path d='M22 2L11 13M22 2l-7 20-4-9-9-4z'/>",
    "<path d='M6 2h9l5 5v15H6zM9 12h8M9 17h8'/>",
    "<path d='M4 8h16v12H4zM9 8V4h6v4'/>",
]


def menu_css():
    side = '.stApp [data-testid="stSidebar"]'
    css = (
        # menu items
        f'{side} [data-testid="stRadioOption"] p{{display:flex;align-items:center;gap:.75rem;'
        "font-family:'Sora',sans-serif!important;font-size:.95rem!important}"
        f'{side} [data-testid="stRadioOption"]{{margin-bottom:.35rem;border-radius:12px;transition:transform .2s}}'
        f'{side} [data-testid="stRadioOption"]:hover{{transform:translateX(4px)}}'
        f'{side} [data-testid="stRadioOption"]:has(input:checked){{'
        "background:linear-gradient(90deg,rgba(86,180,255,.22),rgba(245,185,66,.1))!important;"
        "border:1px solid rgba(86,180,255,.45);box-shadow:inset 3px 0 0 #56B4FF}"
        # connection status, user id box and footer text
        f"{side} div:has(>.dot){{display:inline-block;padding:.35rem .9rem;border-radius:20px;font-size:.85rem;"
        "background:rgba(34,197,139,.1);border:1px solid rgba(34,197,139,.35)}"
        f'{side} [data-testid="stTextInput"] label p{{font-family:\'Sora\',sans-serif!important;'
        "font-size:.72rem;letter-spacing:.12em;text-transform:uppercase}"
        f'{side} [data-testid="stCaptionContainer"]{{font-size:.8rem;opacity:.8}}'
    )
    for number, path in enumerate(ICONS, 1):
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
               f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{path}</svg>")
        url = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
        css += (f'{side} [role="radiogroup"]>:nth-child({number}) p::before{{content:"";width:18px;height:18px;'
                f"flex:none;background:#56B4FF;-webkit-mask:url({url}) center/contain no-repeat;"
                f"mask:url({url}) center/contain no-repeat}}")
    return css

LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="120" height="120">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#56B4FF"/><stop offset="1" stop-color="#F5B942"/></linearGradient></defs>
<rect width="120" height="120" rx="30" fill="#111C2D"/>
<circle cx="60" cy="60" r="40" fill="none" stroke="url(#g)" stroke-width="4" stroke-dasharray="62 22"
 stroke-linecap="round" transform="rotate(-20 60 60)"/>
<circle cx="26" cy="39" r="7" fill="#56B4FF"/><circle cx="96" cy="79" r="7" fill="#F5B942"/>
<circle cx="47" cy="98" r="7" fill="#22C58B"/>
<path d="M40 62L86 40 68 85 59 68z" fill="#F1F5FC"/><path d="M59 68L86 40 63 77z" fill="#B4C2D6"/>
</svg>"""


def show_brand(tagline):
    logo = base64.b64encode(LOGO.encode()).decode()
    st.markdown(
        "<style>@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;800&display=swap');"
        ".tb{display:flex;align-items:center;gap:.7rem;margin-bottom:.7rem}.tb img{width:58px;height:58px}"
        ".tb .top,.tb .bottom{font-family:'Sora',sans-serif!important;line-height:1.1}"
        ".tb .top{font-size:1.7rem;font-weight:800;letter-spacing:-.02em;color:#F1F5FC!important}"
        ".tb .bottom{font-size:.98rem;font-weight:800;letter-spacing:.02em;width:fit-content;"
        "background:linear-gradient(90deg,#56B4FF,#F5B942);-webkit-background-clip:text;background-clip:text;"
        "-webkit-text-fill-color:transparent!important}"
        + menu_css() +
        "</style>"
        f'<div class="tb"><img src="data:image/svg+xml;base64,{logo}" alt="TripOrchestrator logo">'
        '<div><div class="top">Trip</div><div class="bottom">Orchestrator</div></div></div>'
        f'<div class="tag">{tagline}</div>',
        unsafe_allow_html=True)