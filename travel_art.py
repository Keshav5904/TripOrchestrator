"""Plan a Trip background: your photo from the 'assets' folder behind the whole page."""
import base64
from pathlib import Path

import streamlit as st

PHOTO = Path(__file__).parent / "assets" / "plane.jpg"
ONLINE_PHOTO = "https://images.unsplash.com/photo-1436491865332-7a61a109cc05?w=1600&q=80"


def show_travel_art():
    if PHOTO.exists():
        url = "data:image/jpeg;base64," + base64.b64encode(PHOTO.read_bytes()).decode()
    else:
        url = ONLINE_PHOTO

    st.markdown(
        "<style>"
        'html body [data-testid="stMain"]{'
        # the dark tint on top keeps the text readable
        "background-image:linear-gradient(180deg,rgba(8,13,22,.55),rgba(8,13,22,.1) 30%,"
        f"rgba(8,13,22,.45) 70%,rgba(8,13,22,.92)),url({url})!important;"
        "background-size:100% auto!important;background-position:center top!important;"
        "background-repeat:no-repeat!important}"
        ".plane-space{height:46vh}"  # empty room so the plane can be seen
        "</style>"
        '<div class="plane-space"></div>',
        unsafe_allow_html=True)