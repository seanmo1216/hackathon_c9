"""Single entrypoint: `streamlit run app/main.py` (Scouting, Replay, Labelling as pages)."""
import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_APP = Path(__file__).resolve().parent

st.set_page_config(page_title="C9 Macro Scouting", layout="wide")
st.session_state["_multipage"] = True  # pages skip their own set_page_config
st.logo(str(_APP / "assets" / "logo.svg"), size="large")
pages = [
    st.Page(str(_APP / "scouting.py"), title="Scouting", url_path="scouting", default=True),
    st.Page(str(_APP / "replay.py"), title="Replay", url_path="replay"),
    st.Page(str(_APP / "labelling.py"), title="Labelling", url_path="labelling"),
]
st.navigation(pages).run()
