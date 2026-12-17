"""CapLife AI: monitor capacitor health and predict remaining life, train the AI, and keep your data."""
from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st


def _forget_outdated_caplife_modules() -> None:
    """Make the next imports load the current ``caplife`` code after a repository update.

    Streamlit Community Cloud pulls an update into the running server and reruns this
    script, but modules imported by an earlier run stay in ``sys.modules`` with their old
    code, so a page could keep showing behaviour that has already been replaced.
    """
    package = sys.modules.get("caplife")
    if package is None:
        return
    fingerprint = getattr(package, "source_fingerprint", None)
    if fingerprint is not None and fingerprint() == getattr(package, "LOADED_FINGERPRINT", None):
        return
    for name in [name for name in sys.modules if name == "caplife" or name.startswith("caplife.")]:
        del sys.modules[name]


_forget_outdated_caplife_modules()

from caplife import desktop
from caplife.accounts import account_bar, render_my_data


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
PUBLIC_APP_URL = "https://vegeta-dbz777-caplife-ai-app-qa5uh1.streamlit.app/"
MONITOR_WORKFLOW = "Six-parameter RUL prediction (demonstration model)"
TRAIN_WORKFLOW = "Train an RUL model on uploaded outcomes"
MY_DATA_WORKFLOW = "My saved datasets"
HOME_WORKFLOW = "Home"  # shown when no workspace is chosen; the CapLife AI brand opens it
WORKFLOWS = {
    MONITOR_WORKFLOW: "Monitor and Predict",
    TRAIN_WORKFLOW: "Train The AI",
    MY_DATA_WORKFLOW: "My Data",
}
MAIN_KEY = "caplife_workflow_v07"
SLUGS = {MONITOR_WORKFLOW: "monitor", TRAIN_WORKFLOW: "train", MY_DATA_WORKFLOW: "my-data"}  # in the web address

st.set_page_config(
    page_title="CapLife AI | Capacitor health and remaining life",
    page_icon="⚡",
    layout="wide",
)
st.html(ASSETS / "interface.css")
st.html(ASSETS / "hide-repo-buttons.html", unsafe_allow_javascript=True)
st.html(ASSETS / "hide-profile-badge.html", unsafe_allow_javascript=True)
st.html(ASSETS / "table-scroll-hint.html", unsafe_allow_javascript=True)

if desktop.is_desktop():
    desktop.start_watchdog()  # the server stops once its window is closed

if st.query_params.get("page") == "privacy":
    from caplife.privacy import render as render_privacy
    render_privacy("/" if desktop.is_desktop() else PUBLIC_APP_URL, desktop=desktop.is_desktop())
    st.stop()


def _open(workflow: str | None) -> None:
    # None shows Home; uploaded files and other page state are kept.
    st.session_state[MAIN_KEY] = workflow


with st.sidebar:
    st.button("CapLife AI", key="caplife_brand_home", on_click=_open, args=(None,), help="Home")
    st.html(ASSETS / "theme-switch.html", unsafe_allow_javascript=True)
    # The page is also in the web address (?workspace=monitor), so a refresh, or the browser reconnecting to a fresh
    # session after the app restarts, comes back to the same page instead of Home.
    if MAIN_KEY not in st.session_state:
        st.session_state[MAIN_KEY] = {slug: value for value, slug in SLUGS.items()}.get(st.query_params.get("workspace"))
    if st.session_state[MAIN_KEY] not in (None, *WORKFLOWS):  # a page from an earlier version
        st.session_state[MAIN_KEY] = None
    st.radio("Workspace", tuple(WORKFLOWS), format_func=WORKFLOWS.__getitem__, key=MAIN_KEY)
    workflow = st.session_state[MAIN_KEY] or HOME_WORKFLOW
    if st.query_params.get("workspace") != SLUGS.get(st.session_state[MAIN_KEY]):
        if st.session_state[MAIN_KEY] in SLUGS:
            st.query_params["workspace"] = SLUGS[st.session_state[MAIN_KEY]]
        else:
            st.query_params.pop("workspace", None)
    # Arriving on a page from another one: uploaders start empty and use the file kept for them.
    if st.session_state.get("caplife_shown_page") != workflow:
        st.session_state["caplife_shown_page"] = workflow
        st.session_state["caplife_page_visit"] = st.session_state.get("caplife_page_visit", 0) + 1
        # On a phone, close the sidebar once a page is picked (the visit number makes it run once per change).
        st.html((ASSETS / "close-sidebar-on-phone.html").read_text(encoding="utf-8")
                .replace("VISIT", str(st.session_state["caplife_page_visit"])), unsafe_allow_javascript=True)
    st.divider()
    if desktop.is_desktop():
        st.caption(":material/computer: Desktop version: everything stays on this computer.")
        st.markdown("[Privacy](/?page=privacy)")
    else:
        st.markdown(f"[Privacy]({PUBLIC_APP_URL}?page=privacy)")

account_bar(lambda: _open(MY_DATA_WORKFLOW))

if workflow == HOME_WORKFLOW:
    from caplife.home_page import render as render_home
    render_home(ASSETS / "capacitor-hero.webp", _open,
                {"monitor": MONITOR_WORKFLOW, "train": TRAIN_WORKFLOW, "data": MY_DATA_WORKFLOW})
elif workflow == MY_DATA_WORKFLOW:
    render_my_data()
elif workflow == MONITOR_WORKFLOW:
    from caplife.six_rul_page import render as render_monitor
    render_monitor()
elif workflow == TRAIN_WORKFLOW:
    from caplife.rul_page import render as render_train
    render_train()
# Ending the run with st.stop() keeps the choices made on the pages not shown (data source, uploads, limits):
# a run that finishes normally would drop the state of every widget it did not draw.
st.stop()
