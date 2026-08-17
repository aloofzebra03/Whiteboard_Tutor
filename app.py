"""Streamlit UI for the standalone joke agent and semantic whiteboard."""

from __future__ import annotations

import json
import os

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from whiteboard_tutor.diagnostics import find_setup_issues, format_user_error, runtime_summary
from whiteboard_tutor.service import TutorService
from whiteboard_tutor.whiteboard.models import WhiteboardPatch
from whiteboard_tutor.whiteboard.renderer import render_whiteboard_html

load_dotenv()
try:
    for secret_name in ("GOOGLE_API_KEY", "GOOGLE_MODEL"):
        if secret_name in st.secrets:
            os.environ.setdefault(secret_name, str(st.secrets[secret_name]))
except Exception:
    pass

setup_issues = find_setup_issues()

st.set_page_config(page_title="Joke Whiteboard POC", page_icon="✦", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; max-width: 1500px;}
    [data-testid="stChatMessage"] {border: 1px solid #e4e7ec; border-radius: 14px; padding: .35rem;}
    .poc-badge {display:inline-block;padding:5px 10px;border-radius:999px;background:#eef0ff;color:#5147d9;font-weight:700;font-size:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<span class="poc-badge">Joke-agent POC</span>', unsafe_allow_html=True)
    st.title("Joke setup")
    topic = st.text_input("Joke topic", value="mathematics", placeholder="For example: space, pizza, algebra")
    generate_clicked = st.button(
        "Generate joke",
        type="primary",
        use_container_width=True,
        disabled=bool(setup_issues) or not topic.strip(),
    )
    if setup_issues:
        st.subheader("Setup problems")
        for issue in setup_issues:
            st.error(f"**{issue.title}**\n\n{issue.detail}\n\n**Fix:** {issue.fix}")
    else:
        st.success("Google API key is present; Google validates it on the first request")
    with st.expander("Runtime diagnostics"):
        st.json(runtime_summary())
    st.divider()
    st.caption("The copied LangGraph agent generates a joke, pauses, and then explains it after your reply.")

topic_key = " ".join(topic.split()).lower()
if st.session_state.get("topic_key") != topic_key:
    st.session_state.topic_key = topic_key
    st.session_state.tutor_service = TutorService()
    st.session_state.messages = []
    st.session_state.latest_turn = None
    st.session_state.started = False
    st.session_state.completed = False

if generate_clicked:
    st.session_state.tutor_service = TutorService()
    st.session_state.messages = []
    st.session_state.latest_turn = None
    st.session_state.completed = False
    try:
        with st.spinner("Writing a joke…"):
            turn = st.session_state.tutor_service.start_joke_session(topic)
        st.session_state.latest_turn = turn
        st.session_state.messages.append(("assistant", turn.message))
        st.session_state.started = True
        st.rerun()
    except Exception as exc:
        st.error(f"Could not generate the joke: {format_user_error(exc)}")

st.title("Joke Whiteboard")
st.caption("Copied two-stage LangGraph joke agent · semantic whiteboard sidecar · deterministic rendering")
chat_col, board_col = st.columns([0.42, 0.58], gap="large")

with chat_col:
    st.subheader("Joke agent")
    if not st.session_state.messages:
        st.info("Enter a topic and generate a joke.")
    for role, message in st.session_state.messages:
        with st.chat_message(role):
            st.write(message)

    user_text = st.chat_input(
        "Ask why the joke is funny…",
        disabled=not st.session_state.started or st.session_state.completed,
    )
    if user_text:
        st.session_state.messages.append(("user", user_text))
        try:
            with st.spinner("Explaining the joke…"):
                turn = st.session_state.tutor_service.continue_session(user_text)
            st.session_state.latest_turn = turn
            st.session_state.messages.append(("assistant", turn.message))
            st.session_state.completed = True
            st.rerun()
        except Exception as exc:
            st.error(f"Could not explain the joke: {format_user_error(exc)}")

with board_col:
    title_col, reset_col = st.columns([0.78, 0.22])
    with title_col:
        st.subheader("Whiteboard")
    with reset_col:
        if st.button("Reset board", use_container_width=True):
            st.session_state.tutor_service.reset_board()
            if st.session_state.latest_turn is not None:
                st.session_state.latest_turn.whiteboard_state = st.session_state.tutor_service.board_state
                st.session_state.latest_turn.whiteboard_patch = WhiteboardPatch()
            st.rerun()

    if st.session_state.latest_turn is None:
        board_state = st.session_state.tutor_service.board_state
        patch = WhiteboardPatch()
    else:
        board_state = st.session_state.latest_turn.whiteboard_state
        patch = st.session_state.latest_turn.whiteboard_patch
    components.html(render_whiteboard_html(board_state, patch), height=700, scrolling=True)

    with st.expander("Developer: latest whiteboard JSON"):
        if st.session_state.latest_turn is None:
            payload = WhiteboardPatch().model_dump()
        else:
            payload = st.session_state.latest_turn.whiteboard_patch.model_dump()
        st.code(json.dumps(payload, ensure_ascii=False, indent=2), language="json")
        if st.session_state.latest_turn is not None:
            error = st.session_state.latest_turn.metadata.get("whiteboard_error")
            if error:
                st.warning(f"Whiteboard compiler returned no patch: {error}")