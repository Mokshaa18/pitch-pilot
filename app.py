import sqlite3
import time
import uuid
from typing import Any

import streamlit as st
from openai import APIError

from agent.agent import Agent, providers_from_env
from store.query_log import QueryLog, extract_tool_calls
from ui.configurator import render_configurator
from engine.calculator import SPECS
from ui.reference import render_reference

MAX_QUESTIONS_PER_SESSION = 20

st.set_page_config(page_title="PitchPilot", page_icon=":material/tv:", layout="wide")

st.title("PitchPilot")
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
st.caption("Configure an LED video wall with the form, or describe your space in the chat.")


def tool_steps(new_messages: list[dict[str, Any]]) -> list[str]:
    """The tool calls made while answering, as readable lines."""
    steps = []
    for message in new_messages:
        for call in message.get("tool_calls") or []:
            steps.append(f"`{call['function']['name']}({call['function']['arguments']})`")
    return steps


def friendly_error(error: Exception) -> str:
    """What the user sees when the AI can't answer. The technical error is saved for review."""
    text = str(error).lower()
    if any(word in text for word in ("timed out", "unavailable", "rate limit", "429")):
        return ("The AI assistant is busy right now. Please try again in a minute, "
                "or use the Configurator tab, which works without the AI.")
    return "Sorry, I couldn't work that out. Please try rephrasing your question."


@st.cache_resource
def query_log() -> QueryLog:
    """One shared log for the whole app (opened once, not on every click)."""
    return QueryLog()

def save_query(**fields: Any) -> int | None:
    """Save a question and answer. Saving must never break the chat, so errors are ignored
    and the answer is still shown.""" 
    try:
        return query_log().log(session_id=st.session_state.session_id, **fields)
    except Exception:
        return None

def save_rating(query_id: int) -> None:
    choice = st.session_state.get(f"rating_{query_id}")
    if choice is None:
        return
    comment = st.session_state.get(f"comment_{query_id}")
    try:
        query_log().rate(query_id, 1 if choice == 1 else - 1, comment)
    except (sqlite3.Error, ValueError):
        pass


def render_feedback(query_id: int) -> None:
    choice = st.feedback("thumbs", key = f"rating_{query_id}", on_change= save_rating, args = (query_id,))
    if choice == 0:
        st.text_input("what was wrong? (optional)", key = f"comment_{query_id}",
                      on_change = save_rating, args = (query_id,))


def render_chat():
    """The chat assistant."""
    if "agent" not in st.session_state:
        try:
            st.session_state.agent = Agent(providers_from_env())
        except RuntimeError as error:
            st.error(str(error))
            return
        st.session_state.chat = []
        st.session_state.questions = 0

    agent = st.session_state.agent

    with st.sidebar:
        if st.button("New chat"):
            agent.reset()
            st.session_state.chat = []
            st.rerun()
        st.markdown(
            "Every number comes from a tested calculator, not the AI. "
            "The AI only interprets your request and explains the result."
        )

    conversation = st.container()  # messages go in here, so they always sit above the chat bar
    with conversation:
        for entry in st.session_state.chat:
            with st.chat_message(entry["role"]):
                st.markdown(entry["content"])
                if entry.get("provider"):
                    seconds = entry.get("seconds")
                    timing = f" in {seconds:.1f} s" if seconds is not None else ""
                    st.caption(f"Answered by {entry['provider']}{timing}")
                if entry.get("steps"):
                    with st.expander("How this was calculated"):
                        st.markdown("\n\n".join(entry["steps"]))
                if entry.get("query_id"):
                    render_feedback(entry["query_id"])

    prompt = st.chat_input("e.g. My wall is 6 m by 3.4 m, people sit 3 m away")
    st.caption("Questions and answers are saved, with emails and phone numbers removed, "
               "to improve PitchPilot.")
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        steps: list[str] = []
        query_id = None
        error_details = None
        started = time.perf_counter()
        with conversation:  # the new question and answer appear above the bar too
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                if st.session_state.questions >= MAX_QUESTIONS_PER_SESSION:
                    answer = "You've reached the question limit for this session. Please come back later."
                else:
                    with st.spinner("Working it out..."):
                        start = len(agent.messages)
                        try:
                            answer = agent.ask(prompt)
                            new_messages = agent.messages[start:]
                            steps = tool_steps(new_messages)
                            st.session_state.questions += 1
                            status = "answered"
                        except (APIError, RuntimeError) as error:
                            answer = friendly_error(error)
                            new_messages, status = [], "error"
                            error_details = {"error": f"{type(error).__name__}: {error}"}
                        query_id = save_query(
                            question=prompt,
                            answer=answer,
                            tool_calls=extract_tool_calls(new_messages),
                            provider=agent.last_provider,
                            latency_ms=round((time.perf_counter() - started) * 1000),
                            status=status,
                            details=error_details,
                        )

        st.session_state.chat.append({"role": "assistant", "content": answer, "steps": steps,
                                      "provider": agent.last_provider, "query_id": query_id,
                                      "seconds": time.perf_counter() - started})
        st.rerun()

configurator_tab, chat_tab, reference_tab = st.tabs(
[":material/tune: Configurator", ":material/chat: Ask PitchPilot", ":material/table_chart: Reference data"])
with configurator_tab:
    render_configurator()
with chat_tab:
    render_chat()
with reference_tab:
    render_reference(SPECS)