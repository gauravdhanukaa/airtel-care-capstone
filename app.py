"""Offline Streamlit care assistant."""

import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_chunk_store


ROOT = Path(__file__).resolve().parent
CHOICE_FILE = ROOT / "outputs" / "rag_choice.json"


@st.cache_resource
def get_chunk_store():
    return build_chunk_store()


def load_choice():
    with CHOICE_FILE.open(encoding="utf-8") as file:
        return json.load(file)


def main():
    st.title("Airtel Care Assistant")
    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            choice = load_choice()
            response = answer(
                question,
                choice["strategy"],
                choice["k"],
                choice["threshold"],
                get_chunk_store(),
            )
            if response in (FALLBACK, REFUSAL):
                outcome = response
                st.error(response)
            else:
                outcome = response
                st.success(response)
        st.session_state.history.append(
            {"question": question, "outcome": outcome}
        )

    st.sidebar.markdown("### Conversation history")
    if not st.session_state.history:
        st.sidebar.markdown("_No questions yet._")
    for entry in st.session_state.history:
        st.sidebar.markdown(f"**Question:** {entry['question']}")
        st.sidebar.markdown(f"**Outcome:** {entry['outcome']}")
        st.sidebar.divider()


main()
