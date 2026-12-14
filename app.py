"""Streamlit UI for the Talent Market Scout Agent.

Run with:  streamlit run app.py
"""

import streamlit as st
from langgraph.types import Command

from agent import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🎯", layout="wide")


@st.cache_resource
def get_graph():
    # Cached so the same graph (and its in-memory checkpointer) survives
    # Streamlit reruns, which is what lets a paused run resume.
    return build_graph()


graph = get_graph()

# --- Session state (persists across Streamlit reruns) ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "ui-1"
if "run_counter" not in st.session_state:
    st.session_state.run_counter = 1
if "pending" not in st.session_state:
    st.session_state.pending = None  # the current interrupt payload, if paused
if "result" not in st.session_state:
    st.session_state.result = None  # the final state, once the run finishes
if "response_key" not in st.session_state:
    st.session_state.response_key = 0  # fresh answer box for each clarification round


def _config():
    return {"configurable": {"thread_id": st.session_state.thread_id}}


def _start_new_run():
    st.session_state.run_counter += 1
    st.session_state.thread_id = f"ui-{st.session_state.run_counter}"
    st.session_state.pending = None
    st.session_state.result = None


st.title("🎯 Talent Market Scout Agent")
st.caption("Turns a hiring request into an evidence-backed market brief.")

# --- Inputs (shown only before a run starts) ---
if st.session_state.pending is None and st.session_state.result is None:
    request = st.text_area(
        "Hiring request",
        value="Data Analyst in Bangalore",
        height=110,
        placeholder="e.g. I need a senior backend engineer in Berlin, remote OK, salary in EUR",
        help=(
            "Write it naturally. The agent extracts role, location, seniority, remote "
            "and currency - and asks if anything is ambiguous."
        ),
    )
    approve_plan = st.checkbox("Approve the search plan before fetching")
    if st.button("Run", type="primary", disabled=not request.strip()):
        try:
            with st.spinner("Working..."):
                result = graph.invoke(
                    {"request": request, "approve_plan": approve_plan},
                    _config(),
                    version="v2",
                )
            st.session_state.pending = result.interrupts[0].value if result.interrupts else None
            if st.session_state.pending is None:
                st.session_state.result = result.value
            st.rerun()
        except Exception as e:  # noqa: BLE001 - show any failure in the UI
            st.error(f"Run failed: {e}")

# --- Paused: ask for clarification or plan approval ---
if st.session_state.pending is not None:
    payload = st.session_state.pending
    st.markdown("### The agent needs input")
    if isinstance(payload, dict) and "plan" in payload:
        st.write("Proposed search plan:")
        st.json(payload["plan"])
        st.caption(payload.get("message", "Type 'ok' to approve, or a JSON object of edits."))
        response = st.text_area(
            "Response", key=f"response_{st.session_state.response_key}", height=90
        )
    else:
        questions = payload if isinstance(payload, list) else [str(payload)]
        for i, q in enumerate(questions, 1):
            st.markdown(f"{i}. {q}")
        response = st.text_area(
            "Your answers", key=f"response_{st.session_state.response_key}", height=90
        )

    if st.button("Submit", type="primary"):
        try:
            with st.spinner("Working..."):
                result = graph.invoke(Command(resume=response), _config(), version="v2")
            st.session_state.pending = result.interrupts[0].value if result.interrupts else None
            if st.session_state.pending is None:
                st.session_state.result = result.value
            st.session_state.response_key += 1  # empty answer box for the next round
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Resume failed: {e}")

# --- Finished: show the brief ---
if st.session_state.result is not None:
    state = st.session_state.result
    brief = state.get("brief")
    st.markdown("### Market Brief")
    if brief is None:
        st.warning("No brief was produced.")
    else:
        st.markdown(f"**Summary:** {brief.summary}")
        st.markdown("#### Insights")
        for ins in brief.insights:
            st.markdown(f"- **{ins.confidence.value}** ({ins.postings_count} postings): {ins.finding}")
        rec = brief.recommendations
        st.markdown("#### Recommendations")
        st.markdown(
            f"- **Job title:** {rec.job_title}\n\n"
            f"- **Salary band:** {rec.salary_band}\n\n"
            f"- **Top skills:** {', '.join(rec.top_skills)}"
        )
        st.markdown(f"#### Hiring outlook\n\n**{brief.hiring_outlook.value}** — {brief.outlook_reason}")
        st.caption(f"Postings analysed: {len(state.get('postings', []))}")

    if st.button("New run"):
        _start_new_run()
        st.rerun()
