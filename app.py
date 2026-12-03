"""StudyPlan Agent UI. Run with: streamlit run app.py"""
from datetime import date

import streamlit as st

from src.agent import run_agent
from src.examples import example_form, example_request
from src.llm_client import OpenAICompatibleClient
from src.scheduler import generate_schedule
from src.ui_helpers import (
    build_exam_input,
    coverage_rows,
    daily_rows,
    explanation_warnings,
    schedule_rows,
)

st.set_page_config(page_title="StudyPlan Agent", layout="wide")

EXAMPLES = {
    "-": None,
    "Normal example (fits)": "normal",
    "Impossible example (30h needed, 10h available)": "impossible",
}


def apply_example(kind: str) -> None:
    f = example_form(kind, date.today())
    for key in ("start_date", "exam_date", "hours_per_day", "session_minutes", "break_minutes",
                "revision_fraction", "unavailable_text"):
        st.session_state[key] = f[key]
    st.session_state["topic_rows"] = f["topic_rows"]
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.session_state["agent_request"] = example_request(kind, date.today())
    st.session_state.pop("plan", None)
    st.session_state.pop("agent_result", None)


def on_example_change() -> None:
    kind = EXAMPLES[st.session_state["example_choice"]]
    if kind:
        apply_example(kind)


if "start_date" not in st.session_state:
    apply_example("normal")


def render_plan(plan: dict) -> None:
    if plan["status"] == "ok":
        st.success("The plan fits in the available time.")
    else:
        st.warning("Time shortage: this is a reduced-scope plan. Not everything fits.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Required hours", f"{plan['required_hours']:g}")
    c2.metric("Available hours", f"{plan['available_hours']:g}")
    c3.metric("Extra hours needed", f"{plan['extra_hours_needed']:g}")

    for w in plan["warnings"]:
        st.warning(w)
    if plan["status"] != "ok":
        st.write("High-priority topics: " + ", ".join(plan["high_priority_topics"]))

    st.subheader("Topic coverage")
    st.dataframe(coverage_rows(plan), hide_index=True)

    st.subheader("Schedule")
    if plan["schedule"]["sessions"]:
        st.dataframe(schedule_rows(plan), hide_index=True)
        with st.expander("Study hours per day"):
            st.dataframe(daily_rows(plan), hide_index=True)
    else:
        st.info("No sessions could be scheduled.")

    v = plan["validation"]
    if v["is_valid"]:
        st.caption(f"Schedule check passed: {v['scheduled_hours']:g}h scheduled of {v['available_hours']:g}h available.")
    else:
        st.error("Schedule check failed: " + "; ".join(v["errors"]))

    with st.expander("Assumptions"):
        for a in plan["assumptions"]:
            st.write("- " + a)


st.title("StudyPlan Agent")
st.caption("Time calculation and scheduling run in plain Python. The LLM only chooses tools and explains results.")

st.sidebar.header("Examples")
st.sidebar.selectbox("Load an example", list(EXAMPLES), key="example_choice", on_change=on_example_change)

tab_plan, tab_agent = st.tabs(["Plan (no LLM)", "Ask the agent (LLM)"])

with tab_plan:
    left, right = st.columns(2)
    with left:
        st.date_input("Start date", key="start_date")
        st.date_input("Exam date", key="exam_date")
        st.number_input("Study hours per day", min_value=0.5, max_value=16.0, step=0.5, key="hours_per_day")
        st.text_input("Unavailable dates (YYYY-MM-DD, comma-separated)", key="unavailable_text")
    with right:
        st.number_input("Session length (minutes)", min_value=15, max_value=180, step=5, key="session_minutes")
        st.number_input("Break after each session (minutes)", min_value=0, max_value=60, step=5, key="break_minutes")
        st.slider("Share of time kept for revision", 0.0, 0.5, step=0.05, key="revision_fraction")

    st.write("Topics (difficulty and confidence: 1 to 5; weightage is optional and is never invented)")
    edited = st.data_editor(
        st.session_state["topic_rows"],
        num_rows="dynamic",
        key=f"topics_editor_{st.session_state['editor_version']}",
    )

    if st.button("Generate plan", type="primary"):
        form = {k: st.session_state[k] for k in (
            "start_date", "exam_date", "hours_per_day", "session_minutes", "break_minutes",
            "revision_fraction", "unavailable_text")}
        form["topic_rows"] = edited.to_dict("records") if hasattr(edited, "to_dict") else list(edited)
        exam, errors = build_exam_input(form)
        if errors:
            st.session_state.pop("plan", None)
            for e in errors:
                st.error(e)
        else:
            st.session_state["plan"] = generate_schedule(exam).model_dump(mode="json")

    if st.session_state.get("plan"):
        render_plan(st.session_state["plan"])

with tab_agent:
    st.write("Describe your exam in plain language. The LLM will call the planning tools. "
             "The plan below the explanation comes straight from the tools, not from the LLM's text.")
    st.text_area("Your request", key="agent_request", height=200)

    if st.button("Run agent", type="primary"):
        try:
            llm = OpenAICompatibleClient.from_env()
        except Exception as e:
            st.error(f"LLM is not configured: {e}")
        else:
            with st.spinner("The agent is working..."):
                st.session_state["agent_result"] = run_agent(st.session_state["agent_request"], llm)

    result = st.session_state.get("agent_result")
    if result:
        if result.stopped_reason != "final_answer":
            st.error(f"The agent stopped early ({result.stopped_reason}).")
        st.subheader("Agent explanation")
        for w in explanation_warnings(result.final_text, result.plan):
            st.warning(w)
        st.markdown(result.final_text)

        with st.expander(f"Tool calls ({len(result.trace)})"):
            for i, t in enumerate(result.trace, start=1):
                ok = t["result"].get("ok")
                st.write(f"{i}. {t['tool']} : {'ok' if ok else 'error: ' + t['result'].get('error_type', '')}")
                st.json(t["arguments"] if isinstance(t["arguments"], dict) else {"raw_arguments": t["arguments"]},
                        expanded=False)

        if result.plan:
            st.subheader("Plan from the tools")
            render_plan(result.plan)