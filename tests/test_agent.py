import copy
import dataclasses
import json
from datetime import date
from types import SimpleNamespace

from src.agent import LLMResponse, ToolCall, build_system_prompt, run_agent
from src.agent_tools import TOOLS, execute_tool, tool_specs
from src.llm_client import OpenAICompatibleClient

TODAY = date(2026, 12, 1)


def topic(name, difficulty=3, confidence=3, hours=2):
    return dict(name=name, subject="Python", difficulty=difficulty, confidence=confidence, estimated_hours=hours)


def exam_args(**kw):
    base = dict(start_date="2026-12-01", exam_date="2026-12-08", hours_per_day=4,
                topics=[topic("Loops", 2, 4, 3), topic("APIs", 5, 1, 6)])
    base.update(kw)
    return base


def calls(name, args, id="c1"):
    return LLMResponse(tool_calls=[ToolCall(id=id, name=name, arguments=args)])


def final(text="Done."):
    return LLMResponse(text=text)


class ScriptedLLM:
    """Fake LLM that replays a fixed script and records what it was sent."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def chat(self, messages, tools):
        self.seen.append(copy.deepcopy(messages))
        if not self.steps:
            raise AssertionError("LLM called more times than scripted")
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def last_tool_message(llm, call_index):
    msg = llm.seen[call_index][-1]
    assert msg["role"] == "tool"
    return msg, json.loads(msg["content"])


# ---------- tool registry ----------
def test_four_tools_with_clean_specs():
    specs = tool_specs()
    assert {s["name"] for s in specs} == {
        "calculate_available_hours", "prioritize_topics", "generate_schedule", "validate_schedule"}
    for s in specs:
        assert s["description"] and s["parameters"]["type"] == "object"
        text = json.dumps(s)  # must be JSON-serializable
        assert "$ref" not in text and "$defs" not in text


def test_execute_each_tool_directly():
    base = dict(start_date="2026-12-01", exam_date="2026-12-04", hours_per_day=4)
    r = execute_tool("calculate_available_hours", base)
    assert r["ok"] and r["result"]["total_study_hours"] == 12

    r = execute_tool("prioritize_topics", {"topics": [topic("Easy", 1, 5), topic("Hard", 5, 1)]})
    assert r["ok"] and r["result"]["ranked"][0]["topic"]["name"] == "Hard"

    r = execute_tool("generate_schedule", exam_args())
    assert r["ok"] and r["result"]["status"] == "ok"

    over = {"schedule": {"sessions": [dict(date="2026-12-01", subject="Python", topic="A", hours=9)]},
            "constraints": base}
    r = execute_tool("validate_schedule", over)
    assert r["ok"] and r["result"]["is_valid"] is False


def test_execute_tool_errors_are_controlled():
    assert execute_tool("nope", {})["error_type"] == "unknown_tool"
    assert execute_tool("generate_schedule", "not json")["error_type"] == "invalid_input"
    bad = execute_tool("generate_schedule", exam_args(hours_per_day=-3))
    assert bad["ok"] is False and bad["error_type"] == "invalid_input"
    assert any(d["field"] == "hours_per_day" for d in bad["details"])
    past = execute_tool("calculate_available_hours",
                        dict(start_date="2026-12-01", exam_date="2026-11-01", hours_per_day=2))
    assert past["error_type"] == "invalid_input"


def test_tool_exception_becomes_tool_failure(monkeypatch):
    def boom(_):
        raise RuntimeError("disk on fire")

    monkeypatch.setitem(TOOLS, "generate_schedule", dataclasses.replace(TOOLS["generate_schedule"], fn=boom))
    r = execute_tool("generate_schedule", exam_args())
    assert r["ok"] is False and r["error_type"] == "tool_failure" and "disk on fire" in r["message"]


# ---------- agent loop ----------
def test_no_tool_call_returns_text_directly():
    llm = ScriptedLLM([final("What is your exam date?")])
    r = run_agent("plan my study", llm, today=TODAY)
    assert r.stopped_reason == "final_answer" and r.trace == [] and r.plan is None
    assert r.final_text == "What is your exam date?"


def test_full_flow_llm_picks_tools_and_results_return_to_llm():
    llm = ScriptedLLM([
        calls("calculate_available_hours", dict(start_date="2026-12-01", exam_date="2026-12-08", hours_per_day=4), "a"),
        calls("generate_schedule", exam_args(), "b"),
        final("Your plan is ready."),
    ])
    r = run_agent("plan my study", llm, today=TODAY)

    assert r.stopped_reason == "final_answer" and r.iterations == 3
    assert [t["tool"] for t in r.trace] == ["calculate_available_hours", "generate_schedule"]
    assert r.plan["status"] == "ok"

    msg, payload = last_tool_message(llm, 1)  # what the LLM saw after its first tool call
    assert msg["tool_call_id"] == "a" and payload["ok"] and payload["result"]["total_study_hours"] == 28
    _, payload2 = last_tool_message(llm, 2)
    assert payload2["result"]["status"] == "ok"


def test_impossible_schedule_result_reaches_the_llm_unfaked():
    args = exam_args(exam_date="2026-12-03", hours_per_day=5,
                     topics=[topic("Hard", 5, 1, 10), topic("Mid", 3, 3, 10), topic("Easy", 1, 5, 5)])
    llm = ScriptedLLM([calls("generate_schedule", args), final("Not enough time.")])
    r = run_agent("plan", llm, today=TODAY)
    _, payload = last_tool_message(llm, 1)
    assert payload["result"]["status"] == "insufficient_time"
    assert payload["result"]["extra_hours_needed"] == 20
    assert r.plan["status"] == "insufficient_time"
    assert r.plan["validation"]["scheduled_hours"] <= 10


def test_invalid_input_error_goes_back_and_llm_can_retry():
    llm = ScriptedLLM([
        calls("generate_schedule", exam_args(hours_per_day=-3), "bad"),
        calls("generate_schedule", exam_args(), "good"),
        final("Fixed it."),
    ])
    r = run_agent("plan", llm, today=TODAY)
    _, first = last_tool_message(llm, 1)
    assert first["ok"] is False and first["error_type"] == "invalid_input"
    assert r.trace[0]["result"]["ok"] is False and r.trace[1]["result"]["ok"] is True
    assert r.plan["status"] == "ok"


def test_unknown_tool_does_not_crash_loop():
    llm = ScriptedLLM([calls("book_flight", {}), final("Sorry.")])
    r = run_agent("plan", llm, today=TODAY)
    _, payload = last_tool_message(llm, 1)
    assert payload["error_type"] == "unknown_tool" and r.stopped_reason == "final_answer"


def test_malformed_json_arguments_reported_to_llm():
    llm = ScriptedLLM([calls("generate_schedule", '{"exam_date": '), final("Retrying later.")])
    r = run_agent("plan", llm, today=TODAY)
    _, payload = last_tool_message(llm, 1)
    assert payload["error_type"] == "invalid_input" and r.stopped_reason == "final_answer"


def test_tool_failure_does_not_crash_loop(monkeypatch):
    def boom(_):
        raise RuntimeError("oops")

    monkeypatch.setitem(TOOLS, "generate_schedule", dataclasses.replace(TOOLS["generate_schedule"], fn=boom))
    llm = ScriptedLLM([calls("generate_schedule", exam_args()), final("The tool failed.")])
    r = run_agent("plan", llm, today=TODAY)
    _, payload = last_tool_message(llm, 1)
    assert payload["error_type"] == "tool_failure" and r.plan is None


def test_max_iterations_stops_endless_tool_calling():
    args = dict(start_date="2026-12-01", exam_date="2026-12-08", hours_per_day=4)
    llm = ScriptedLLM([calls("calculate_available_hours", args, f"c{i}") for i in range(10)])
    r = run_agent("plan", llm, max_iterations=3, today=TODAY)
    assert r.stopped_reason == "max_iterations" and r.iterations == 3
    assert len(llm.seen) == 3 and len(r.trace) == 3


def test_llm_exception_is_handled():
    r = run_agent("plan", ScriptedLLM([ConnectionError("network down")]), today=TODAY)
    assert r.stopped_reason == "llm_error" and "network down" in r.final_text


def test_system_prompt_has_date_and_guardrails():
    p = build_system_prompt(TODAY)
    assert "2026-12-01" in p and "NEVER invent marks weightage" in p and "NEVER calculate" in p


# ---------- OpenAI-compatible adapter (fake SDK client, no network) ----------
def fake_sdk(message):
    create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=message)])  # noqa: E731
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def tc(id, name, arguments):
    return SimpleNamespace(id=id, function=SimpleNamespace(name=name, arguments=arguments))


def test_adapter_parses_tool_calls():
    msg = SimpleNamespace(content=None, tool_calls=[tc("x1", "generate_schedule", '{"hours_per_day": 3}')])
    resp = OpenAICompatibleClient(fake_sdk(msg), "m").chat([], tool_specs())
    assert resp.tool_calls[0].name == "generate_schedule"
    assert resp.tool_calls[0].arguments == {"hours_per_day": 3}


def test_adapter_keeps_malformed_arguments_as_raw_string():
    msg = SimpleNamespace(content=None, tool_calls=[tc("x1", "generate_schedule", "{oops")])
    resp = OpenAICompatibleClient(fake_sdk(msg), "m").chat([], tool_specs())
    assert resp.tool_calls[0].arguments == "{oops"


def test_adapter_plain_text_response():
    msg = SimpleNamespace(content="Hello", tool_calls=None)
    resp = OpenAICompatibleClient(fake_sdk(msg), "m").chat([], tool_specs())
    assert resp.text == "Hello" and resp.tool_calls == []