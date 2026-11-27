from types import SimpleNamespace

from src.agent import LLMResponse, ToolCall, run_agent
from src.agent_tools import tool_specs
from src.llm_client import OpenAICompatibleClient

SIG = {"google": {"thought_signature": "abc123=="}}
ARGS = dict(start_date="2026-12-01", exam_date="2026-12-08", hours_per_day=4)


def sdk_returning(message):
    create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=message)])  # noqa: E731
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def tool_call(extra=None):
    tc = SimpleNamespace(id="x", function=SimpleNamespace(name="calculate_available_hours", arguments="{}"))
    if extra is not None:
        tc.extra_content = extra
    return tc


def test_adapter_captures_thought_signature():
    msg = SimpleNamespace(content=None, tool_calls=[tool_call(SIG)])
    resp = OpenAICompatibleClient(sdk_returning(msg), "m").chat([], tool_specs())
    assert resp.tool_calls[0].extra == SIG


def test_adapter_handles_missing_extra_content():
    msg = SimpleNamespace(content=None, tool_calls=[tool_call()])
    resp = OpenAICompatibleClient(sdk_returning(msg), "m").chat([], tool_specs())
    assert resp.tool_calls[0].extra is None


def test_adapter_converts_model_like_objects():
    class Fake:
        def model_dump(self):
            return SIG

    msg = SimpleNamespace(content=None, tool_calls=[tool_call(Fake())])
    resp = OpenAICompatibleClient(sdk_returning(msg), "m").chat([], tool_specs())
    assert resp.tool_calls[0].extra == SIG


def test_agent_echoes_signature_back_on_next_request():
    seen = []

    class LLM:
        def __init__(self):
            self.steps = [
                LLMResponse(tool_calls=[ToolCall("1", "calculate_available_hours", ARGS, extra=SIG)]),
                LLMResponse(text="Done."),
            ]

        def chat(self, messages, tools):
            seen.append([dict(m) for m in messages])
            return self.steps.pop(0)

    run_agent("plan", LLM())
    assistant = next(m for m in seen[1] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"] == SIG


def test_no_extra_content_key_when_provider_sent_none():
    seen = []

    class LLM:
        def __init__(self):
            self.steps = [
                LLMResponse(tool_calls=[ToolCall("1", "calculate_available_hours", ARGS)]),
                LLMResponse(text="Done."),
            ]

        def chat(self, messages, tools):
            seen.append([dict(m) for m in messages])
            return self.steps.pop(0)

    run_agent("plan", LLM())
    assistant = next(m for m in seen[1] if m["role"] == "assistant")
    assert "extra_content" not in assistant["tool_calls"][0]