"""The agent loop: the LLM chooses tools, Python executes them, results go back to the LLM.

Messages use the OpenAI chat format internally. Any provider can be supported by
writing a small client with a chat(messages, tools) -> LLMResponse method.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from .agent_tools import execute_tool, tool_specs

MAX_ITERATIONS = 8


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Any  # dict normally; the raw string if the model sent malformed JSON
    # Provider-specific data that must be sent back unchanged (e.g. Gemini's thought signature).
    extra: dict | None = None


@dataclass
class LLMResponse:
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


@dataclass
class AgentResult:
    final_text: str
    stopped_reason: str  # "final_answer" | "max_iterations" | "llm_error"
    iterations: int
    trace: list[dict]  # every tool call: {"tool", "arguments", "result"}
    plan: dict | None  # last successful generate_schedule result, straight from the tool


def build_system_prompt(today: date) -> str:
    return f"""You are StudyPlan Agent, an assistant that builds realistic study schedules.
Today's date is {today.isoformat()}. If the student gives no start date, use today.

Rules:
- NEVER calculate study hours or build a timetable yourself. Always use the tools.
- Typical flow: calculate_available_hours, then generate_schedule, then explain the result.
  Use prioritize_topics or validate_schedule when they help.
- Required information: exam date, topics (name, subject, difficulty 1-5, estimated hours) and daily
  study hours. If something required is missing, ask the student. Do not guess it.
- NEVER invent marks weightage. If the student did not give it, leave it out.
- If a tool returns an error, read it. Fix the input and retry, or ask the student if you cannot.
- If generate_schedule returns status "insufficient_time", say so clearly: how many hours are needed,
  how many are available, how many extra hours are needed, which topics are covered, partial or dropped.
  Never say a plan that does not fit is complete.
- Quote numbers exactly as the tools returned them.
- Finish with a short, clear explanation for the student."""


def _assistant_message(resp: LLMResponse) -> dict:
    tool_calls = []
    for tc in resp.tool_calls:
        entry = {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.name,
                "arguments": tc.arguments if isinstance(tc.arguments, str) else json.dumps(tc.arguments),
            },
        }
        if tc.extra:
            entry["extra_content"] = tc.extra  # echoed back exactly as received
        tool_calls.append(entry)
    return {"role": "assistant", "content": resp.text, "tool_calls": tool_calls}


def run_agent(
    user_message: str,
    llm: LLMClient,
    max_iterations: int = MAX_ITERATIONS,
    today: date | None = None,
) -> AgentResult:
    messages: list[dict] = [
        {"role": "system", "content": build_system_prompt(today or date.today())},
        {"role": "user", "content": user_message},
    ]
    specs = tool_specs()
    trace: list[dict] = []
    plan: dict | None = None

    for i in range(1, max_iterations + 1):
        try:
            resp = llm.chat(messages, specs)
        except Exception as e:
            return AgentResult(f"The language model call failed: {type(e).__name__}: {e}", "llm_error", i, trace, plan)

        if not resp.tool_calls:
            return AgentResult(resp.text or "", "final_answer", i, trace, plan)

        messages.append(_assistant_message(resp))
        for tc in resp.tool_calls:
            result = execute_tool(tc.name, tc.arguments)
            trace.append({"tool": tc.name, "arguments": tc.arguments, "result": result})
            if tc.name == "generate_schedule" and result.get("ok"):
                plan = result["result"]
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    return AgentResult(
        "I could not finish within the allowed number of steps. Please simplify the request and try again.",
        "max_iterations",
        max_iterations,
        trace,
        plan,
    )