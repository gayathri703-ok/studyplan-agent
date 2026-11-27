"""Tool registry for the agent: JSON schemas shown to the LLM + safe execution.

execute_tool() never raises. Every failure comes back as a controlled error
dict, so the LLM can read it and recover (fix the input, or tell the user).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from .scheduler import generate_schedule, prioritize_topics
from .schemas import AvailableHoursInput, ExamInput, Schedule, Topic
from .tools import calculate_available_hours, validate_schedule


class PrioritizeInput(BaseModel):
    topics: list[Topic] = Field(min_length=1)


class ValidateScheduleInput(BaseModel):
    schedule: Schedule
    constraints: AvailableHoursInput


@dataclass
class ToolDef:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[Any], BaseModel]


TOOLS: dict[str, ToolDef] = {
    t.name: t
    for t in [
        ToolDef(
            "calculate_available_hours",
            "Calculate how many study days and total study hours exist between start_date and the day "
            "before exam_date, minus unavailable dates. Use this to know the real time budget.",
            AvailableHoursInput,
            calculate_available_hours,
        ),
        ToolDef(
            "prioritize_topics",
            "Rank topics by difficulty, low confidence and (only if provided) weightage. "
            "Returns the ranking and any assumptions made.",
            PrioritizeInput,
            lambda a: prioritize_topics(a.topics),
        ),
        ToolDef(
            "generate_schedule",
            "Generate the full study schedule (sessions, breaks, revision) from the student's exam input. "
            "If the topics do not fit in the available time, returns status 'insufficient_time' with a "
            "reduced-scope plan, extra_hours_needed and warnings.",
            ExamInput,
            generate_schedule,
        ),
        ToolDef(
            "validate_schedule",
            "Check a schedule against the real constraints (daily limit, exam date, unavailable dates, "
            "total available hours). Returns is_valid and a list of errors.",
            ValidateScheduleInput,
            lambda a: validate_schedule(a.schedule, a.constraints),
        ),
    ]
}


def _inline_refs(schema: dict) -> dict:
    """Many providers choke on $ref/$defs, so inline them and drop noisy titles."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                target = walk(defs[node["$ref"].split("/")[-1]])
                extra = {k: walk(v) for k, v in node.items() if k != "$ref"}
                return {**target, **extra}
            return {
                k: walk(v)
                for k, v in node.items()
                if k != "$defs" and not (k == "title" and isinstance(v, str))
            }
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


_UNSUPPORTED_KEYS = {
    "$defs", "exclusiveMinimum", "exclusiveMaximum", "default",
    "minLength", "maxLength", "additionalProperties",
}


def _clean(node):
    """Reduce a pydantic JSON schema to the portable subset that providers like Gemini accept.

    Validation still happens in pydantic when the tool is executed, so dropping
    constraint keywords here only loses hints, not safety.
    """
    if isinstance(node, list):
        return [_clean(x) for x in node]
    if not isinstance(node, dict):
        return node

    out = {}
    for k, v in node.items():
        if k in _UNSUPPORTED_KEYS or (k == "title" and isinstance(v, str)):
            continue
        if k == "properties" and isinstance(v, dict):  # keys here are field names, not keywords
            out[k] = {name: _clean(sub) for name, sub in v.items()}
        else:
            out[k] = _clean(v)

    # Optional[X] is emitted as anyOf [X, null]. Use plain X instead.
    any_of = out.get("anyOf")
    if isinstance(any_of, list) and len(any_of) == 2:
        non_null = [x for x in any_of if x.get("type") != "null"]
        if len(non_null) == 1:
            out.pop("anyOf")
            out = {**out, **non_null[0]}

    # format: date is not accepted everywhere. Say it in the description instead.
    if out.get("format") == "date":
        out.pop("format")
        out["description"] = (out.get("description", "") + " Date in YYYY-MM-DD format.").strip()
    return out


def tool_specs() -> list[dict]:
    """Provider-neutral tool definitions: name, description, JSON-schema parameters."""
    return [
        {
            "name": t.name,
            "description": t.description,
            "parameters": _clean(_inline_refs(t.input_model.model_json_schema())),
        }
        for t in TOOLS.values()
    ]


def _error(error_type: str, message: str, details: list | None = None) -> dict:
    out = {"ok": False, "error_type": error_type, "message": message}
    if details:
        out["details"] = details
    return out


def execute_tool(name: str, arguments: Any) -> dict:
    tool = TOOLS.get(name)
    if tool is None:
        return _error("unknown_tool", f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}.")
    if not isinstance(arguments, dict):
        return _error("invalid_input", "Tool arguments must be a valid JSON object.")

    try:
        args = tool.input_model.model_validate(arguments)
    except ValidationError as e:
        details = [
            {"field": ".".join(str(p) for p in err["loc"]) or "input", "message": err["msg"]}
            for err in e.errors(include_url=False, include_context=False, include_input=False)
        ]
        return _error("invalid_input", "The tool input was rejected. Fix these fields or ask the user.", details)

    try:
        result = tool.fn(args)
    except Exception as e:  # tool bug or unexpected failure: report, never crash the loop
        return _error("tool_failure", f"{type(e).__name__}: {e}")

    return {"ok": True, "result": result.model_dump(mode="json")}