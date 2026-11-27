import json
from types import SimpleNamespace

import pytest

from src.agent_tools import tool_specs
from src.llm_client import OpenAICompatibleClient

FORBIDDEN = ["$ref", "$defs", "exclusiveMinimum", "exclusiveMaximum", '"default"', '"format"',
             "minLength", "maxLength", "additionalProperties", '"anyOf"']


def spec(name):
    return next(s for s in tool_specs() if s["name"] == name)


def test_schemas_use_only_portable_keywords():
    text = json.dumps(tool_specs())
    for bad in FORBIDDEN:
        assert bad not in text, bad


def test_dates_are_described_as_strings():
    props = spec("generate_schedule")["parameters"]["properties"]
    assert props["exam_date"]["type"] == "string"
    assert "YYYY-MM-DD" in props["exam_date"]["description"]


def test_optional_weightage_is_a_plain_number():
    topic = spec("prioritize_topics")["parameters"]["properties"]["topics"]["items"]
    assert topic["properties"]["weightage"]["type"] == "number"
    assert "weightage" not in topic["required"]


def test_required_fields_survive_cleaning():
    params = spec("generate_schedule")["parameters"]
    assert {"exam_date", "hours_per_day", "topics"} <= set(params["required"])


def test_provider_error_body_is_surfaced():
    class Boom(Exception):
        response = SimpleNamespace(text='{"error": {"message": "Unsupported field: foo"}}')

    def create(**kw):
        raise Boom("Error code: 400")

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(RuntimeError, match="Unsupported field: foo"):
        OpenAICompatibleClient(sdk, "m").chat([], tool_specs())