from datetime import date

from src.examples import example_form, example_request
from src.scheduler import generate_schedule
from src.ui_helpers import (
    build_exam_input,
    coverage_rows,
    daily_rows,
    explanation_warnings,
    parse_dates,
    schedule_rows,
)

TODAY = date(2026, 12, 1)


def plan_for(kind):
    exam, errors = build_exam_input(example_form(kind, TODAY))
    assert errors == []
    return generate_schedule(exam).model_dump(mode="json")


def test_parse_dates():
    ok, errs = parse_dates("2026-12-02, 2026-12-03;2026-12-04")
    assert len(ok) == 3 and errs == []
    ok, errs = parse_dates("2026-12-02, tomorrow")
    assert len(ok) == 1 and "tomorrow" in errs[0]
    assert parse_dates("") == ([], [])


def test_valid_examples_build():
    for kind in ("normal", "impossible"):
        exam, errors = build_exam_input(example_form(kind, TODAY))
        assert exam is not None and errors == []


def test_blank_and_nan_rows_are_ignored_and_weightage_stays_none():
    form = example_form("normal", TODAY)
    form["topic_rows"].append(dict(subject=None, name="", difficulty=float("nan"), confidence=None,
                                   estimated_hours=None, weightage=None))
    form["topic_rows"][0]["weightage"] = float("nan")
    exam, errors = build_exam_input(form)
    assert errors == [] and len(exam.topics) == 4
    assert exam.topics[0].weightage is None


def test_invalid_input_gives_readable_errors():
    form = example_form("normal", TODAY)
    form["hours_per_day"] = -2
    form["topic_rows"][1]["difficulty"] = 9
    form["topic_rows"].append(dict(subject="Python", name="", difficulty=3, confidence=3, estimated_hours=2))
    exam, errors = build_exam_input(form)
    assert exam is None
    text = " ".join(errors)
    assert "hours_per_day" in text and "Topic row 2, difficulty" in text and "Topic row 5" in text


def test_past_exam_date_and_bad_unavailable_date_rejected():
    form = example_form("normal", TODAY)
    form["exam_date"] = date(2026, 11, 1)
    exam, errors = build_exam_input(form)
    assert exam is None and errors
    form = example_form("normal", TODAY)
    form["unavailable_text"] = "not-a-date"
    exam, errors = build_exam_input(form)
    assert exam is None and "not-a-date" in errors[0]


def test_no_topics_rejected():
    form = example_form("normal", TODAY)
    form["topic_rows"] = []
    exam, errors = build_exam_input(form)
    assert exam is None and errors


def test_impossible_example_is_30h_vs_10h():
    plan = plan_for("impossible")
    assert plan["status"] == "insufficient_time"
    assert (plan["required_hours"], plan["available_hours"], plan["extra_hours_needed"]) == (30, 10, 20)


def test_table_helpers():
    plan = plan_for("normal")
    rows = schedule_rows(plan)
    assert rows and {"Date", "Day", "Subject", "Topic", "Type", "Hours", "Break after (min)"} <= set(rows[0])
    assert len(coverage_rows(plan)) == 4
    assert round(sum(r["Study hours"] for r in daily_rows(plan)), 2) == plan["validation"]["scheduled_hours"]


def test_explanation_warnings_for_shortage():
    plan = plan_for("impossible")
    assert explanation_warnings("Everything fits nicely, good luck!", plan)  # both warnings
    good = "There is a time shortage: you need 20 extra hours."
    assert explanation_warnings(good, plan) == []
    assert explanation_warnings("anything", None) == []
    assert explanation_warnings("anything", plan_for("normal")) == []


def test_example_request_mentions_exam_date_and_topics():
    text = example_request("impossible", TODAY)
    assert "2026-12-03" in text and "Loops" in text and "weightage" in text