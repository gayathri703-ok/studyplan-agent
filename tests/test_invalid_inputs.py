from datetime import date

import pytest
from pydantic import ValidationError

from src.scheduler import generate_schedule
from src.schemas import ExamInput

T = dict(name="Loops", subject="Python", difficulty=3, estimated_hours=2)


def build(**kw):
    base = dict(start_date=date(2026, 12, 1), exam_date=date(2026, 12, 8), hours_per_day=4, topics=[T])
    base.update(kw)
    return ExamInput(**base)


@pytest.mark.parametrize("kw", [
    dict(hours_per_day=0),
    dict(hours_per_day=-2),
    dict(exam_date=date(2026, 11, 1)),
    dict(revision_fraction=-0.1),
    dict(revision_fraction=0.9),
    dict(break_minutes=-5),
    dict(break_minutes=120),
    dict(session_minutes=5),
    dict(topics=[]),
    dict(topics=[dict(T, difficulty=0)]),
    dict(topics=[dict(T, confidence=9)]),
    dict(topics=[dict(T, estimated_hours=0)]),
    dict(topics=[dict(T, weightage=150)]),
    dict(topics=[dict(T, name="   ")]),
])
def test_invalid_exam_input_rejected(kw):
    with pytest.raises(ValidationError):
        build(**kw)


def test_one_study_day_still_works():
    plan = generate_schedule(build(exam_date=date(2026, 12, 2), hours_per_day=2, topics=[dict(T, estimated_hours=1)]))
    assert plan.status == "ok" and plan.validation.is_valid


def test_every_day_unavailable_gives_zero_hours_plan():
    plan = generate_schedule(build(exam_date=date(2026, 12, 3),
                                   unavailable_dates=[date(2026, 12, 1), date(2026, 12, 2)]))
    assert plan.available_hours == 0
    assert plan.status == "insufficient_time"
    assert plan.schedule.sessions == []
    assert all(c.status == "dropped" for c in plan.coverage)