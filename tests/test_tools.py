from datetime import date

import pytest
from pydantic import ValidationError

from src.schemas import AvailableHoursInput, ExamInput, Schedule, StudySession, Topic
from src.tools import calculate_available_hours, validate_schedule

START = date(2026, 12, 1)
EXAM = date(2026, 12, 4)  # study days: Dec 1, 2, 3


def make_input(**kw):
    base = dict(start_date=START, exam_date=EXAM, hours_per_day=4)
    base.update(kw)
    return AvailableHoursInput(**base)


# ---- calculate_available_hours ----
def test_three_days_four_hours_is_twelve():
    r = calculate_available_hours(make_input())
    assert (r.available_days, r.hours_per_day, r.total_study_hours) == (3, 4, 12)


def test_unavailable_dates_are_excluded():
    r = calculate_available_hours(make_input(unavailable_dates=[date(2026, 12, 2)]))
    assert r.available_days == 2 and r.total_study_hours == 8
    assert r.excluded_dates == [date(2026, 12, 2)]


def test_unavailable_date_outside_range_is_ignored():
    r = calculate_available_hours(make_input(unavailable_dates=[date(2027, 1, 1)]))
    assert r.available_days == 3


def test_fractional_hours():
    assert calculate_available_hours(make_input(hours_per_day=1.5)).total_study_hours == 4.5


# ---- input validation ----
@pytest.mark.parametrize("hours", [0, -1, 17])
def test_invalid_hours_rejected(hours):
    with pytest.raises(ValidationError):
        make_input(hours_per_day=hours)


def test_exam_date_in_past_rejected():
    with pytest.raises(ValidationError):
        make_input(exam_date=date(2026, 11, 1))


def test_exam_today_rejected():
    with pytest.raises(ValidationError):
        make_input(exam_date=START)


def test_missing_required_field_rejected():
    with pytest.raises(ValidationError):
        AvailableHoursInput(hours_per_day=4)


def test_topic_bounds():
    with pytest.raises(ValidationError):
        Topic(name="Loops", subject="Python", difficulty=6, estimated_hours=2)
    with pytest.raises(ValidationError):
        Topic(name="Loops", subject="Python", difficulty=3, estimated_hours=-1)


def test_weightage_not_invented():
    t = Topic(name="Loops", subject="Python", difficulty=3, estimated_hours=2)
    assert t.weightage is None


def test_duplicate_topics_rejected():
    t = dict(name="Loops", subject="Python", difficulty=3, estimated_hours=2)
    with pytest.raises(ValidationError):
        ExamInput(start_date=START, exam_date=EXAM, hours_per_day=4, topics=[t, dict(t, name="loops")])


def test_empty_topics_rejected():
    with pytest.raises(ValidationError):
        ExamInput(start_date=START, exam_date=EXAM, hours_per_day=4, topics=[])


# ---- validate_schedule ----
def session(day, hours, **kw):
    return StudySession(date=day, subject="Python", topic="Loops", hours=hours, **kw)


def test_valid_schedule_passes():
    s = Schedule(sessions=[session(date(2026, 12, 1), 4), session(date(2026, 12, 2), 3)])
    r = validate_schedule(s, make_input())
    assert r.is_valid and r.scheduled_hours == 7 and r.available_hours == 12


def test_daily_limit_exceeded():
    s = Schedule(sessions=[session(date(2026, 12, 1), 3), session(date(2026, 12, 1), 2)])
    r = validate_schedule(s, make_input())
    assert not r.is_valid and any("daily limit" in e for e in r.errors)


def test_session_on_exam_day_rejected():
    r = validate_schedule(Schedule(sessions=[session(EXAM, 2)]), make_input())
    assert not r.is_valid and any("exam date" in e for e in r.errors)


def test_session_on_unavailable_date_rejected():
    r = validate_schedule(
        Schedule(sessions=[session(date(2026, 12, 2), 2)]),
        make_input(unavailable_dates=[date(2026, 12, 2)]),
    )
    assert not r.is_valid and any("unavailable" in e for e in r.errors)


def test_30_hours_into_10_is_invalid():
    # The impossible-schedule case: cannot fake a fit.
    c = make_input(exam_date=date(2026, 12, 3), hours_per_day=5)  # 2 days x 5h = 10h
    sessions = [session(date(2026, 12, 1), 5), session(date(2026, 12, 2), 5)]
    assert validate_schedule(Schedule(sessions=sessions), c).is_valid  # 10h fits
    over = [session(date(2026, 12, 1), 16), session(date(2026, 12, 2), 14)]  # 30h
    r = validate_schedule(Schedule(sessions=over), c)
    assert not r.is_valid and any("exceeds available" in e for e in r.errors)


def test_empty_schedule_is_valid_with_zero_hours():
    r = validate_schedule(Schedule(), make_input())
    assert r.is_valid and r.scheduled_hours == 0