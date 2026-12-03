from datetime import date

from src.scheduler import generate_schedule
from src.schemas import ExamInput, Topic

START = date(2026, 12, 1)


def topic(name, difficulty=3, confidence=3, hours=2.0):
    return Topic(name=name, subject="Python", difficulty=difficulty, confidence=confidence, estimated_hours=hours)


def exam(topics, exam_date=date(2026, 12, 8), hours_per_day=4):
    return ExamInput(start_date=START, exam_date=exam_date, hours_per_day=hours_per_day, topics=topics)


def test_no_tiny_crumb_sessions_with_default_50_minute_sessions():
    # Used to produce 0.02h and 0.01h sessions because 50 min was rounded to 0.83h.
    ts = [topic("Hard", 5, 1, 10), topic("Mid", 3, 3, 10), topic("Easy", 1, 5, 5)]
    plan = generate_schedule(exam(ts, exam_date=date(2026, 12, 3), hours_per_day=5))
    assert plan.validation.is_valid and plan.validation.scheduled_hours == 10
    assert all(s.hours >= 0.1 for s in plan.schedule.sessions)
    assert all(s.hours <= 50 / 60 + 0.02 for s in plan.schedule.sessions)


def test_no_orphan_break_after_a_tiny_session():
    plan = generate_schedule(exam([topic("A", hours=7), topic("B", hours=5)], hours_per_day=5))
    assert plan.status == "ok" and plan.validation.is_valid
    assert all(s.hours >= 0.1 for s in plan.schedule.sessions)