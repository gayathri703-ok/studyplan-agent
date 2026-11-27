from datetime import date

from src.scheduler import generate_schedule, prioritize_topics
from src.schemas import ExamInput, Topic

START = date(2026, 12, 1)


def topic(name, difficulty=3, confidence=3, hours=2.0, weightage=None, subject="Python"):
    return Topic(name=name, subject=subject, difficulty=difficulty, confidence=confidence,
                 estimated_hours=hours, weightage=weightage)


def exam(topics, exam_date=date(2026, 12, 8), hours_per_day=4, **kw):
    return ExamInput(start_date=START, exam_date=exam_date, hours_per_day=hours_per_day, topics=topics, **kw)


# ---------- prioritize_topics ----------
def test_harder_and_less_confident_ranks_first():
    r = prioritize_topics([topic("Easy", 1, 5), topic("Hard", 5, 1), topic("Mid", 3, 3)])
    assert [p.topic.name for p in r.ranked] == ["Hard", "Mid", "Easy"]
    assert [p.rank for p in r.ranked] == [1, 2, 3]


def test_no_weightage_is_not_invented():
    r = prioritize_topics([topic("A"), topic("B")])
    assert any("No marks weightage" in a for a in r.assumptions)
    assert all(p.topic.weightage is None for p in r.ranked)  # inputs untouched


def test_weightage_breaks_ties():
    r = prioritize_topics([topic("Low", weightage=5), topic("High", weightage=40)])
    assert r.ranked[0].topic.name == "High"


def test_missing_weightage_shows_assumption():
    r = prioritize_topics([topic("A", weightage=10), topic("B", weightage=30), topic("C")])
    assert any("Weightage missing for: C" in a for a in r.assumptions)


def test_ranking_is_deterministic():
    ts = [topic("B"), topic("A"), topic("C")]
    first = [p.topic.name for p in prioritize_topics(ts).ranked]
    assert first == [p.topic.name for p in prioritize_topics(list(reversed(ts))).ranked]


# ---------- generate_schedule: fits ----------
def test_schedule_fits_and_validates():
    plan = generate_schedule(exam([topic("A", hours=4), topic("B", hours=4)]))
    assert plan.status == "ok"
    assert plan.validation.is_valid
    assert plan.required_hours == 9.6  # 8h study + 20% revision
    assert plan.validation.scheduled_hours == 9.6
    assert plan.extra_hours_needed == 0
    assert all(c.status == "full" for c in plan.coverage)


def test_exact_fit_is_ok():
    # 2 study days x 5h = 10h; one topic 10 / 1.2 study hours + revision = 10h
    plan = generate_schedule(exam([topic("A", hours=10 / 1.2)], exam_date=date(2026, 12, 3), hours_per_day=5))
    assert plan.status == "ok" and plan.validation.is_valid


def test_daily_limit_and_session_length_respected():
    plan = generate_schedule(exam([topic("A", hours=10)], session_minutes=60))
    per_day = {}
    for s in plan.schedule.sessions:
        assert s.hours <= 1.0 + 1e-9
        per_day[s.date] = per_day.get(s.date, 0) + s.hours
    assert all(h <= 4 + 1e-9 for h in per_day.values())


def test_breaks_between_sessions_but_not_after_last_of_day():
    plan = generate_schedule(exam([topic("A", hours=6)], break_minutes=10))
    by_day = {}
    for s in plan.schedule.sessions:
        by_day.setdefault(s.date, []).append(s)
    for sessions in by_day.values():
        assert sessions[-1].break_after_minutes == 0
        assert all(s.break_after_minutes == 10 for s in sessions[:-1])


def test_revision_comes_after_study():
    plan = generate_schedule(exam([topic("A", hours=4), topic("B", hours=4)]))
    kinds = [s.kind for s in plan.schedule.sessions]
    first_rev = kinds.index("revision")
    assert "study" not in kinds[first_rev:]


def test_hardest_topic_scheduled_first():
    plan = generate_schedule(exam([topic("Easy", 1, 5, 3), topic("Hard", 5, 1, 3)]))
    assert plan.schedule.sessions[0].topic == "Hard"


def test_unavailable_dates_not_used():
    skip = date(2026, 12, 3)
    plan = generate_schedule(exam([topic("A", hours=4)], unavailable_dates=[skip]))
    assert all(s.date != skip for s in plan.schedule.sessions)
    assert plan.validation.is_valid


def test_no_revision_when_fraction_zero():
    plan = generate_schedule(exam([topic("A", hours=4)], revision_fraction=0))
    assert all(s.kind == "study" for s in plan.schedule.sessions)


# ---------- impossible schedule ----------
def impossible():
    # 2 study days x 5h = 10h available. Needs (10 + 10 + 5) * 1.2 = 30h.
    ts = [topic("Hard", 5, 1, 10), topic("Mid", 3, 3, 10), topic("Easy", 1, 5, 5)]
    return generate_schedule(exam(ts, exam_date=date(2026, 12, 3), hours_per_day=5))


def test_30_hours_into_10_is_not_faked():
    plan = impossible()
    assert plan.status == "insufficient_time"
    assert plan.required_hours == 30
    assert plan.available_hours == 10
    assert plan.extra_hours_needed == 20
    assert plan.validation.is_valid
    assert plan.validation.scheduled_hours <= 10


def test_impossible_plan_keeps_high_priority_and_reports_gaps():
    plan = impossible()
    status = {c.topic: c.status for c in plan.coverage}
    assert status["Hard"] in ("full", "partial")
    assert status["Easy"] == "dropped"
    assert plan.high_priority_topics[0] == "Python: Hard"
    assert any("Time shortage" in w for w in plan.warnings)
    assert any("Not covered" in w for w in plan.warnings)


def test_partial_topic_gets_remaining_time():
    # 10h available, first topic needs 6h, second needs 9.6h -> second is partial with 4h.
    ts = [topic("First", 5, 1, 5), topic("Second", 3, 3, 8)]
    plan = generate_schedule(exam(ts, exam_date=date(2026, 12, 3), hours_per_day=5))
    cov = {c.topic: c for c in plan.coverage}
    assert cov["First"].status == "full"
    assert cov["Second"].status == "partial"
    assert cov["Second"].planned_hours == 4.0
    assert plan.validation.scheduled_hours == 10