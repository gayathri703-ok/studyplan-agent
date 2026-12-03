"""Topic prioritization and schedule generation. Pure Python, no LLM."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from .schemas import (
    ExamInput,
    PlanResult,
    PrioritizedTopic,
    PriorityResult,
    Schedule,
    StudySession,
    Topic,
    TopicCoverage,
)
from .tools import EPS, calculate_available_hours, validate_schedule

MIN_PARTIAL_HOURS = 0.25  # a partial topic smaller than this is dropped instead
MIN_SLIVER_HOURS = 0.01  # amounts below this (36 seconds) are rounding dust


def _label(subject: str, topic: str) -> str:
    return f"{subject}: {topic}"


def prioritize_topics(topics: list[Topic]) -> PriorityResult:
    """Rank topics. Higher score = study earlier.

    score = difficulty and low confidence (and weightage, only if the user gave it).
    Exam proximity is the same for every topic, so it does not change the ranking;
    it limits how much time exists, which generate_schedule handles.
    """
    assumptions: list[str] = []
    provided = [t.weightage for t in topics if t.weightage is not None]
    max_w = max(provided) if provided else 0
    use_weight = max_w > 0
    default_w = statistics.median(provided) if use_weight else 0

    if not use_weight:
        assumptions.append(
            "No marks weightage was provided, so ranking uses difficulty and confidence only. "
            "No weightage was assumed."
        )
    else:
        missing = [t.name for t in topics if t.weightage is None]
        if missing:
            assumptions.append(
                f"Weightage missing for: {', '.join(missing)}. "
                f"Assumed the median of the provided values ({default_w:g}%)."
            )

    scored = []
    for t in topics:
        difficulty = t.difficulty / 5
        gap = (5 - t.confidence) / 4  # confidence 1 -> 1.0, confidence 5 -> 0.0
        if use_weight:
            w = (t.weightage if t.weightage is not None else default_w) / max_w
            score = 0.4 * difficulty + 0.4 * gap + 0.2 * w
        else:
            score = 0.5 * difficulty + 0.5 * gap
        scored.append((round(score, 4), t))

    # Deterministic order: score, then difficulty, then name.
    scored.sort(key=lambda x: (-x[0], -x[1].difficulty, x[1].subject.lower(), x[1].name.lower()))
    ranked = [PrioritizedTopic(topic=t, score=s, rank=i + 1) for i, (s, t) in enumerate(scored)]
    return PriorityResult(ranked=ranked, assumptions=assumptions)


def generate_schedule(exam: ExamInput) -> PlanResult:
    """Build a schedule. If the topics do not fit, return a reduced-scope plan instead of faking a fit."""
    avail = calculate_available_hours(exam)
    prio = prioritize_topics(exam.topics)
    rf = exam.revision_fraction
    available = avail.total_study_hours

    assumptions = list(prio.assumptions)
    assumptions.append(f"Revision time = {rf:g} x study time for each topic (study once, then revise).")

    required_by_topic = {id(p): round(p.topic.estimated_hours * (1 + rf), 2) for p in prio.ranked}
    required_total = round(sum(required_by_topic.values()), 2)
    fits = required_total <= available + EPS

    # Decide how many hours each topic gets (full / partial / dropped).
    planned: list[tuple[PrioritizedTopic, float, str]] = []
    remaining = available
    for p in prio.ranked:
        need = required_by_topic[id(p)]
        if fits:
            planned.append((p, need, "full"))
        elif need <= remaining + EPS:
            planned.append((p, need, "full"))
            remaining = round(remaining - need, 2)
        elif remaining >= MIN_PARTIAL_HOURS:
            planned.append((p, round(remaining, 2), "partial"))
            remaining = 0.0
        else:
            planned.append((p, 0.0, "dropped"))

    # Blocks: all study first (priority order), then revision (priority order).
    study_blocks, revision_blocks = [], []
    for p, hours, status in planned:
        if hours <= 0:
            continue
        study = round(hours / (1 + rf), 2)
        revision = round(hours - study, 2)
        if study > 0:
            study_blocks.append((p.topic, "study", study))
        if revision > 0:
            revision_blocks.append((p.topic, "revision", revision))

    # Fill days in order, splitting into sessions no longer than session_minutes.
    session_h = exam.session_minutes / 60
    days = list(avail.study_dates)
    day_idx, cap = 0, exam.hours_per_day
    raw: list[dict] = []
    leftover = 0.0
    for topic, kind, hours in study_blocks + revision_blocks:
        rem = hours
        while rem >= MIN_SLIVER_HOURS:  # anything smaller is rounding dust, not a session
            if day_idx >= len(days):
                leftover += rem
                break
            chunk = round(min(rem, session_h, cap), 4)
            if chunk < MIN_SLIVER_HOURS:  # day is effectively full
                day_idx += 1
                cap = exam.hours_per_day
                continue
            # Absorb a tiny sliver of the day into this session instead of leaving a useless crumb.
            if rem > chunk and round(cap - chunk, 4) < MIN_SLIVER_HOURS:
                chunk = round(min(rem, cap), 4)
            raw.append(dict(date=days[day_idx], subject=topic.subject, topic=topic.name, kind=kind, hours=chunk))
            rem = round(rem - chunk, 4)
            cap = round(cap - chunk, 4)
            if cap < MIN_SLIVER_HOURS:
                day_idx += 1
                cap = exam.hours_per_day

    # Breaks: after every session except the last one of each day.
    last_of_day = {}
    for i, s in enumerate(raw):
        last_of_day[s["date"]] = i
    sessions = [
        StudySession(**s, break_after_minutes=0 if last_of_day[s["date"]] == i else exam.break_minutes)
        for i, s in enumerate(raw)
    ]
    schedule = Schedule(sessions=sessions)

    # Coverage report.
    per_topic = defaultdict(float)
    for s in sessions:
        per_topic[(s.subject, s.topic)] += s.hours
    coverage = []
    for p, hours, status in planned:
        key = (p.topic.subject, p.topic.name)
        coverage.append(
            TopicCoverage(
                subject=p.topic.subject,
                topic=p.topic.name,
                required_hours=required_by_topic[id(p)],
                planned_hours=round(per_topic.get(key, 0.0), 2),
                status=status,
            )
        )

    warnings: list[str] = []
    extra_needed = 0.0 if fits else round(required_total - available, 2)
    if not fits:
        warnings.append(
            f"Time shortage: {required_total:g}h needed but only {available:g}h available. "
            f"About {extra_needed:g}h more is needed to cover everything."
        )
        partial = [c for c in coverage if c.status == "partial"]
        dropped = [c for c in coverage if c.status == "dropped"]
        if partial:
            warnings.append("Only partly covered: " + ", ".join(_label(c.subject, c.topic) for c in partial))
        if dropped:
            warnings.append("Not covered (lowest priority): " + ", ".join(_label(c.subject, c.topic) for c in dropped))
    if leftover >= MIN_SLIVER_HOURS:
        warnings.append(f"Internal warning: {leftover:g}h could not be placed.")

    high_priority = [_label(p.topic.subject, p.topic.name) for p in prio.ranked[: min(3, len(prio.ranked))]]
    validation = validate_schedule(schedule, exam)
    if not validation.is_valid:
        warnings.extend(f"Validation: {e}" for e in validation.errors)

    return PlanResult(
        status="ok" if fits else "insufficient_time",
        schedule=schedule,
        required_hours=required_total,
        available_hours=available,
        extra_hours_needed=extra_needed,
        high_priority_topics=high_priority,
        coverage=coverage,
        warnings=warnings,
        assumptions=assumptions,
        validation=validation,
    )