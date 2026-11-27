"""Deterministic tools. No LLM here: all calculation happens in plain Python."""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

from .schemas import (
    AvailableHoursInput,
    AvailableHoursResult,
    Schedule,
    ValidationResult,
)

EPS = 1e-9  # float tolerance


def calculate_available_hours(inp: AvailableHoursInput) -> AvailableHoursResult:
    """Study days = start_date .. day before exam_date, minus unavailable dates."""
    unavailable = set(inp.unavailable_dates)
    study_dates, excluded = [], []

    day = inp.start_date
    while day < inp.exam_date:
        (excluded if day in unavailable else study_dates).append(day)
        day += timedelta(days=1)

    return AvailableHoursResult(
        available_days=len(study_dates),
        hours_per_day=inp.hours_per_day,
        total_study_hours=round(len(study_dates) * inp.hours_per_day, 2),
        excluded_dates=excluded,
        study_dates=study_dates,
    )


def validate_schedule(schedule: Schedule, constraints: AvailableHoursInput) -> ValidationResult:
    """Check a schedule against the real constraints. Never trust a generated plan blindly."""
    available = calculate_available_hours(constraints)
    allowed_dates = set(available.study_dates)
    errors: list[str] = []
    per_day: dict = defaultdict(float)

    for s in schedule.sessions:
        if s.date >= constraints.exam_date:
            errors.append(f"{s.date}: session on or after exam date")
        elif s.date < constraints.start_date:
            errors.append(f"{s.date}: session before start date")
        elif s.date not in allowed_dates:
            errors.append(f"{s.date}: session on an unavailable date")
        per_day[s.date] += s.hours

    for day, hours in sorted(per_day.items()):
        if hours > constraints.hours_per_day + EPS:
            errors.append(f"{day}: {hours:g}h scheduled, daily limit is {constraints.hours_per_day:g}h")

    scheduled = round(sum(per_day.values()), 2)
    if scheduled > available.total_study_hours + EPS:
        errors.append(f"total scheduled {scheduled:g}h exceeds available {available.total_study_hours:g}h")

    return ValidationResult(
        is_valid=not errors,
        errors=errors,
        scheduled_hours=scheduled,
        available_hours=available.total_study_hours,
    )