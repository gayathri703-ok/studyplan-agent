"""Example inputs for the UI and the demos."""
from __future__ import annotations

from datetime import date, timedelta


def _row(subject, name, difficulty, confidence, hours, weightage=None):
    return dict(subject=subject, name=name, difficulty=difficulty, confidence=confidence,
                estimated_hours=hours, weightage=weightage)


def example_form(kind: str, today: date) -> dict:
    """kind: 'normal' (fits) or 'impossible' (30h needed, 10h available)."""
    if kind == "impossible":
        return dict(
            start_date=today,
            exam_date=today + timedelta(days=2),
            hours_per_day=5.0,
            session_minutes=50,
            break_minutes=10,
            revision_fraction=0.2,
            unavailable_text="",
            topic_rows=[
                _row("Python", "APIs and backend basics", 5, 1, 10.0),
                _row("Python", "Functions", 3, 3, 10.0),
                _row("Python", "Loops", 1, 5, 5.0),
            ],
        )
    return dict(
        start_date=today,
        exam_date=today + timedelta(days=10),
        hours_per_day=3.0,
        session_minutes=50,
        break_minutes=10,
        revision_fraction=0.2,
        unavailable_text="",
        topic_rows=[
            _row("Python", "Loops", 2, 4, 3.0),
            _row("Python", "Functions", 3, 3, 4.0),
            _row("Python", "File handling", 4, 2, 5.0),
            _row("Python", "APIs and backend basics", 5, 1, 8.0),
        ],
    )


def example_request(kind: str, today: date) -> str:
    """The same example written as a chat message for the agent."""
    f = example_form(kind, today)
    lines = [
        f"My Python exam is on {f['exam_date'].isoformat()}. I can study {f['hours_per_day']:g} hours per day.",
        "Topics (all Python):",
    ]
    for r in f["topic_rows"]:
        lines.append(f"- {r['name']}: difficulty {r['difficulty']}, confidence {r['confidence']}, "
                     f"about {r['estimated_hours']:g} hours")
    lines.append("I have no marks weightage information. Please make my study plan.")
    return "\n".join(lines)