"""UI helper functions. Plain Python, so they can be unit tested without Streamlit."""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from datetime import date

from pydantic import ValidationError

from .schemas import ExamInput

TOPIC_FIELDS = ("subject", "name", "difficulty", "confidence", "estimated_hours", "weightage")


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


def parse_dates(text: str) -> tuple[list[date], list[str]]:
    dates, errors = [], []
    for part in re.split(r"[,\s;]+", (text or "").strip()):
        if not part:
            continue
        try:
            dates.append(date.fromisoformat(part))
        except ValueError:
            errors.append(f"Unavailable date '{part}' is not a valid YYYY-MM-DD date.")
    return dates, errors


def _format_validation_error(e: ValidationError) -> list[str]:
    out = []
    for err in e.errors(include_url=False, include_context=False, include_input=False):
        loc = list(err["loc"])
        if loc and loc[0] == "topics" and len(loc) > 1 and isinstance(loc[1], int):
            field = ".".join(str(x) for x in loc[2:]) or "topic"
            out.append(f"Topic row {loc[1] + 1}, {field}: {err['msg']}")
        else:
            out.append(f"{'.'.join(str(x) for x in loc) or 'input'}: {err['msg']}")
    return out


def build_exam_input(form: dict) -> tuple[ExamInput | None, list[str]]:
    """Turn raw UI values into a validated ExamInput. Returns (exam, errors)."""
    unavailable, errors = parse_dates(form.get("unavailable_text", ""))

    topics = []
    for row in form.get("topic_rows") or []:
        if all(_blank(row.get(k)) for k in TOPIC_FIELDS):
            continue  # ignore fully empty rows
        topics.append({k: (row[k].strip() if isinstance(row[k], str) else row[k])
                       for k in TOPIC_FIELDS if not _blank(row.get(k))})

    try:
        exam = ExamInput(
            start_date=form.get("start_date"),
            exam_date=form.get("exam_date"),
            hours_per_day=form.get("hours_per_day"),
            unavailable_dates=unavailable,
            topics=topics,
            session_minutes=form.get("session_minutes", 50),
            break_minutes=form.get("break_minutes", 10),
            revision_fraction=form.get("revision_fraction", 0.2),
        )
    except ValidationError as e:
        return None, errors + _format_validation_error(e)
    if errors:
        return None, errors
    return exam, []


def schedule_rows(plan: dict) -> list[dict]:
    rows = []
    for s in plan["schedule"]["sessions"]:
        rows.append({
            "Date": s["date"],
            "Day": date.fromisoformat(s["date"]).strftime("%a"),
            "Subject": s["subject"],
            "Topic": s["topic"],
            "Type": s["kind"].capitalize(),
            "Hours": round(s["hours"], 2),
            "Break after (min)": s["break_after_minutes"],
        })
    return rows


def coverage_rows(plan: dict) -> list[dict]:
    return [{
        "Subject": c["subject"],
        "Topic": c["topic"],
        "Required (h)": c["required_hours"],
        "Planned (h)": c["planned_hours"],
        "Status": c["status"].capitalize(),
    } for c in plan["coverage"]]


def daily_rows(plan: dict) -> list[dict]:
    totals: OrderedDict[str, float] = OrderedDict()
    for s in plan["schedule"]["sessions"]:
        totals[s["date"]] = totals.get(s["date"], 0) + s["hours"]  # round only at the end
    return [{"Date": d, "Day": date.fromisoformat(d).strftime("%a"), "Study hours": round(h, 2)}
            for d, h in totals.items()]


_SHORTAGE_WORDS = ("shortage", "not enough", "insufficient", "extra hours", "additional hours",
                   "more hours", "cannot fit", "can't fit", "does not fit", "won't fit", "not fit")


def explanation_warnings(text: str, plan: dict | None) -> list[str]:
    """Cheap safety net: if the plan has a time shortage, the LLM's explanation must say so.

    This is a heuristic, not a proof. The plan shown beside the text always comes from the tool.
    """
    if not plan or plan.get("status") != "insufficient_time":
        return []
    text = text or ""
    out = []
    if not any(w in text.lower() for w in _SHORTAGE_WORDS):
        out.append("The plan has a time shortage, but the explanation does not clearly say so. "
                   "Trust the tool result shown below.")
    extra = plan["extra_hours_needed"]
    if f"{extra:g}" not in text:
        out.append(f"The explanation does not mention the exact extra hours needed ({extra:g}h). "
                   "Trust the tool result shown below.")
    return out