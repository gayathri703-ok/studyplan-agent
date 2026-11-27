"""Pydantic models for StudyPlan Agent. Invalid input is rejected here."""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class Topic(BaseModel):
    name: Name
    subject: Name
    difficulty: int = Field(ge=1, le=5, description="1 = easy, 5 = very hard")
    confidence: int = Field(default=3, ge=1, le=5, description="1 = not confident, 5 = very confident")
    estimated_hours: float = Field(gt=0, le=200, description="Hours needed to study this topic once")
    # Optional on purpose: if the user gives no marks weightage, we never invent one.
    weightage: Optional[float] = Field(default=None, ge=0, le=100, description="Exam marks weightage (%)")


class AvailableHoursInput(BaseModel):
    start_date: date = Field(default_factory=date.today)
    exam_date: date
    hours_per_day: float = Field(gt=0, le=16)
    unavailable_dates: list[date] = Field(default_factory=list)

    @model_validator(mode="after")
    def _exam_after_start(self):
        # The exam day itself is not a study day, so exam_date must be after start_date.
        if self.exam_date <= self.start_date:
            raise ValueError("exam_date must be after start_date (exam date is in the past or today)")
        return self


class AvailableHoursResult(BaseModel):
    available_days: int
    hours_per_day: float
    total_study_hours: float
    excluded_dates: list[date] = Field(default_factory=list)
    study_dates: list[date] = Field(default_factory=list)


class ExamInput(AvailableHoursInput):
    topics: list[Topic] = Field(min_length=1)
    session_minutes: int = Field(default=50, ge=15, le=180)
    break_minutes: int = Field(default=10, ge=0, le=60)
    revision_fraction: float = Field(default=0.2, ge=0, le=0.5, description="Share of time reserved for revision")

    @field_validator("topics")
    @classmethod
    def _unique_topics(cls, topics: list[Topic]):
        seen = set()
        for t in topics:
            key = (t.subject.lower(), t.name.lower())
            if key in seen:
                raise ValueError(f"duplicate topic: {t.subject} / {t.name}")
            seen.add(key)
        return topics


class StudySession(BaseModel):
    date: date
    subject: Name
    topic: Name
    kind: Literal["study", "revision"] = "study"
    hours: float = Field(gt=0, le=16)
    # Break taken after this session. Not counted as study hours.
    break_after_minutes: int = Field(default=0, ge=0, le=60)


class Schedule(BaseModel):
    sessions: list[StudySession] = Field(default_factory=list)


class ValidationResult(BaseModel):
    is_valid: bool
    errors: list[str] = Field(default_factory=list)
    scheduled_hours: float
    available_hours: float


class PrioritizedTopic(BaseModel):
    topic: Topic
    score: float
    rank: int


class PriorityResult(BaseModel):
    ranked: list[PrioritizedTopic]
    assumptions: list[str] = Field(default_factory=list)


class TopicCoverage(BaseModel):
    subject: str
    topic: str
    required_hours: float
    planned_hours: float
    status: Literal["full", "partial", "dropped"]


class PlanResult(BaseModel):
    status: Literal["ok", "insufficient_time"]
    schedule: Schedule
    required_hours: float
    available_hours: float
    extra_hours_needed: float
    high_priority_topics: list[str]
    coverage: list[TopicCoverage]
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    validation: ValidationResult