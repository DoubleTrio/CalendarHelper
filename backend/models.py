from datetime import date as CalendarDate
from typing import Annotated, Literal, Optional

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from context import EventContext
from statuses import SchedulingStatus

MAX_EVENTS_PER_REQUEST = 10


class TextRequest(EventContext):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=20000)

    @field_validator("text")
    @classmethod
    def require_nonblank_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Text must not be blank")
        return text

# Means that we don't allow extra fields not defined in the model
class SchedulingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Validate LLM JSON before returning it from /text.
class EventBoundary(SchedulingOutput):
    date: Optional[CalendarDate] = None
    dateTime: Optional[AwareDatetime] = None
    timeZone: Optional[str] = None

    @model_validator(mode="after")
    def require_date_or_datetime(self):
        if (self.date is None) == (self.dateTime is None):
            raise ValueError("Use either date or dateTime")
        if self.dateTime is not None and not self.timeZone:
            raise ValueError("Timed events need an IANA timezone")
        return self


class ReminderOverride(SchedulingOutput):
    method: Literal["popup", "email"]
    minutes: int = Field(strict=True, ge=0, le=40320)


class EventReminders(SchedulingOutput):
    useDefault: Literal[False]
    overrides: list[ReminderOverride] = Field(max_length=5)


class CalendarEvent(SchedulingOutput):
    summary: str = Field(min_length=1, max_length=200)
    start: EventBoundary
    end: EventBoundary
    location: Optional[str] = Field(default=None, max_length=500)
    description: Optional[str] = Field(default=None, max_length=5000)
    recurrence: Optional[list[Annotated[str, Field(max_length=500)]]] = Field(default=None, max_length=5)
    reminders: EventReminders = Field(default_factory=lambda: EventReminders(
        useDefault=False, overrides=[ReminderOverride(method="popup", minutes=30)]
    ))

    @model_validator(mode="after")
    def require_positive_duration(self):
        if (self.start.date is None) != (self.end.date is None):
            raise ValueError("Start and end must both be dates or both datetimes")
        start = self.start.dateTime or self.start.date
        end = self.end.dateTime or self.end.date
        if end <= start:
            raise ValueError("Event end must be after start")
        return self


class TemporalWindow(SchedulingOutput):
    start: AwareDatetime
    end: AwareDatetime
    timeZone: str


class SchedulingResult(SchedulingOutput):
    status: SchedulingStatus
    events: list[CalendarEvent] = Field(max_length=MAX_EVENTS_PER_REQUEST)
    assumptions: list[Annotated[str, Field(max_length=1000)]] = Field(default_factory=list, max_length=10)
    clarifications: list[Annotated[str, Field(max_length=500)]] = Field(max_length=10)
    temporalWindow: Optional[TemporalWindow] = None

    @model_validator(mode="after")
    def require_consistent_status(self):
        if self.status == SchedulingStatus.READY and (not self.events or self.clarifications):
            raise ValueError("Ready results need events and no clarification questions")
        if self.status == SchedulingStatus.NEEDS_CLARIFICATION and (self.events or not self.clarifications):
            raise ValueError("Clarification results need questions and no events")
        if self.status == SchedulingStatus.NO_EVENT and (self.events or self.clarifications or self.temporalWindow):
            raise ValueError("No-event results must not contain events, questions, or a time window")
        return self
