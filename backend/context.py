from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Form
from fastapi.exceptions import RequestValidationError
from pydantic import AwareDatetime, BaseModel, ValidationError, field_validator


class EventContext(BaseModel):
    referenceTime: AwareDatetime
    timeZone: str

    @field_validator("timeZone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)

        except (ZoneInfoNotFoundError, ValueError):
            # IANA timezone is indeed the global standard!
            raise ValueError("Use a valid IANA timezone")
        return value


def image_context(
    # Form(...) reads from the form data which googleCalendar.js uses
    referenceTime: AwareDatetime = Form(...),
    timeZone: str = Form(...),
) -> EventContext:
    try:
        return EventContext(referenceTime=referenceTime, timeZone=timeZone)

    except ValidationError as error:
        errors = error.errors(include_context=False)
        for detail in errors:
            detail["loc"] = ("body", *detail["loc"])
        raise RequestValidationError(errors) from error
