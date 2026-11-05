from pydantic import ConfigDict, Field, field_validator

from context import EventContext


class TextRequest(EventContext):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=20000)

    @field_validator("text")
    @classmethod
    def require_nonblank_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Text must not be blank")
        return text
