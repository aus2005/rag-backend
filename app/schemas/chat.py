import uuid
from datetime import date as date_type
from datetime import datetime
from datetime import time as time_type
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, max_length=128)
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def _message_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message must not be empty.")
        return stripped


class SourceResponse(BaseModel):
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    score: float


class BookingDetailsResponse(BaseModel):
    name: str
    email: str
    date: date_type
    time: time_type


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: Literal["chat", "booking", "booking_incomplete"]
    sources: list[SourceResponse] = Field(default_factory=list)
    booking: BookingDetailsResponse | None = None


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: str
    name: str
    email: str
    date: Annotated[date_type, Field(validation_alias="interview_date")]
    time: Annotated[time_type, Field(validation_alias="interview_time")]
    created_at: datetime
