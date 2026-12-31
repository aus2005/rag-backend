import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, time

from pydantic import BaseModel, EmailStr, TypeAdapter, ValidationError

from app.services.llm import ChatMessage, LLMError, LLMService

_EMAIL_ADAPTER: TypeAdapter[EmailStr] = TypeAdapter(EmailStr)
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass(frozen=True)
class BookingDetails:
    name: str
    email: str
    interview_date: date
    interview_time: time


@dataclass(frozen=True)
class BookingExtraction:
    is_booking: bool = False
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class _ExtractionPayload(BaseModel):
    is_booking: bool = False
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class BookingExtractor:
    def __init__(self, llm: LLMService) -> None:
        self._llm = llm

    async def extract(self, conversation: Sequence[ChatMessage]) -> BookingExtraction:
        transcript = "\n".join(f"{message.role}: {message.content}" for message in conversation)
        system_prompt = (
            "You extract interview booking details from a conversation. "
            f"Today's date is {date.today().isoformat()}. "
            "Reply with JSON only, in this shape: "
            '{"is_booking": bool, "name": string|null, "email": string|null, '
            '"date": "YYYY-MM-DD"|null, "time": "HH:MM"|null}. '
            "Set is_booking to true when the user wants to book or schedule an interview, "
            "even if some details are missing. Copy details exactly as the user gave them; "
            "do not invent values. Resolve relative dates such as 'tomorrow' or 'next Monday' "
            "against today's date."
        )
        try:
            raw = await self._llm.complete(
                [
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=f"{transcript}\n\nRespond with JSON only."),
                ]
            )
        except LLMError:
            return BookingExtraction()

        try:
            payload = _ExtractionPayload.model_validate_json(_strip_code_fence(raw))
        except ValidationError:
            return BookingExtraction()

        return BookingExtraction(
            is_booking=payload.is_booking,
            name=payload.name,
            email=payload.email,
            date=payload.date,
            time=payload.time,
        )


def _strip_code_fence(raw: str) -> str:
    match = _CODE_FENCE.search(raw.strip())
    if match:
        return match.group(1).strip()
    return raw.strip()


def parse_booking(extraction: BookingExtraction) -> tuple[BookingDetails | None, list[str]]:
    missing: list[str] = []

    name = (extraction.name or "").strip()
    if not name:
        missing.append("name")

    email: str | None = None
    if extraction.email:
        try:
            email = str(_EMAIL_ADAPTER.validate_python(extraction.email.strip()))
        except ValidationError:
            email = None
    if email is None:
        missing.append("email")

    interview_date: date | None = None
    if extraction.date:
        try:
            parsed = date.fromisoformat(extraction.date.strip())
        except ValueError:
            parsed = None
        if parsed is not None and parsed >= date.today():
            interview_date = parsed
    if interview_date is None:
        missing.append("date")

    interview_time: time | None = None
    if extraction.time:
        try:
            interview_time = time.fromisoformat(extraction.time.strip())
        except ValueError:
            interview_time = None
    if interview_time is None:
        missing.append("time")

    if missing or email is None or interview_date is None or interview_time is None:
        return None, missing

    return (
        BookingDetails(
            name=name,
            email=email,
            interview_date=interview_date,
            interview_time=interview_time,
        ),
        [],
    )
