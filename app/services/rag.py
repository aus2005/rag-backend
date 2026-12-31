import uuid
from dataclasses import dataclass
from typing import Literal

from app.core.config import Settings
from app.repositories.bookings import BookingRepository
from app.services.booking import (
    BookingDetails,
    BookingExtraction,
    BookingExtractor,
    parse_booking,
)
from app.services.chat_memory import ChatMemory
from app.services.embeddings import EmbeddingService
from app.services.llm import ChatMessage, LLMService
from app.services.vector_store import VectorStore

Intent = Literal["chat", "booking", "booking_incomplete"]


@dataclass(frozen=True)
class Source:
    document_id: uuid.UUID
    filename: str
    chunk_index: int
    score: float


@dataclass(frozen=True)
class ChatResult:
    session_id: str
    reply: str
    intent: Intent
    sources: tuple[Source, ...]
    booking: BookingDetails | None


class RAGService:
    def __init__(
        self,
        *,
        llm: LLMService,
        embeddings: EmbeddingService,
        vectors: VectorStore,
        memory: ChatMemory,
        bookings: BookingRepository,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._embeddings = embeddings
        self._vectors = vectors
        self._memory = memory
        self._bookings = bookings
        self._settings = settings
        self._extractor = BookingExtractor(llm)

    async def answer(self, session_id: str | None, message: str) -> ChatResult:
        resolved_session_id = session_id or str(uuid.uuid4())
        history = await self._memory.get_history(resolved_session_id)
        user_message = ChatMessage(role="user", content=message)

        extraction = await self._extractor.extract([*history, user_message])
        if extraction.is_booking:
            return await self._handle_booking(resolved_session_id, user_message, extraction)

        recent_questions = [item.content for item in history if item.role == "user"][-2:]
        retrieval_query = " ".join([*recent_questions, message])
        query_vector = await self._embeddings.embed_query(retrieval_query)
        hits = await self._vectors.search(
            query_vector,
            limit=self._settings.retrieval_top_k,
            score_threshold=self._settings.retrieval_score_threshold,
        )
        context = "\n\n".join(
            f"[{index + 1}] ({hit.filename}) {hit.text}" for index, hit in enumerate(hits)
        )
        system_prompt = (
            "You are a helpful assistant answering questions using uploaded documents. "
            "Answer based only on the context below. If the context does not contain the "
            "answer, say that the information is not available in the uploaded documents "
            "instead of guessing.\n\n"
            f"Context:\n{context or '(no relevant context found)'}"
        )
        reply = await self._llm.complete(
            [ChatMessage(role="system", content=system_prompt), *history, user_message]
        )
        await self._remember(resolved_session_id, user_message, reply)
        sources = tuple(
            Source(
                document_id=hit.document_id,
                filename=hit.filename,
                chunk_index=hit.chunk_index,
                score=hit.score,
            )
            for hit in hits
        )
        return ChatResult(
            session_id=resolved_session_id,
            reply=reply,
            intent="chat",
            sources=sources,
            booking=None,
        )

    async def _handle_booking(
        self,
        session_id: str,
        user_message: ChatMessage,
        extraction: BookingExtraction,
    ) -> ChatResult:
        details, missing = parse_booking(extraction)
        if details is None:
            reply = _missing_reply(missing)
            await self._remember(session_id, user_message, reply)
            return ChatResult(
                session_id=session_id,
                reply=reply,
                intent="booking_incomplete",
                sources=(),
                booking=None,
            )

        await self._bookings.create(
            session_id=session_id,
            name=details.name,
            email=details.email,
            interview_date=details.interview_date,
            interview_time=details.interview_time,
        )
        reply = (
            f"Thanks, {details.name}. Your interview is booked for "
            f"{details.interview_date.isoformat()} at {details.interview_time.strftime('%H:%M')}. "
            f"We have recorded {details.email} as your contact email."
        )
        await self._remember(session_id, user_message, reply)
        return ChatResult(
            session_id=session_id,
            reply=reply,
            intent="booking",
            sources=(),
            booking=details,
        )

    async def clear(self, session_id: str) -> None:
        await self._memory.clear(session_id)

    async def _remember(self, session_id: str, user_message: ChatMessage, reply: str) -> None:
        await self._memory.append(
            session_id,
            [user_message, ChatMessage(role="assistant", content=reply)],
        )


def _missing_reply(missing: list[str]) -> str:
    if len(missing) == 4:
        return (
            "I can book an interview for you. "
            "Please share your name, email address, preferred date, and time."
        )
    fields = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
    return f"I can book that interview for you. I still need your {fields}."
