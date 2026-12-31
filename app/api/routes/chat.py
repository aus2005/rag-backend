from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_rag_service
from app.schemas.chat import (
    BookingDetailsResponse,
    ChatRequest,
    ChatResponse,
    SourceResponse,
)
from app.services.rag import RAGService

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> ChatResponse:
    result = await service.answer(payload.session_id, payload.message)
    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        intent=result.intent,
        sources=[
            SourceResponse(
                document_id=source.document_id,
                filename=source.filename,
                chunk_index=source.chunk_index,
                score=source.score,
            )
            for source in result.sources
        ],
        booking=(
            BookingDetailsResponse(
                name=result.booking.name,
                email=result.booking.email,
                date=result.booking.interview_date,
                time=result.booking.interview_time,
            )
            if result.booking is not None
            else None
        ),
    )


@router.delete("/{session_id}", status_code=204)
async def clear_chat(
    session_id: str,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> None:
    await service.clear(session_id)
