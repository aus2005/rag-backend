from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.session import Database
from app.repositories.bookings import BookingRepository
from app.repositories.documents import DocumentRepository
from app.services.chat_memory import ChatMemory
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.llm import LLMService
from app.services.rag import RAGService
from app.services.vector_store import VectorStore


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_database(request: Request) -> Database:
    database: Database = request.app.state.database
    return database


async def get_db(request: Request) -> AsyncIterator[AsyncSession]:
    database = get_database(request)
    async with database.session() as session:
        yield session


def get_embedding_service(request: Request) -> EmbeddingService:
    service: EmbeddingService = request.app.state.embeddings
    return service


def get_vector_store(request: Request) -> VectorStore:
    store: VectorStore = request.app.state.vectors
    return store


def get_llm_service(request: Request) -> LLMService:
    service: LLMService = request.app.state.llm
    return service


def get_chat_memory(request: Request) -> ChatMemory:
    memory: ChatMemory = request.app.state.memory
    return memory


def get_document_repository(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DocumentRepository:
    return DocumentRepository(session)


def get_booking_repository(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> BookingRepository:
    return BookingRepository(session)


def get_ingestion_service(
    documents: Annotated[DocumentRepository, Depends(get_document_repository)],
    embeddings: Annotated[EmbeddingService, Depends(get_embedding_service)],
    vectors: Annotated[VectorStore, Depends(get_vector_store)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> IngestionService:
    return IngestionService(
        documents,
        embeddings,
        vectors,
        max_chunks_per_document=settings.max_chunks_per_document,
    )


def get_rag_service(
    bookings: Annotated[BookingRepository, Depends(get_booking_repository)],
    llm: Annotated[LLMService, Depends(get_llm_service)],
    embeddings: Annotated[EmbeddingService, Depends(get_embedding_service)],
    vectors: Annotated[VectorStore, Depends(get_vector_store)],
    memory: Annotated[ChatMemory, Depends(get_chat_memory)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> RAGService:
    return RAGService(
        llm=llm,
        embeddings=embeddings,
        vectors=vectors,
        memory=memory,
        bookings=bookings,
        settings=settings,
    )
