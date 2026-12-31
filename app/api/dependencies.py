from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import Database
from app.repositories.bookings import BookingRepository
from app.repositories.documents import DocumentRepository
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.vector_store import VectorStore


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
) -> IngestionService:
    return IngestionService(documents, embeddings, vectors)
