import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime

from app.db.models import Document
from app.repositories.documents import DocumentRepository
from app.schemas.documents import ChunkingStrategy
from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingService
from app.services.extraction import ExtractionError, extract_text
from app.services.vector_store import StoredChunk, VectorStore


@dataclass(frozen=True)
class IngestionResult:
    document_id: uuid.UUID
    filename: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int
    created_at: datetime


class IngestionService:
    def __init__(
        self,
        documents: DocumentRepository,
        embeddings: EmbeddingService,
        vectors: VectorStore,
        max_chunks_per_document: int,
    ) -> None:
        self._documents = documents
        self._embeddings = embeddings
        self._vectors = vectors
        self._max_chunks_per_document = max_chunks_per_document

    async def ingest(
        self,
        *,
        filename: str,
        content_type: str | None,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> IngestionResult:
        text = await asyncio.to_thread(extract_text, filename, data)
        chunk_texts = chunk_text(text, strategy, size=chunk_size, overlap=chunk_overlap)
        if not chunk_texts:
            raise ExtractionError("No text could be extracted from the file.")
        if len(chunk_texts) > self._max_chunks_per_document:
            raise ValueError(
                f"Document produces {len(chunk_texts)} chunks, which exceeds the limit "
                f"of {self._max_chunks_per_document}. Increase chunk_size or split the file."
            )

        vectors = await self._embeddings.embed_texts(chunk_texts)
        document = await self._documents.create(
            filename=filename,
            content_type=content_type,
            strategy=strategy,
            chunk_texts=chunk_texts,
        )
        try:
            await self._vectors.upsert(
                [
                    StoredChunk(
                        chunk_id=chunk.id,
                        document_id=document.id,
                        chunk_index=chunk.chunk_index,
                        filename=document.filename,
                        text=chunk.text,
                        vector=vector,
                    )
                    for chunk, vector in zip(document.chunks, vectors, strict=True)
                ]
            )
        except Exception:
            await self._documents.delete(document)
            raise

        return IngestionResult(
            document_id=document.id,
            filename=document.filename,
            chunking_strategy=strategy,
            chunk_count=document.chunk_count,
            created_at=document.created_at,
        )

    async def get(self, document_id: uuid.UUID) -> Document | None:
        return await self._documents.get(document_id)

    async def list(self) -> list[Document]:
        return await self._documents.list()

    async def delete(self, document_id: uuid.UUID) -> bool:
        document = await self._documents.get(document_id)
        if document is None:
            return False
        await self._vectors.delete_document(document_id)
        await self._documents.delete(document)
        return True
