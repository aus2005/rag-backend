import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Chunk, Document
from app.schemas.documents import ChunkingStrategy


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        *,
        filename: str,
        content_type: str | None,
        strategy: ChunkingStrategy,
        chunk_texts: list[str],
    ) -> Document:
        document = Document(
            filename=filename,
            content_type=content_type,
            chunking_strategy=strategy.value,
            chunk_count=len(chunk_texts),
            chunks=[Chunk(chunk_index=index, text=text) for index, text in enumerate(chunk_texts)],
        )
        self._session.add(document)
        await self._session.flush()
        await self._session.commit()
        return document

    async def get(self, document_id: uuid.UUID) -> Document | None:
        result = await self._session.execute(
            select(Document)
            .where(Document.id == document_id)
            .options(selectinload(Document.chunks))
        )
        return result.scalar_one_or_none()

    async def list(self) -> list[Document]:
        result = await self._session.execute(select(Document).order_by(Document.created_at.desc()))
        return list(result.scalars().all())

    async def delete(self, document: Document) -> None:
        await self._session.delete(document)
        await self._session.commit()
