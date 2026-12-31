import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

_UPSERT_BATCH_SIZE = 512


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    filename: str
    text: str
    vector: list[float]


@dataclass(frozen=True)
class SearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    filename: str
    text: str
    score: float


class VectorStore(Protocol):
    async def ensure_collection(self) -> None: ...

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None: ...

    async def search(
        self,
        vector: list[float],
        *,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[SearchHit]: ...

    async def delete_document(self, document_id: uuid.UUID) -> None: ...

    async def close(self) -> None: ...


class QdrantVectorStore:
    def __init__(self, url: str, collection: str, dimension: int) -> None:
        self._collection = collection
        self._dimension = dimension
        self._client = AsyncQdrantClient(url=url)

    async def ensure_collection(self) -> None:
        if not await self._client.collection_exists(self._collection):
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._dimension, distance=Distance.COSINE),
            )

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        if not chunks:
            return
        points = [
            PointStruct(
                id=str(chunk.chunk_id),
                vector=chunk.vector,
                payload={
                    "document_id": str(chunk.document_id),
                    "chunk_index": chunk.chunk_index,
                    "filename": chunk.filename,
                    "text": chunk.text,
                },
            )
            for chunk in chunks
        ]
        for start in range(0, len(points), _UPSERT_BATCH_SIZE):
            await self._client.upsert(
                collection_name=self._collection,
                points=points[start : start + _UPSERT_BATCH_SIZE],
            )

    async def search(
        self,
        vector: list[float],
        *,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[SearchHit]:
        result = await self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for point in result.points:
            payload: dict[str, Any] = point.payload or {}
            hits.append(
                SearchHit(
                    chunk_id=uuid.UUID(str(point.id)),
                    document_id=uuid.UUID(str(payload["document_id"])),
                    chunk_index=int(payload["chunk_index"]),
                    filename=str(payload["filename"]),
                    text=str(payload["text"]),
                    score=float(point.score),
                )
            )
        return hits

    async def delete_document(self, document_id: uuid.UUID) -> None:
        await self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=str(document_id)),
                        )
                    ]
                )
            ),
        )

    async def close(self) -> None:
        await self._client.close()
