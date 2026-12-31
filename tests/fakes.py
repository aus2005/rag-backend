import math
import uuid
import zlib
from collections.abc import Sequence

from app.services.llm import ChatMessage
from app.services.vector_store import SearchHit, StoredChunk


class FakeEmbeddings:
    dimension = 16

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        vector = [0.0] * FakeEmbeddings.dimension
        for token in text.lower().split():
            vector[zlib.crc32(token.encode()) % FakeEmbeddings.dimension] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class FakeVectorStore:
    def __init__(self) -> None:
        self.chunks: dict[uuid.UUID, StoredChunk] = {}

    async def ensure_collection(self) -> None:
        pass

    async def upsert(self, chunks: Sequence[StoredChunk]) -> None:
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk

    async def search(
        self,
        vector: list[float],
        *,
        limit: int,
        score_threshold: float | None = None,
    ) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for chunk in self.chunks.values():
            score = sum(
                query_value * chunk_value
                for query_value, chunk_value in zip(vector, chunk.vector, strict=True)
            )
            if score_threshold is None or score >= score_threshold:
                hits.append(
                    SearchHit(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        chunk_index=chunk.chunk_index,
                        filename=chunk.filename,
                        text=chunk.text,
                        score=score,
                    )
                )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:limit]

    async def delete_document(self, document_id: uuid.UUID) -> None:
        self.chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self.chunks.items()
            if chunk.document_id != document_id
        }

    async def close(self) -> None:
        pass


class FakeChatMemory:
    def __init__(self, history_limit: int = 20) -> None:
        self.history_limit = history_limit
        self.store: dict[str, list[ChatMessage]] = {}

    async def get_history(self, session_id: str) -> list[ChatMessage]:
        return list(self.store.get(session_id, []))

    async def append(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        history = self.store.setdefault(session_id, [])
        history.extend(messages)
        self.store[session_id] = history[-self.history_limit :]

    async def clear(self, session_id: str) -> None:
        self.store.pop(session_id, None)

    async def close(self) -> None:
        pass


class FakeLLM:
    def __init__(self) -> None:
        self.extraction_responses: list[str] = []
        self.responses: list[str] = []
        self.calls: list[list[ChatMessage]] = []

    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        recorded = list(messages)
        self.calls.append(recorded)
        if any("extract interview booking" in message.content for message in recorded):
            if self.extraction_responses:
                return self.extraction_responses.pop(0)
            return '{"is_booking": false}'
        if self.responses:
            return self.responses.pop(0)
        return "I do not have that information available."

    async def close(self) -> None:
        pass
