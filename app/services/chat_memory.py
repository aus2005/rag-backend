import json
from collections.abc import Sequence
from typing import Any, Protocol

from redis.asyncio import Redis

from app.services.llm import ChatMessage


class ChatMemory(Protocol):
    async def get_history(self, session_id: str) -> list[ChatMessage]: ...

    async def append(self, session_id: str, messages: Sequence[ChatMessage]) -> None: ...

    async def clear(self, session_id: str) -> None: ...

    async def close(self) -> None: ...


class RedisChatMemory:
    def __init__(self, redis_url: str, history_limit: int = 20, ttl_seconds: int = 3600) -> None:
        self._redis = Redis.from_url(redis_url, decode_responses=True)
        self._history_limit = history_limit
        self._ttl_seconds = ttl_seconds

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:{session_id}"

    async def get_history(self, session_id: str) -> list[ChatMessage]:
        raw_messages = await self._redis.lrange(self._key(session_id), 0, -1)
        history: list[ChatMessage] = []
        for raw in raw_messages:
            try:
                data: Any = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            role = data.get("role")
            content = data.get("content")
            if isinstance(role, str) and isinstance(content, str):
                history.append(ChatMessage(role=role, content=content))
        return history

    async def append(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        if not messages:
            return
        key = self._key(session_id)
        async with self._redis.pipeline() as pipe:
            for message in messages:
                pipe.rpush(key, json.dumps({"role": message.role, "content": message.content}))
            pipe.ltrim(key, -self._history_limit, -1)
            pipe.expire(key, self._ttl_seconds)
            await pipe.execute()

    async def clear(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))

    async def close(self) -> None:
        await self._redis.aclose()
