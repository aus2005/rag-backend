from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(Exception):
    """Raised when the language model cannot produce a completion."""


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


class LLMService(Protocol):
    async def complete(self, messages: Sequence[ChatMessage]) -> str: ...

    async def close(self) -> None: ...


class GroqLLMService:
    def __init__(self, api_key: str, model: str, temperature: float = 0.2) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from groq import AsyncGroq

            self._client = AsyncGroq(api_key=self._api_key)
        return self._client

    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        try:
            response = await self._get_client().chat.completions.create(
                model=self._model,
                messages=[
                    {"role": message.role, "content": message.content} for message in messages
                ],
                temperature=self._temperature,
            )
        except Exception as exc:
            raise LLMError("Language model request failed.") from exc
        content: str | None = response.choices[0].message.content
        return (content or "").strip()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
