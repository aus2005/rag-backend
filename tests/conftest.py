from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.db.session import Database
from app.main import create_app
from tests.fakes import FakeChatMemory, FakeEmbeddings, FakeLLM, FakeVectorStore


@dataclass
class Harness:
    client: TestClient
    llm: FakeLLM
    memory: FakeChatMemory
    vectors: FakeVectorStore
    embeddings: FakeEmbeddings


@pytest.fixture
def harness() -> Iterator[Harness]:
    settings = Settings(
        database_url="sqlite+aiosqlite:///:memory:",
        groq_api_key=SecretStr("test-key"),
        max_upload_bytes=1024,
        max_chunks_per_document=5,
    )
    llm = FakeLLM()
    memory = FakeChatMemory()
    vectors = FakeVectorStore()
    embeddings = FakeEmbeddings()
    app = create_app(
        settings,
        database=Database(settings.database_url),
        embeddings=embeddings,
        vectors=vectors,
        llm=llm,
        memory=memory,
    )
    with TestClient(app) as client:
        yield Harness(client=client, llm=llm, memory=memory, vectors=vectors, embeddings=embeddings)
