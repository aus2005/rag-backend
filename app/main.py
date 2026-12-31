import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import bookings, chat, documents
from app.core.config import Settings, get_settings
from app.db.session import Database
from app.services.chat_memory import ChatMemory, RedisChatMemory
from app.services.embeddings import EmbeddingService, SentenceTransformerEmbeddings
from app.services.llm import GroqLLMService, LLMError, LLMService
from app.services.vector_store import QdrantVectorStore, VectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database: Database = app.state.database
    vectors: VectorStore = app.state.vectors
    llm: LLMService = app.state.llm
    memory: ChatMemory = app.state.memory
    await database.init()
    for attempt in range(5):
        try:
            await vectors.ensure_collection()
            break
        except Exception:
            if attempt == 4:
                raise
            logger.warning("Vector store unavailable, retrying")
            await asyncio.sleep(2)
    yield
    await database.dispose()
    await vectors.close()
    await llm.close()
    await memory.close()


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    embeddings: EmbeddingService | None = None,
    vectors: VectorStore | None = None,
    llm: LLMService | None = None,
    memory: ChatMemory | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="RAG Backend", lifespan=lifespan)
    app.state.settings = settings
    app.state.database = database or Database(settings.database_url)
    app.state.embeddings = embeddings or SentenceTransformerEmbeddings(settings.embedding_model)
    app.state.vectors = vectors or QdrantVectorStore(
        settings.qdrant_url, settings.qdrant_collection, settings.embedding_dimension
    )
    app.state.llm = llm or GroqLLMService(
        settings.groq_api_key.get_secret_value(),
        settings.llm_model,
        settings.llm_temperature,
    )
    app.state.memory = memory or RedisChatMemory(
        settings.redis_url, settings.chat_history_limit, settings.chat_ttl_seconds
    )

    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(bookings.router)

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": "The language model is currently unavailable."},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
