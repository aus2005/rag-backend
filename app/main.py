import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import documents
from app.core.config import Settings, get_settings
from app.db.session import Database
from app.services.embeddings import EmbeddingService, SentenceTransformerEmbeddings
from app.services.vector_store import QdrantVectorStore, VectorStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    database: Database = app.state.database
    vectors: VectorStore = app.state.vectors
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


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    embeddings: EmbeddingService | None = None,
    vectors: VectorStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="RAG Backend", lifespan=lifespan)
    app.state.settings = settings
    app.state.database = database or Database(settings.database_url)
    app.state.embeddings = embeddings or SentenceTransformerEmbeddings(settings.embedding_model)
    app.state.vectors = vectors or QdrantVectorStore(
        settings.qdrant_url, settings.qdrant_collection, settings.embedding_dimension
    )

    app.include_router(documents.router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
