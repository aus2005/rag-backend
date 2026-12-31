from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://rag:rag@localhost:55432/rag"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    groq_api_key: SecretStr = SecretStr("")
    llm_model: str = "openai/gpt-oss-120b"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    qdrant_collection: str = "documents"

    default_chunk_size: int = 800
    default_chunk_overlap: int = 100
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.2

    chat_history_limit: int = 20
    chat_ttl_seconds: int = 3600
    llm_temperature: float = 0.2

    max_upload_bytes: int = 10 * 1024 * 1024
    max_chunks_per_document: int = 10_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
