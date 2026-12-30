from fastapi import FastAPI

from app.core.config import get_settings

app = FastAPI(title="RAG Backend")
get_settings()  # fail at startup if config is missing


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}