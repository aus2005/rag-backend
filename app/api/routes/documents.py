import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.dependencies import get_app_settings, get_ingestion_service
from app.core.config import Settings
from app.schemas.documents import ChunkingStrategy, DocumentResponse
from app.services.extraction import ExtractionError
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/documents", tags=["documents"])

_ALLOWED_SUFFIXES = {".pdf", ".txt"}


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: Annotated[UploadFile, File()],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
    chunk_size: Annotated[int | None, Form(ge=50, le=10_000)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0)] = None,
) -> DocumentResponse:
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in _ALLOWED_SUFFIXES:
        raise HTTPException(status_code=422, detail="Only .pdf and .txt files are supported.")

    data = await file.read()
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="File is too large.")
    if not data:
        raise HTTPException(status_code=422, detail="File is empty.")

    try:
        result = await service.ingest(
            filename=filename,
            content_type=file.content_type,
            data=data,
            strategy=strategy,
            chunk_size=chunk_size or settings.default_chunk_size,
            chunk_overlap=(
                settings.default_chunk_overlap if chunk_overlap is None else chunk_overlap
            ),
        )
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return DocumentResponse(
        id=result.document_id,
        filename=result.filename,
        content_type=file.content_type,
        chunking_strategy=result.chunking_strategy,
        chunk_count=result.chunk_count,
        created_at=result.created_at,
    )


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> list[DocumentResponse]:
    documents = await service.list()
    return [DocumentResponse.model_validate(document) for document in documents]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> DocumentResponse:
    document = await service.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return DocumentResponse.model_validate(document)


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: uuid.UUID,
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
) -> None:
    if not await service.delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
