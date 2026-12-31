# RAG Backend

A FastAPI backend providing two APIs:

- **Document ingestion** — upload `.pdf` or `.txt` files, extract text, split it into
  chunks (two selectable strategies), generate embeddings, store vectors in Qdrant and
  the document/chunk metadata in PostgreSQL.
- **Conversational RAG** — a hand-built retrieval pipeline with
  chat history kept in Redis, multi-turn support, and interview booking where an LLM
  extracts name, email, date and time from the conversation and the booking is stored.

## Stack

FastAPI, SQLAlchemy (async) with PostgreSQL, Qdrant, Redis, sentence-transformers for
embeddings, Groq for the LLM, pypdf for PDF text extraction.

## Project structure

```
app/
  api/            routes and FastAPI dependencies
  core/           settings
  db/             SQLAlchemy models and session handling
  repositories/   database access for documents and bookings
  schemas/        request/response models
  services/       extraction, chunking, embeddings, vector store, LLM,
                  chat memory, booking extraction, ingestion, RAG
tests/            pytest suite (runs against in-memory fakes, no services needed)
```

## Getting started

Prerequisites: Docker and Python 3.11+.

1. Copy the example environment file and fill in your Groq key:

   ```bash
   cp .env.example .env
   ```

2. Start PostgreSQL, Redis and Qdrant:

   ```bash
   docker compose up -d
   ```

3. Install dependencies and run the server:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   uvicorn app.main:app --reload
   ```

The API is served on `http://localhost:8000` with interactive docs at `/docs`.
`GET /health` returns `{"status": "ok"}`.

## Configuration

Set via `.env` (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+asyncpg://rag:rag@localhost:55432/rag` | SQLAlchemy async URL |
| `REDIS_URL` | `redis://localhost:6379/0` | Chat memory |
| `QDRANT_URL` | `http://localhost:6333` | Vector store |
| `GROQ_API_KEY` | — | Required for chat/booking |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `EMBEDDING_DIMENSION` | `384` | Must match the embedding model |
| `MAX_UPLOAD_BYTES` | `10485760` | Upload size limit (10 MB) |
| `MAX_CHUNKS_PER_DOCUMENT` | `10000` | Chunk cap per upload; also `chunk_size` must be 50–10000 |

If you change the embedding model, also change `EMBEDDING_DIMENSION` and recreate the
Qdrant collection (drop the `qdrant_data` volume), otherwise stored vectors and queries
will not line up.

Postgres is published on host port `55432` rather than the usual `5432` to avoid
clashing with a locally installed Postgres service; keep `DATABASE_URL` in sync with
the published port.

## API usage

### Upload a document

```bash
# Sentence-aware chunking (default)
curl -F file=@policy.pdf http://localhost:8000/documents

# Fixed-size chunking with explicit sizes
curl -F file=@handbook.txt -F strategy=fixed -F chunk_size=500 -F chunk_overlap=50 \
  http://localhost:8000/documents
```

Response (`201`) includes the document id, filename, strategy used and chunk count.
List, fetch and delete documents with `GET /documents`, `GET /documents/{id}` and
`DELETE /documents/{id}` (deleting also removes the vectors).

### Ask a question

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the refund policy?"}'
```

The response contains the `reply`, the `session_id` to continue the conversation, any
retrieved `sources`, and `intent` (`chat`, `booking` or `booking_incomplete`).
Send follow-ups with the same `session_id` to keep the multi-turn context. End a
session with `DELETE /chat/{session_id}`.

### Book an interview

Booking is driven by the conversation — just tell the assistant you want to book and
share the details, in one message or across several:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "I would like to book an interview. I am Asha Rai."}'
```

The assistant asks for whatever is missing (email, date, time). Once everything is
provided it confirms the booking, and the record is stored. View bookings with
`GET /bookings` (optionally `?session_id=...`).

## How it works

### Ingestion

1. The uploaded file is validated (extension, size, non-empty).
2. Text is extracted — pypdf for PDFs, UTF-8 decoding for text files. Scanned PDFs
   without a text layer are rejected.
3. Text is split with the chosen strategy (see below).
4. Chunks are embedded and upserted to Qdrant with their text and metadata as payload.
5. The document and its chunks are recorded in PostgreSQL. If the vector write fails,
   the database record is rolled back so the two stores stay consistent.

### Chunking strategies

- `fixed` — character windows of `chunk_size` with `chunk_overlap` characters carried
  into the next chunk. Predictable, but can split mid-sentence.
- `sentence` (default) — sentences are grouped into chunks up to `chunk_size` without
  breaking a sentence; a single sentence longer than the limit is hard-split.

### Chat and booking

Each chat turn runs through the RAG service:

1. Load the session history from Redis (capped list, 1 hour TTL, refreshed on write).
2. Ask the LLM to extract booking details from the whole conversation so far. It
   returns JSON only; the result is validated (real email address, ISO date not in the
   past, parseable time). If the user wants to book and everything is present, the
   booking is saved and confirmed. If something is missing, the assistant asks for
   exactly those fields.
3. Otherwise the question is embedded, the top-k most similar chunks are retrieved
   from Qdrant (cosine similarity with a minimum score threshold), and the LLM answers
   from that context plus the conversation history — instructed to say so when the
   answer is not in the documents rather than guessing.
4. The user/assistant turn is appended to Redis history.

The embedding, vector store, LLM and chat memory are behind small interfaces
(`EmbeddingService`, `VectorStore`, `LLMService`, `ChatMemory`), which keeps the
services testable and makes swapping implementations straightforward.

## Limitations

- Scanned/image PDFs are not supported (no OCR).
- Text files must be UTF-8 encoded.
- Chat history expires after an hour of inactivity per session.

## Development

```bash
pytest            # full test suite — no external services required
ruff check .      # lint
mypy app tests    # strict type checking
```

The tests run the API against in-memory fakes for embeddings, Qdrant, the LLM and
Redis memory, with SQLite standing in for PostgreSQL.
