import re

from app.schemas.documents import ChunkingStrategy

_BOUNDARY = re.compile(r"(?<=[.!?।])\s+|\n\s*\n")


def chunk_text(
    text: str,
    strategy: ChunkingStrategy,
    size: int = 800,
    overlap: int = 100,
) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")

    match strategy:
        case ChunkingStrategy.FIXED:
            return _fixed(text, size, overlap)
        case ChunkingStrategy.SENTENCE:
            return _by_sentence(text, size)


def _fixed(text: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    for start in range(0, len(text), size - overlap):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(text):
            break
    return chunks


def _by_sentence(text: str, size: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for sentence in _BOUNDARY.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        # A single sentence longer than the limit has to be cut.
        for part in _fixed(sentence, size, 0):
            if current and len(current) + 1 + len(part) > size:
                chunks.append(current)
                current = part
            else:
                current = f"{current} {part}".strip()
    if current:
        chunks.append(current)
    return chunks