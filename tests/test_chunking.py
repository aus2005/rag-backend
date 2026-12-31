import pytest

from app.schemas.documents import ChunkingStrategy
from app.services.chunking import chunk_text


def test_fixed_chunks_overlap() -> None:
    chunks = chunk_text("abcdefghij", ChunkingStrategy.FIXED, size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij"]


def test_sentence_chunks_keep_sentences_whole() -> None:
    text = "One two. Three four. Five six."
    chunks = chunk_text(text, ChunkingStrategy.SENTENCE, size=20, overlap=0)
    assert chunks == ["One two. Three four.", "Five six."]


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_text("abc", ChunkingStrategy.FIXED, size=4, overlap=4)
