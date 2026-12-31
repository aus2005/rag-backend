import pytest

from app.services.extraction import ExtractionError, extract_text


def test_extracts_text_file() -> None:
    assert extract_text("notes.txt", b"  Hello world.  ") == "Hello world."


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(ExtractionError):
        extract_text("notes.md", b"# Notes")


def test_rejects_non_utf8_text_file() -> None:
    with pytest.raises(ExtractionError):
        extract_text("notes.txt", b"\xff\xfe invalid")


def test_strips_control_characters() -> None:
    assert extract_text("notes.txt", b"Hello\x00Wor\x14ld") == "HelloWorld"


def test_rejects_empty_text() -> None:
    with pytest.raises(ExtractionError):
        extract_text("notes.txt", b"   \n  ")
