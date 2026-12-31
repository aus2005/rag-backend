import re
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ExtractionError(Exception):
    """Raised when no usable text can be read from a file."""


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        text = _from_pdf(data)
    elif suffix == ".txt":
        text = _from_txt(data)
    else:
        raise ExtractionError("Only .pdf and .txt files are supported.")

    text = _CONTROL_CHARS.sub("", text)
    if not text.strip():
        raise ExtractionError("No text found. Scanned PDFs are not supported.")
    return text.strip()


def _from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except PyPdfError as exc:
        raise ExtractionError("Could not read the PDF.") from exc


def _from_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("Text files must be UTF-8 encoded.") from exc
