"""Document reader: gets the text out of an uploaded file with plain code.

No model is involved here. A file is either turned into text or turned away
with a reason. It is never cut short, because that would drop answers
without anyone knowing.
"""

import io
from pathlib import PurePath

from pypdf import PdfReader

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_PDF_PAGES = 10
MAX_TEXT_CHARACTERS = 20_000


class DocumentRejectedError(Exception):
    """An uploaded file that cannot be used. The message says why."""


def read_document(filename: str, data: bytes) -> str:
    """Return the text of a `.txt` or `.pdf` file.

    Raises `DocumentRejectedError` for any file that cannot be used.
    """
    file_type = PurePath(filename).suffix.lower()
    if file_type not in (".txt", ".pdf"):
        raise DocumentRejectedError("only .txt and .pdf files are accepted")
    # Size is checked before the file is opened, so a hostile file is never parsed.
    if not data:
        raise DocumentRejectedError("the file is empty")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentRejectedError(
            f"the file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
        )

    text = (_pdf_text(data) if file_type == ".pdf" else _plain_text(data)).strip()

    if not text:
        raise DocumentRejectedError(
            "the file has no readable text; a scanned document cannot be read"
        )
    if len(text) > MAX_TEXT_CHARACTERS:
        raise DocumentRejectedError(
            f"the file has more than {MAX_TEXT_CHARACTERS:,} characters of text"
        )
    return text


def _plain_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentRejectedError("the file is not plain text") from None


def _pdf_text(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentRejectedError("the PDF is password-protected")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentRejectedError(
                f"the PDF has more than {MAX_PDF_PAGES} pages"
            )
        return "\n".join(page.extract_text() for page in reader.pages)
    except DocumentRejectedError:
        raise
    except Exception:
        # A damaged PDF can fail inside the library in ways the library does
        # not wrap in its own error type, so every failure is a rejection.
        raise DocumentRejectedError("the PDF could not be read") from None
