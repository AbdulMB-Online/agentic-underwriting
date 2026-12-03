import io

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from agentic_underwriting.documents import reader as reader_module
from agentic_underwriting.documents.reader import (
    MAX_FILE_BYTES,
    MAX_PDF_PAGES,
    MAX_TEXT_CHARACTERS,
    DocumentRejectedError,
    read_document,
)


def _pdf(*pages: str, password: str | None = None) -> bytes:
    """A PDF built in memory. An empty string is a page with no text layer."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if not text:
            continue
        shown = " ".join(f"({line}) Tj T*" for line in text.split("\n"))
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 14 TL 72 720 Td {shown} ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(content)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    if password is not None:
        writer.encrypt(password)
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


# ---------- Text files ----------


def test_read_document_text_file_returns_its_text():
    data = "State: New Jersey\nYear built: 1998".encode()

    text = read_document("application.txt", data)

    assert text == "State: New Jersey\nYear built: 1998"


def test_read_document_text_file_loses_surrounding_blank_space():
    text = read_document("application.txt", b"\n  State: New Jersey  \n\n")

    assert text == "State: New Jersey"


def test_read_document_text_file_loses_its_byte_order_mark():
    text = read_document("application.txt", b"\xef\xbb\xbfState: New Jersey")

    assert text == "State: New Jersey"


def test_read_document_text_at_the_character_limit_is_accepted():
    data = ("a" * MAX_TEXT_CHARACTERS).encode()

    text = read_document("application.txt", data)

    assert len(text) == MAX_TEXT_CHARACTERS


# ---------- PDF files ----------


def test_read_document_pdf_returns_the_text_of_every_page_in_order():
    data = _pdf("Name: Alex Sample\nState: New Jersey", "Year built: 1998")

    text = read_document("application.pdf", data)

    assert text == "Name: Alex Sample\nState: New Jersey\nYear built: 1998"


def test_read_document_pdf_at_the_page_limit_is_accepted():
    data = _pdf(*["Year built: 1998"] * MAX_PDF_PAGES)

    text = read_document("application.pdf", data)

    assert text.count("Year built: 1998") == MAX_PDF_PAGES


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("APPLICATION.TXT", b"Year built: 1998"),
        ("Application.Pdf", _pdf("Year built: 1998")),
    ],
    ids=["text", "pdf"],
)
def test_read_document_file_type_is_recognised_whatever_its_case(filename, data):
    text = read_document(filename, data)

    assert text == "Year built: 1998"


# ---------- Files that are turned away ----------


@pytest.mark.parametrize(
    ("filename", "data", "reason"),
    [
        ("application.docx", b"Year built: 1998", "only .txt and .pdf"),
        ("application", b"Year built: 1998", "only .txt and .pdf"),
        ("application.txt", b"", "empty"),
        ("application.txt", b"a" * (MAX_FILE_BYTES + 1), "larger than"),
        ("application.txt", b"\xff\xfe\x00\x41", "not plain text"),
        ("application.txt", b" \n\t ", "no readable text"),
        (
            "application.txt",
            b"a" * (MAX_TEXT_CHARACTERS + 1),
            "more than",
        ),
        ("application.pdf", b"Year built: 1998", "could not be read"),
        ("application.pdf", b"%PDF-1.7 not really", "could not be read"),
        ("application.pdf", _pdf("Year built: 1998", password="secret"), "password"),
        ("application.pdf", _pdf(*[""] * (MAX_PDF_PAGES + 1)), "pages"),
        ("application.pdf", _pdf("", ""), "no readable text"),
    ],
    ids=[
        "other_file_type",
        "no_file_type",
        "empty_file",
        "file_too_large",
        "text_file_that_is_not_text",
        "blank_text_file",
        "too_much_text",
        "text_named_as_pdf",
        "broken_pdf",
        "password_protected_pdf",
        "too_many_pages",
        "scanned_pdf_with_no_text",
    ],
)
def test_read_document_unusable_file_is_rejected_with_the_reason(
    filename, data, reason
):
    with pytest.raises(DocumentRejectedError, match=reason):
        read_document(filename, data)


def test_read_document_pdf_that_crashes_the_pdf_library_is_rejected(monkeypatch):
    def crashing_reader(stream):
        raise TypeError("the library met something it did not expect")

    monkeypatch.setattr(reader_module, "PdfReader", crashing_reader)

    with pytest.raises(DocumentRejectedError, match="could not be read"):
        read_document("application.pdf", _pdf("Year built: 1998"))
