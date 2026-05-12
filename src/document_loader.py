from __future__ import annotations

from io import BytesIO
from pathlib import Path

import fitz
from docx import Document as DocxDocument

from .utils import LoadedDocument, normalize_whitespace

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


class DocumentExtractionError(RuntimeError):
    """Raised when an uploaded document cannot be converted to useful text."""


def load_file_bytes(file_name: str, file_bytes: bytes) -> LoadedDocument:
    if not file_bytes:
        raise DocumentExtractionError("The file is empty.")

    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            "Unsupported file type. Please upload PDF, TXT, or DOCX files."
        )

    if extension == ".pdf":
        return _load_pdf(file_name, file_bytes)
    if extension == ".txt":
        return _load_txt(file_name, file_bytes)
    return _load_docx(file_name, file_bytes)


def _load_pdf(file_name: str, file_bytes: bytes) -> LoadedDocument:
    try:
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # pragma: no cover - library-specific failures
        raise DocumentExtractionError(f"PDF extraction failed: {exc}") from exc

    page_texts: list[str] = []
    for page_number, page in enumerate(pdf, start=1):
        text = normalize_whitespace(page.get_text("text"))
        if text:
            page_texts.append(f"[Page {page_number}]\n{text}")

    merged_text = normalize_whitespace("\n\n".join(page_texts))
    if not merged_text:
        raise DocumentExtractionError("The PDF does not contain extractable text.")

    return LoadedDocument(
        file_name=file_name,
        text=merged_text,
        file_type="PDF",
        file_size_bytes=len(file_bytes),
        page_count=pdf.page_count,
    )


def _load_txt(file_name: str, file_bytes: bytes) -> LoadedDocument:
    decoded_text = ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded_text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    cleaned = normalize_whitespace(decoded_text)
    if not cleaned:
        raise DocumentExtractionError("The text file is empty after decoding.")

    return LoadedDocument(
        file_name=file_name,
        text=cleaned,
        file_type="TXT",
        file_size_bytes=len(file_bytes),
    )


def _load_docx(file_name: str, file_bytes: bytes) -> LoadedDocument:
    try:
        docx = DocxDocument(BytesIO(file_bytes))
    except Exception as exc:  # pragma: no cover - library-specific failures
        raise DocumentExtractionError(f"DOCX extraction failed: {exc}") from exc

    lines = [paragraph.text for paragraph in docx.paragraphs if paragraph.text.strip()]
    for table in docx.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                lines.append(row_text)

    merged_text = normalize_whitespace("\n".join(lines))
    if not merged_text:
        raise DocumentExtractionError("The DOCX file does not contain readable text.")

    return LoadedDocument(
        file_name=file_name,
        text=merged_text,
        file_type="DOCX",
        file_size_bytes=len(file_bytes),
    )

