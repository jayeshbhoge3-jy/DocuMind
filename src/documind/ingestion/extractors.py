"""PDF and DOCX text extraction with normalization and safety guards."""

from __future__ import annotations

import io
import re
from typing import Any

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from documind.core.errors import DocuMindError, PermanentIngestionError
from documind.domain.models import ExtractedSection
from documind.ingestion.validators import validate_docx_archive

_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_text(raw: str) -> str:
    """Strip null bytes, normalize line breaks, and collapse repeated horizontal spaces."""
    cleaned = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines).strip()
    return _MULTI_NEWLINE_RE.sub("\n\n", joined)


def extract_pdf(
    data: bytes,
    *,
    max_pages: int = 500,
    min_avg_chars_per_page: int = 50,
) -> list[ExtractedSection]:
    """Extract normalized text page-by-page from PDF bytes.

    Detects scanned/image-only PDFs using average characters per page across
    the document (< min_avg_chars_per_page -> PermanentIngestionError NO_TEXT_LAYER).
    Mixed blank + text pages succeed while skipping empty pages and preserving
    original 1-based page numbers.
    """
    try:
        reader = PdfReader(io.BytesIO(data))
        num_pages = len(reader.pages)
    except Exception as exc:
        raise PermanentIngestionError("EXTRACTION_FAILED", "Failed to read PDF file.") from exc

    if num_pages == 0:
        raise PermanentIngestionError("EXTRACTION_FAILED", "PDF contains zero pages.")

    if num_pages > max_pages:
        raise PermanentIngestionError(
            "TOO_MANY_PAGES",
            f"PDF has {num_pages} pages, exceeding limit of {max_pages}.",
        )

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PermanentIngestionError(
                "EXTRACTION_FAILED", "Failed to extract text from PDF page."
            ) from exc
        page_texts.append(normalize_text(raw_text))

    total_chars = sum(len(text.strip()) for text in page_texts)
    avg_chars = total_chars / num_pages
    if avg_chars < min_avg_chars_per_page:
        raise PermanentIngestionError(
            "NO_TEXT_LAYER",
            "This looks like a scanned PDF. OCR is not supported yet.",
        )

    return [
        ExtractedSection(text=text, page=page_num, heading=None, top_level_section=None)
        for page_num, text in enumerate(page_texts, start=1)
        if text.strip()
    ]


def _heading_level(style_name: str | None) -> int | None:
    """Map Word paragraph style name to 1-based heading level."""
    if not style_name:
        return None
    lower = style_name.strip().lower()
    if lower == "title":
        return 1
    if lower.startswith("heading "):
        suffix = lower.removeprefix("heading ").strip()
        if suffix.isdigit():
            level = int(suffix)
            if 1 <= level <= 6:
                return level
    return None


def _format_table(table: Table) -> str:
    """Flatten a DOCX table row-by-row preserving cell separation."""
    rows_out: list[str] = []
    for row in table.rows:
        cells = [normalize_text(cell.text).replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows_out.append(" | ".join(cells))
    return "\n".join(rows_out)


def extract_docx(data: bytes) -> list[ExtractedSection]:
    """Extract normalized sections from DOCX in exact body element order.

    Iterates doc.element.body children so paragraphs and tables remain in
    original document order under their active heading path.
    """
    try:
        validate_docx_archive(data)
    except DocuMindError as exc:
        raise PermanentIngestionError("EXTRACTION_FAILED", exc.message) from exc

    try:
        document: Any = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise PermanentIngestionError("EXTRACTION_FAILED", "Failed to parse DOCX file.") from exc

    heading_stack: dict[int, str] = {}
    sections: list[ExtractedSection] = []
    buffer: list[str] = []

    def _current_heading() -> tuple[str | None, str | None]:
        if not heading_stack:
            return None, None
        ordered = [heading_stack[lvl] for lvl in sorted(heading_stack)]
        top = heading_stack.get(1) or ordered[0]
        return " > ".join(ordered), top

    def _flush() -> None:
        if not buffer:
            return
        text = normalize_text("\n\n".join(buffer))
        buffer.clear()
        if text:
            heading_path, top_section = _current_heading()
            sections.append(
                ExtractedSection(
                    text=text,
                    page=None,
                    heading=heading_path,
                    top_level_section=top_section,
                )
            )

    for child in document.element.body.iterchildren():
        tag = child.tag
        if tag.endswith("}p"):
            para = Paragraph(child, document)
            para_text = normalize_text(para.text)
            if not para_text:
                continue
            style_name = para.style.name if para.style is not None else None
            level = _heading_level(style_name)
            if level is not None:
                _flush()
                # Clear deeper heading levels when a parent heading appears
                for existing in list(heading_stack.keys()):
                    if existing >= level:
                        del heading_stack[existing]
                heading_stack[level] = para_text
            else:
                buffer.append(para_text)
        elif tag.endswith("}tbl"):
            tbl = Table(child, document)
            table_text = _format_table(tbl)
            if table_text:
                buffer.append(table_text)

    _flush()

    if not sections:
        raise PermanentIngestionError("EXTRACTION_FAILED", "DOCX contains no extractable text.")
    return sections
