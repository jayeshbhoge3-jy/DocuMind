"""Unit tests for PDF and DOCX extraction (page metadata, NO_TEXT_LAYER, body order, XXE)."""

from __future__ import annotations

import pytest

from documind.core.errors import PermanentIngestionError
from documind.ingestion.extractors import extract_docx, extract_pdf, normalize_text
from tests.doc_builders import build_docx, build_malicious_xxe_docx, build_pdf


def test_normalize_text_strips_nulls_and_preserves_paragraphs() -> None:
    raw = "Line   one\x00\r\n\r\n\r\nLine\t\ttwo  "
    assert normalize_text(raw) == "Line one\n\nLine two"


def test_extract_pdf_pages_and_mixed_blank_pages() -> None:
    # Average chars across 4 pages: (0 + 120 + 0 + 120) / 4 = 60 >= 50
    pdf = build_pdf(["", "Page two content " * 8, "", "Page four content " * 8])
    sections = extract_pdf(pdf, max_pages=500, min_avg_chars_per_page=50)

    assert [s.page for s in sections] == [2, 4]
    assert "Page two content" in sections[0].text
    assert "Page four content" in sections[1].text


def test_extract_pdf_detects_scanned_and_low_watermark_no_text_layer() -> None:
    blank_pdf = build_pdf(["", "", ""])
    with pytest.raises(PermanentIngestionError) as exc1:
        extract_pdf(blank_pdf)
    assert exc1.value.error_code == "NO_TEXT_LAYER"

    # Low watermark: 16 chars / 4 pages = 4 < 50
    watermark_pdf = build_pdf(["Scanned page 1", "", "", ""])
    with pytest.raises(PermanentIngestionError) as exc2:
        extract_pdf(watermark_pdf)
    assert exc2.value.error_code == "NO_TEXT_LAYER"


def test_extract_pdf_rejects_too_many_pages_and_corrupt_bytes() -> None:
    pdf = build_pdf(["Valid page text " * 6, "Second page text " * 6])
    with pytest.raises(PermanentIngestionError) as exc1:
        extract_pdf(pdf, max_pages=1)
    assert exc1.value.error_code == "TOO_MANY_PAGES"

    with pytest.raises(PermanentIngestionError) as exc2:
        extract_pdf(b"%PDF-1.4\nnot-a-valid-pdf")
    assert exc2.value.error_code == "EXTRACTION_FAILED"


def test_extract_docx_preserves_paragraph_table_order_and_headings() -> None:
    docx_bytes = build_docx(
        [
            ("heading1", "Policy"),
            ("p", "Introductory overview."),
            ("table", [["Role", "Days"], ["Engineer", "20"]]),
            ("heading2", "Carry Forward"),
            ("p", "Maximum five days carry forward."),
            ("table", [["Year", "Limit"], ["2026", "5"]]),
        ]
    )

    sections = extract_docx(docx_bytes)
    assert len(sections) == 2

    assert sections[0].heading == "Policy"
    assert sections[0].top_level_section == "Policy"
    assert "Introductory overview." in sections[0].text
    assert "Role | Days" in sections[0].text
    assert sections[0].text.index("Introductory overview.") < sections[0].text.index("Role | Days")

    assert sections[1].heading == "Policy > Carry Forward"
    assert sections[1].top_level_section == "Policy"
    assert "Maximum five days carry forward." in sections[1].text
    assert "2026 | 5" in sections[1].text
    assert sections[1].text.index("Maximum five days") < sections[1].text.index("2026 | 5")


def test_extract_docx_blocks_xxe_payload() -> None:
    xxe_xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        "<w:document><w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>"
    )
    malicious = build_malicious_xxe_docx(xxe_xml)
    with pytest.raises(PermanentIngestionError) as exc:
        extract_docx(malicious)
    assert exc.value.error_code == "EXTRACTION_FAILED"
