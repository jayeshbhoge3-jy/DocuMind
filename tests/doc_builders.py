"""Deterministic PDF and DOCX fixture builders (including malicious test payloads)."""

from __future__ import annotations

import io
import zipfile

import docx


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[str]) -> bytes:
    """Build a valid multi-page PDF 1.4 document with Helvetica text streams."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_ids = [4 + i * 2 for i in range(len(pages))]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for idx, page_text in enumerate(pages):
        page_obj_id = 4 + idx * 2
        content_obj_id = page_obj_id + 1
        stream_str = (
            f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(page_text)}) Tj ET\n" if page_text else ""
        )
        stream_bytes = stream_str.encode("latin-1", errors="replace")
        objects.append(
            f"{page_obj_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>\n"
            f"endobj\n".encode("ascii")
        )
        objects.append(
            f"{content_obj_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_offset = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def build_docx(blocks: list[tuple[str, str | list[list[str]]]]) -> bytes:
    """Build a real DOCX preserving exact order of headings, paragraphs, and tables."""
    document = docx.Document()
    for kind, value in blocks:
        if kind == "heading1" and isinstance(value, str):
            document.add_heading(value, level=1)
        elif kind == "heading2" and isinstance(value, str):
            document.add_heading(value, level=2)
        elif kind == "heading3" and isinstance(value, str):
            document.add_heading(value, level=3)
        elif kind == "p" and isinstance(value, str):
            document.add_paragraph(value)
        elif kind == "table" and isinstance(value, list):
            if not value:
                continue
            tbl = document.add_table(rows=len(value), cols=len(value[0]))
            for r_idx, row in enumerate(value):
                for c_idx, cell_text in enumerate(row):
                    tbl.cell(r_idx, c_idx).text = cell_text
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def build_malicious_xxe_docx(xml_payload: str) -> bytes:
    """Create a DOCX archive with word/document.xml replaced by a malicious XML payload."""
    base = build_docx([("p", "placeholder")])
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(base), "r") as zin,
        zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in zin.infolist():
            if item.filename == "word/document.xml":
                zout.writestr(item.filename, xml_payload.encode("utf-8"))
            else:
                zout.writestr(item.filename, zin.read(item.filename))
    return out.getvalue()


def build_zip_bomb_docx(uncompressed_bytes: int = 12_000_000) -> bytes:
    """Create a DOCX archive whose compression ratio exceeds safety limits."""
    base = build_docx([("p", "normal text")])
    out = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(base), "r") as zin,
        zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zout,
    ):
        for item in zin.infolist():
            zout.writestr(item.filename, zin.read(item.filename))
        zout.writestr("word/media/bomb.bin", b"A" * uncompressed_bytes)
    return out.getvalue()
