"""Unit tests for file validation, magic bytes, DOCX zip bombs, XXE, and ObjectStore."""

from __future__ import annotations

import io
import zipfile

import pytest

from documind.core.errors import (
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from documind.domain.fakes import FakeObjectStore
from documind.domain.ports import ObjectStore
from documind.ingestion.validators import sanitize_upload_filename, validate_file_bytes
from documind.storage.object_store import sanitize_attachment_filename
from tests.doc_builders import (
    build_docx,
    build_malicious_xxe_docx,
    build_pdf,
    build_zip_bomb_docx,
)


def test_valid_pdf_and_docx_accepted() -> None:
    pdf = build_pdf(["Hello world page 1 " * 5])
    docx_bytes = build_docx([("heading1", "Policy"), ("p", "Annual leave rules.")])

    assert validate_file_bytes("policy.pdf", pdf, max_upload_bytes=5_000_000) == "pdf"
    assert validate_file_bytes("handbook.docx", docx_bytes, max_upload_bytes=5_000_000) == "docx"


def test_rejects_empty_and_oversized_files() -> None:
    with pytest.raises(ValidationError) as empty_exc:
        validate_file_bytes("empty.pdf", b"", max_upload_bytes=1024)
    assert empty_exc.value.code == "EMPTY_FILE"

    pdf = build_pdf(["Large page"])
    with pytest.raises(PayloadTooLargeError):
        validate_file_bytes("big.pdf", pdf, max_upload_bytes=10)


def test_rejects_renamed_executable_and_plain_zip() -> None:
    fake_exe = b"MZ\x90\x00\x03\x00\x00\x00PE_EXECUTABLE"
    with pytest.raises(UnsupportedMediaTypeError):
        validate_file_bytes("malware.pdf", fake_exe, max_upload_bytes=1024 * 1024)
    with pytest.raises(UnsupportedMediaTypeError):
        validate_file_bytes("malware.docx", fake_exe, max_upload_bytes=1024 * 1024)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "not a docx")
    with pytest.raises(UnsupportedMediaTypeError):
        validate_file_bytes("fake.docx", buf.getvalue(), max_upload_bytes=1024 * 1024)


def test_rejects_docx_zip_bomb() -> None:
    bomb = build_zip_bomb_docx(12_000_000)
    with pytest.raises(ValidationError) as exc:
        validate_file_bytes("bomb.docx", bomb, max_upload_bytes=25 * 1024 * 1024)
    assert exc.value.code == "INVALID_ARCHIVE"


def test_rejects_malicious_xxe_and_billion_laughs_docx() -> None:
    xxe_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "http://169.254.169.254/latest/meta-data/">]>'
        "<w:document><w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>"
    )
    xxe_docx = build_malicious_xxe_docx(xxe_xml)
    with pytest.raises(ValidationError) as exc1:
        validate_file_bytes("xxe.docx", xxe_docx, max_upload_bytes=5 * 1024 * 1024)
    assert exc1.value.code == "INVALID_ARCHIVE"

    laughs_xml = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]>'
        "<doc>&lol2;</doc>"
    )
    laughs_docx = build_malicious_xxe_docx(laughs_xml)
    with pytest.raises(ValidationError) as exc2:
        validate_file_bytes("laughs.docx", laughs_docx, max_upload_bytes=5 * 1024 * 1024)
    assert exc2.value.code == "INVALID_ARCHIVE"


def test_filename_sanitization() -> None:
    assert sanitize_upload_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_attachment_filename('evil"\r\n;name.pdf') == "evil_name.pdf"


async def test_fake_object_store_roundtrip() -> None:
    store = FakeObjectStore()
    assert isinstance(store, ObjectStore)
    await store.ensure_bucket()
    await store.put("ws/doc/original", b"hello", "application/pdf")
    assert await store.get("ws/doc/original") == b"hello"
    url = await store.signed_url("ws/doc/original", 300, filename="leave.pdf")
    assert "attachment=leave.pdf" in url
    await store.delete("ws/doc/original")
    with pytest.raises(FileNotFoundError):
        await store.get("ws/doc/original")
