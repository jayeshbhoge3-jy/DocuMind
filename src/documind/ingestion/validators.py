"""Upload validation, magic-byte inspection, DOCX zip-bomb & XXE defense."""

from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree as DefusedET
from defusedxml.common import DefusedXmlException

from documind.core.errors import (
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)

MAX_ZIP_ENTRIES = 1000
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_ZIP_COMPRESSION_RATIO = 100.0
STREAM_CHUNK_BYTES = 64 * 1024  # 64 KB
SPOOL_RAM_CAP_BYTES = 2 * 1024 * 1024  # 2 MB RAM spill threshold per staged part

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"

CONTENT_TYPES: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


class AsyncReadableFile(Protocol):
    """Minimal protocol matching FastAPI UploadFile for streaming preflight."""

    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...
    async def close(self) -> None: ...


@dataclass
class StagedUpload:
    """Bounded temporary staged file from preflight pass."""

    filename: str
    spool: tempfile.SpooledTemporaryFile[bytes]
    size_bytes: int
    sha256: str

    def read_bytes(self) -> bytes:
        self.spool.seek(0)
        return self.spool.read()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.spool.close()


def sanitize_upload_filename(filename: str | None) -> str:
    """Strip directory traversal components from client-supplied filenames."""
    name = Path(filename or "unnamed").name.strip()
    return name or "unnamed"


async def stage_upload_preflight(
    upload: AsyncReadableFile,
    *,
    max_file_bytes: int,
    remaining_request_bytes: int,
) -> StagedUpload:
    """Stream one UploadFile into a bounded SpooledTemporaryFile while enforcing size limits.

    Aborts immediately if per-file or cumulative request size limits are exceeded,
    cleaning up the temp spool before raising PayloadTooLargeError (413).
    """
    safe_name = sanitize_upload_filename(upload.filename)
    spool = tempfile.SpooledTemporaryFile(  # noqa: SIM115
        max_size=SPOOL_RAM_CAP_BYTES, mode="w+b"
    )
    hasher = hashlib.sha256()
    total = 0

    try:
        while True:
            chunk = await upload.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_file_bytes:
                limit_mb = max_file_bytes // (1024 * 1024)
                raise PayloadTooLargeError(
                    f"File '{safe_name}' exceeds maximum size of {limit_mb} MB."
                )
            if total > remaining_request_bytes:
                raise PayloadTooLargeError("Total upload request exceeds maximum allowed size.")
            hasher.update(chunk)
            spool.write(chunk)
        spool.seek(0)
    except Exception:
        spool.close()
        raise

    return StagedUpload(
        filename=safe_name,
        spool=spool,
        size_bytes=total,
        sha256=hasher.hexdigest(),
    )


def validate_docx_archive(data: bytes) -> None:
    """Validate DOCX ZIP structure, defend against zip bombs, and block XML/XXE attacks."""
    if not data.startswith(_ZIP_MAGIC):
        raise UnsupportedMediaTypeError("Invalid DOCX file signature.")

    try:
        zf = zipfile.ZipFile(io.BytesIO(data), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValidationError("INVALID_ARCHIVE", "Corrupt or invalid DOCX archive.") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValidationError("INVALID_ARCHIVE", "DOCX archive contains too many entries.")

        names = {info.filename for info in infos}
        if "word/document.xml" not in names:
            raise UnsupportedMediaTypeError("Archive is not a valid DOCX document.")

        declared_uncompressed = sum(max(info.file_size, 0) for info in infos)
        if declared_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ValidationError("INVALID_ARCHIVE", "DOCX uncompressed size exceeds safety limit.")

        compressed_size = max(len(data), 1)
        if (declared_uncompressed / compressed_size) > MAX_ZIP_COMPRESSION_RATIO:
            raise ValidationError(
                "INVALID_ARCHIVE", "DOCX compression ratio exceeds safety threshold."
            )

        # Streaming byte-counted decompression + defusedxml XXE/DTD verification
        actual_uncompressed = 0
        for info in infos:
            if info.is_dir():
                continue
            entry_buf = bytearray() if info.filename.lower().endswith((".xml", ".rels")) else None
            with zf.open(info, mode="r") as member:
                while True:
                    chunk = member.read(STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    actual_uncompressed += len(chunk)
                    if actual_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                        raise ValidationError(
                            "INVALID_ARCHIVE",
                            "DOCX uncompressed content exceeds safety limit.",
                        )
                    if entry_buf is not None:
                        entry_buf.extend(chunk)

            if entry_buf is not None:
                try:
                    DefusedET.fromstring(bytes(entry_buf))
                except (DefusedXmlException, ParseError) as exc:
                    raise ValidationError(
                        "INVALID_ARCHIVE",
                        "DOCX contains unsafe or malformed XML content.",
                    ) from exc


def validate_file_bytes(filename: str | None, data: bytes, *, max_upload_bytes: int) -> str:
    """Validate uploaded file size, extension, signature, and archive safety.

    Returns canonical kind ('pdf' or 'docx').
    """
    if len(data) == 0:
        raise ValidationError("EMPTY_FILE", "Uploaded file is empty.")

    if len(data) > max_upload_bytes:
        raise PayloadTooLargeError(f"Max file size is {max_upload_bytes // (1024 * 1024)} MB.")

    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        if not data.startswith(_PDF_MAGIC):
            raise UnsupportedMediaTypeError("File does not have a valid PDF signature.")
        return "pdf"

    if ext == ".docx":
        validate_docx_archive(data)
        return "docx"

    raise UnsupportedMediaTypeError("Only .pdf and .docx files are supported.")
