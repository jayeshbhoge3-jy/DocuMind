"""Deterministic synthetic PDF/DOCX corpus generator and dataset integrity validator."""

from __future__ import annotations

import hashlib
import io
import json
import re
import textwrap
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

import docx

from documind.domain.models import ChunkDraft
from documind.evaluation._corpus_data import (
    CORPUS_DOC_SPECS,
    DocBlock,
    SyntheticDocSpec,
    build_golden_v1_samples,
)
from documind.evaluation.schemas import (
    EVALUATION_CATEGORIES,
    CorpusManifest,
    CorpusManifestEntry,
    DatasetValidationReport,
    GoldenSample,
    VerificationMetadata,
)
from documind.ingestion.chunker import chunk_sections, make_chunker_version
from documind.ingestion.extractors import extract_docx, extract_pdf

EVAL_WORKSPACE_ID = uuid5(NAMESPACE_URL, "documind:eval:workspace:v1")
_FIXED_EPOCH_DT = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
_FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
_WS_COLLAPSE_RE = re.compile(r"\s+")


def eval_doc_uuid(doc_id: str) -> UUID:
    """Return deterministic UUID for a corpus document identifier."""
    return uuid5(NAMESPACE_URL, f"documind:eval:doc:{doc_id}")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_deterministic_pdf(pages: tuple[tuple[str, ...], ...]) -> bytes:
    """Build a multi-page PDF 1.4 document with wrapped lines and zero timestamps."""
    objects: list[bytes] = []
    page_ids = [4 + idx * 2 for idx in range(len(pages))]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for idx, paragraphs in enumerate(pages):
        page_obj_id = 4 + idx * 2
        content_obj_id = page_obj_id + 1

        wrapped_lines: list[str] = []
        for para in paragraphs:
            wrapped_lines.extend(
                textwrap.wrap(para, width=84, break_on_hyphens=False, break_long_words=False)
                or [""]
            )
            wrapped_lines.append("")

        line_cmds = [f"({_pdf_escape(line)}) Tj T*" for line in wrapped_lines]
        stream_str = "BT\n/F1 10 Tf\n54 740 Td\n14 TL\n" + "\n".join(line_cmds) + "\nET\n"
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


def _build_deterministic_docx(blocks: tuple[DocBlock, ...]) -> bytes:
    """Build a byte-reproducible DOCX archive with fixed ZIP & core metadata."""
    document = docx.Document()
    props = document.core_properties
    props.author = "DocuMind Eval"
    props.last_modified_by = "DocuMind Eval"
    props.created = _FIXED_EPOCH_DT.replace(tzinfo=None)
    props.modified = _FIXED_EPOCH_DT.replace(tzinfo=None)

    for kind, value in blocks:
        if kind == "heading1" and isinstance(value, str):
            document.add_heading(value, level=1)
        elif kind == "heading2" and isinstance(value, str):
            document.add_heading(value, level=2)
        elif kind == "heading3" and isinstance(value, str):
            document.add_heading(value, level=3)
        elif kind == "p" and isinstance(value, str):
            document.add_paragraph(value)
        elif kind == "table" and isinstance(value, list) and value:
            table = document.add_table(rows=len(value), cols=len(value[0]))
            for r_idx, row in enumerate(value):
                for c_idx, cell_text in enumerate(row):
                    table.cell(r_idx, c_idx).text = cell_text

    raw_buf = io.BytesIO()
    document.save(raw_buf)
    raw_buf.seek(0)

    normalized_buf = io.BytesIO()
    with (
        zipfile.ZipFile(raw_buf, "r") as zin,
        zipfile.ZipFile(normalized_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in sorted(zin.infolist(), key=lambda info: info.filename):
            zinfo = zipfile.ZipInfo(filename=item.filename, date_time=_FIXED_ZIP_TIME)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.external_attr = 0o644 << 16
            zout.writestr(zinfo, zin.read(item.filename))

    return normalized_buf.getvalue()


def render_corpus_document(spec: SyntheticDocSpec) -> bytes:
    """Render one synthetic corpus document deterministically into PDF or DOCX bytes."""
    if spec.kind == "pdf":
        return _build_deterministic_pdf(spec.pdf_pages)
    return _build_deterministic_docx(spec.docx_blocks)


def extract_and_chunk_document(
    *,
    doc_id: str,
    kind: str,
    raw_bytes: bytes,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple[int, int | None, list[ChunkDraft]]:
    """Run DocuMind's production extractor and deterministic chunker on corpus bytes."""
    sections = extract_pdf(raw_bytes) if kind == "pdf" else extract_docx(raw_bytes)
    page_count = (
        len({sec.page for sec in sections if sec.page is not None}) if kind == "pdf" else None
    )
    chunks = chunk_sections(
        eval_doc_uuid(doc_id),
        EVAL_WORKSPACE_ID,
        sections,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return len(sections), page_count, chunks


def generate_corpus(
    corpus_dir: Path,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> CorpusManifest:
    """Write all 12 deterministic corpus documents and manifest.json to corpus_dir."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    chunker_version = make_chunker_version(chunk_size, chunk_overlap)
    entries: list[CorpusManifestEntry] = []

    for spec in CORPUS_DOC_SPECS:
        doc_bytes = render_corpus_document(spec)
        sha256 = hashlib.sha256(doc_bytes).hexdigest()
        section_count, page_count, chunks = extract_and_chunk_document(
            doc_id=spec.doc_id,
            kind=spec.kind,
            raw_bytes=doc_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        out_path = corpus_dir / spec.filename
        out_path.write_bytes(doc_bytes)
        entries.append(
            CorpusManifestEntry(
                doc_id=spec.doc_id,
                filename=spec.filename,
                kind=spec.kind,
                sha256=sha256,
                size_bytes=len(doc_bytes),
                page_count=page_count,
                section_count=section_count,
                chunk_count=len(chunks),
                chunker_version=chunker_version,
                contains_prompt_injection=spec.contains_prompt_injection,
            )
        )

    manifest = CorpusManifest(
        corpus_version="corpus_v1",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunker_version=chunker_version,
        documents=tuple(entries),
    )
    manifest_json = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    (corpus_dir / "manifest.json").write_text(manifest_json, encoding="utf-8")
    return manifest


def load_manifest(corpus_dir: Path) -> CorpusManifest:
    """Load and strictly validate corpus manifest.json."""
    manifest_path = corpus_dir / "manifest.json"
    return CorpusManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def load_dataset(dataset_path: Path) -> list[GoldenSample]:
    """Load and validate JSONL evaluation samples, enforcing unique sample IDs."""
    samples: list[GoldenSample] = []
    seen_ids: set[str] = set()
    lines = dataset_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        sample = GoldenSample.model_validate_json(stripped)
        if sample.sample_id in seen_ids:
            msg = f"Duplicate sample_id {sample.sample_id!r} at line {line_no}."
            raise ValueError(msg)
        seen_ids.add(sample.sample_id)
        samples.append(sample)
    return samples


def _normalize_for_match(text: str) -> str:
    return _WS_COLLAPSE_RE.sub(" ", text).strip().lower()


def validate_dataset(
    dataset_path: Path,
    corpus_dir: Path,
    *,
    min_samples: int = 60,
    require_all_categories: bool = True,
) -> DatasetValidationReport:
    """Verify corpus SHA-256 integrity, chunk counts, sample schemas, and evidence matches."""
    errors: list[str] = []
    manifest = load_manifest(corpus_dir)

    chunks_by_doc_id: dict[str, list[ChunkDraft]] = {}
    entries_by_doc_id: dict[str, CorpusManifestEntry] = {}
    total_chunks = 0

    for entry in manifest.documents:
        entries_by_doc_id[entry.doc_id] = entry
        doc_path = corpus_dir / entry.filename
        if not doc_path.is_file():
            errors.append(f"Missing corpus file: {entry.filename} ({entry.doc_id})")
            continue

        raw_bytes = doc_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != entry.sha256:
            errors.append(
                f"SHA-256 mismatch for {entry.filename}: expected {entry.sha256}, got {actual_sha}"
            )
        if len(raw_bytes) != entry.size_bytes:
            errors.append(
                f"Size mismatch for {entry.filename}: "
                f"expected {entry.size_bytes}, got {len(raw_bytes)}"
            )

        section_count, page_count, chunks = extract_and_chunk_document(
            doc_id=entry.doc_id,
            kind=entry.kind,
            raw_bytes=raw_bytes,
            chunk_size=manifest.chunk_size,
            chunk_overlap=manifest.chunk_overlap,
        )
        if section_count != entry.section_count:
            errors.append(
                f"Section count mismatch for {entry.filename}: "
                f"expected {entry.section_count}, got {section_count}"
            )
        if page_count != entry.page_count:
            errors.append(
                f"Page count mismatch for {entry.filename}: "
                f"expected {entry.page_count}, got {page_count}"
            )
        if len(chunks) != entry.chunk_count:
            errors.append(
                f"Chunk count mismatch for {entry.filename}: "
                f"expected {entry.chunk_count}, got {len(chunks)}"
            )
        chunks_by_doc_id[entry.doc_id] = chunks
        total_chunks += len(chunks)

    samples: list[GoldenSample] = []
    seen_ids: set[str] = set()
    raw_lines = dataset_path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            sample = GoldenSample.model_validate_json(stripped)
        except Exception as exc:
            errors.append(f"Line {line_no} schema error: {exc}")
            continue
        if sample.sample_id in seen_ids:
            errors.append(f"Duplicate sample_id {sample.sample_id!r} at line {line_no}")
            continue
        seen_ids.add(sample.sample_id)
        samples.append(sample)

    if len(samples) < min_samples:
        errors.append(f"Dataset has {len(samples)} samples; minimum required is {min_samples}.")

    category_counts = {cat: 0 for cat in EVALUATION_CATEGORIES}
    for sample in samples:
        category_counts[sample.category] += 1
    missing_categories = [cat for cat, count in category_counts.items() if count == 0]
    if require_all_categories and missing_categories:
        errors.append(f"Missing evaluation categories: {', '.join(missing_categories)}")

    resolved_chunk_ids: dict[str, tuple[str, ...]] = {}
    verified_refs = 0

    for sample in samples:
        matched_ids_for_sample: list[str] = []
        for ref_idx, ref in enumerate(sample.evidence):
            manifest_entry = entries_by_doc_id.get(ref.doc_id)
            if manifest_entry is None:
                errors.append(
                    f"{sample.sample_id} evidence[{ref_idx}]: unknown doc_id {ref.doc_id!r}"
                )
                continue
            if manifest_entry.filename != ref.filename:
                errors.append(
                    f"{sample.sample_id} evidence[{ref_idx}]: filename {ref.filename!r} "
                    f"does not match manifest {manifest_entry.filename!r}"
                )
                continue

            doc_chunks = chunks_by_doc_id.get(ref.doc_id, [])
            loc_chunks = [
                ch
                for ch in doc_chunks
                if (ref.page is None or ch.page == ref.page)
                and (ref.heading is None or ch.heading == ref.heading)
            ]
            if not loc_chunks:
                errors.append(
                    f"{sample.sample_id} evidence[{ref_idx}]: no extracted chunks for "
                    f"{ref.filename} (page={ref.page}, heading={ref.heading!r})"
                )
                continue

            needles = [_normalize_for_match(sub) for sub in ref.expected_substrings]
            matching_chunks = [
                ch
                for ch in loc_chunks
                if all(needle in _normalize_for_match(ch.content) for needle in needles)
            ]
            if not matching_chunks:
                errors.append(
                    f"{sample.sample_id} evidence[{ref_idx}]: expected_substrings "
                    f"{ref.expected_substrings!r} not found in {ref.filename} "
                    f"(page={ref.page}, heading={ref.heading!r})"
                )
                continue

            verified_refs += 1
            for ch in matching_chunks:
                cid = str(ch.id)
                if cid not in matched_ids_for_sample:
                    matched_ids_for_sample.append(cid)

        if sample.category == "multi_chunk" and len(set(matched_ids_for_sample)) < 2:
            errors.append(
                f"{sample.sample_id}: multi_chunk sample resolved to fewer than 2 distinct chunks "
                f"({len(set(matched_ids_for_sample))})"
            )

        resolved_chunk_ids[sample.sample_id] = tuple(matched_ids_for_sample)

    return DatasetValidationReport(
        dataset_version="golden_v1",
        total_samples=len(samples),
        category_counts=category_counts,
        verified_chunks_count=total_chunks,
        verified_evidence_refs=verified_refs,
        resolved_chunk_ids_by_sample=resolved_chunk_ids,
        errors=tuple(errors),
    )


def write_golden_dataset(dataset_path: Path, corpus_dir: Path) -> DatasetValidationReport:
    """Generate golden_v1.jsonl cleanly and verify every sample against corpus_dir."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    raw_samples = build_golden_v1_samples()
    validated_samples = [
        sample.model_copy(
            update={
                "verification": VerificationMetadata(
                    status="auto_validated",
                    human_reviewed=False,
                    auto_evidence_validated=True,
                    author=sample.verification.author,
                    reviewed_by=None,
                )
            }
        )
        for sample in raw_samples
    ]
    jsonl_body = "\n".join(sample.model_dump_json() for sample in validated_samples) + "\n"
    dataset_path.write_text(jsonl_body, encoding="utf-8")

    report = validate_dataset(dataset_path, corpus_dir)
    if not report.is_valid:
        joined = "\n".join(report.errors)
        msg = f"Generated golden dataset failed validation:\n{joined}"
        raise ValueError(msg)
    return report
