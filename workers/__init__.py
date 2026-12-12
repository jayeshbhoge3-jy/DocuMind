"""DocuMind background worker process.

The ingestion worker claims jobs from the PostgreSQL queue and runs
the extraction → chunking → embedding → indexing pipeline.

Actual worker loop implementation arrives in Phase 2 (Ingestion).
Entry point: python -m workers.ingest
"""
