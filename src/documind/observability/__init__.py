"""Optional, privacy-preserving observability package for DocuMind (Slice 8.2.1)."""

from documind.observability.base import (
    ALLOWED_TRACE_METADATA_KEYS,
    NOOP_SPAN,
    NOOP_TRACER,
    NoOpSpan,
    NoOpTracer,
    ObservabilityTracer,
    ObservationLevel,
    ObservationSpan,
    has_active_trace,
    sanitize_cost_details,
    sanitize_trace_metadata,
    sanitize_usage_details,
    to_w3c_trace_id,
)
from documind.observability.langfuse_tracer import (
    LangfuseClientProtocol,
    LangfuseTracer,
    build_ingestion_tracer,
    build_tracer,
    documind_mask_data,
    documind_mask_otel_spans,
)

__all__ = [
    "ALLOWED_TRACE_METADATA_KEYS",
    "NOOP_SPAN",
    "NOOP_TRACER",
    "LangfuseClientProtocol",
    "LangfuseTracer",
    "NoOpSpan",
    "NoOpTracer",
    "ObservabilityTracer",
    "ObservationLevel",
    "ObservationSpan",
    "build_ingestion_tracer",
    "build_tracer",
    "documind_mask_data",
    "documind_mask_otel_spans",
    "has_active_trace",
    "sanitize_cost_details",
    "sanitize_trace_metadata",
    "sanitize_usage_details",
    "to_w3c_trace_id",
]
