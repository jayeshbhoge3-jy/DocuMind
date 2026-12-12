"""Assistant message feedback application service (Phase 8, Slice 8.3.1)."""

from __future__ import annotations

from uuid import UUID

from documind.core.errors import ValidationError
from documind.core.logging import get_logger
from documind.domain.models import DeletedFeedbackDTO, FeedbackDTO, FeedbackRating
from documind.observability import NOOP_TRACER, ObservabilityTracer, to_w3c_trace_id
from documind.storage.feedback_repository import FeedbackRepository

logger = get_logger(__name__)

MAX_FEEDBACK_REASON_CHARS = 1000
MAX_FEEDBACK_REASON_BYTES = 4096
FEEDBACK_SCORE_NAME = "user_feedback"
FEEDBACK_STATUS_SCORE_NAME = "user_feedback_status"


def validate_feedback_rating(rating: str) -> FeedbackRating:
    """Validate discrete feedback rating values cleanly."""
    if rating == "up":
        return "up"
    if rating == "down":
        return "down"
    raise ValidationError(
        "INVALID_FEEDBACK_RATING",
        "Feedback rating must be 'up' or 'down'.",
    )


def normalize_feedback_reason(reason: str | None) -> str | None:
    """Trim optional feedback comments, collapsing blank strings and enforcing size bounds."""
    if reason is None:
        return None
    trimmed = reason.strip()
    if not trimmed:
        return None
    if len(trimmed) > MAX_FEEDBACK_REASON_CHARS:
        raise ValidationError(
            "INVALID_FEEDBACK_REASON",
            f"Feedback reason must be at most {MAX_FEEDBACK_REASON_CHARS} characters.",
        )
    if len(trimmed.encode("utf-8")) > MAX_FEEDBACK_REASON_BYTES:
        raise ValidationError(
            "INVALID_FEEDBACK_REASON",
            f"Feedback reason must be at most {MAX_FEEDBACK_REASON_BYTES} UTF-8 bytes.",
        )
    return trimmed


class FeedbackService:
    """Orchestrates tenant-safe feedback submission/withdrawal with privacy-safe telemetry."""

    def __init__(
        self,
        *,
        feedback_repo: FeedbackRepository,
        tracer: ObservabilityTracer = NOOP_TRACER,
    ) -> None:
        self._feedback_repo = feedback_repo
        self._tracer = tracer

    async def submit_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
        rating: str,
        reason: str | None = None,
    ) -> FeedbackDTO:
        """Validate and atomically persist feedback for an authorized assistant message."""
        valid_rating = validate_feedback_rating(rating)
        clean_reason = normalize_feedback_reason(reason)

        submission = await self._feedback_repo.upsert_feedback(
            workspace_id=workspace_id,
            user_id=user_id,
            message_id=message_id,
            rating=valid_rating,
            reason=clean_reason,
        )
        self._emit_feedback_scores(
            workspace_id=workspace_id,
            conversation_id=submission.conversation_id,
            feedback=submission.feedback,
            trace_id=submission.trace_id,
        )
        # Never log raw reason text, score payloads, or internal trace_id
        logger.info(
            "feedback_submitted",
            workspace_id=str(workspace_id),
            conversation_id=str(submission.conversation_id),
            message_id=str(submission.feedback.message_id),
            rating=submission.feedback.rating,
            has_reason=submission.feedback.reason is not None,
            reason_len=(
                len(submission.feedback.reason) if submission.feedback.reason is not None else 0
            ),
            has_trace=submission.trace_id is not None,
        )
        return submission.feedback

    async def withdraw_feedback(
        self,
        *,
        workspace_id: UUID,
        user_id: UUID,
        message_id: UUID,
    ) -> bool:
        """Delete user's feedback for an authorized assistant message idempotently."""
        deleted = await self._feedback_repo.delete_feedback(
            workspace_id=workspace_id,
            user_id=user_id,
            message_id=message_id,
        )
        if deleted is not None:
            await self._withdraw_feedback_scores(
                workspace_id=workspace_id,
                deleted=deleted,
            )
        logger.info(
            "feedback_withdrawn",
            workspace_id=str(workspace_id),
            message_id=str(message_id),
            deleted=deleted is not None,
            has_trace=(deleted is not None and deleted.trace_id is not None),
        )
        return deleted is not None

    def _emit_feedback_scores(
        self,
        *,
        workspace_id: UUID,
        conversation_id: UUID,
        feedback: FeedbackDTO,
        trace_id: str | None,
    ) -> None:
        if not self._tracer.enabled or not trace_id:
            return
        try:
            w3c_trace_id = to_w3c_trace_id(trace_id)
        except Exception as exc:
            logger.warning("feedback_langfuse_invalid_trace_id", error_type=type(exc).__name__)
            return

        numeric_value = 1.0 if feedback.rating == "up" else 0.0
        metadata = {
            "workspace_id": str(workspace_id),
            "conversation_id": str(conversation_id),
            "message_id": str(feedback.message_id),
        }
        try:
            self._tracer.record_score(
                name=FEEDBACK_SCORE_NAME,
                value=numeric_value,
                data_type="NUMERIC",
                trace_id=w3c_trace_id,
                score_id=f"fb-{feedback.id}",
                timestamp=feedback.created_at,
                metadata=metadata,
            )
            self._tracer.record_score(
                name=FEEDBACK_STATUS_SCORE_NAME,
                value=feedback.rating,
                data_type="CATEGORICAL",
                trace_id=w3c_trace_id,
                score_id=f"fb-status-{feedback.id}",
                timestamp=feedback.created_at,
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning("feedback_langfuse_score_failed", error_type=type(exc).__name__)

    async def _withdraw_feedback_scores(
        self,
        *,
        workspace_id: UUID,
        deleted: DeletedFeedbackDTO,
    ) -> None:
        """Best-effort Langfuse withdrawal telemetry after authoritative PG delete.

        Emits categorical `user_feedback_status="withdrawn"` (no numeric sentinel) and
        requests bounded REST deletion of `fb-{id}`. Because Langfuse score ingestion lags
        asynchronously and DocuMind has no background retry queue, deletion can race (404)
        or fail transiently without compromising PostgreSQL authority.
        """
        if not self._tracer.enabled or not deleted.trace_id:
            return
        try:
            w3c_trace_id = to_w3c_trace_id(deleted.trace_id)
        except Exception as exc:
            logger.warning("feedback_langfuse_invalid_trace_id", error_type=type(exc).__name__)
            return

        metadata = {
            "workspace_id": str(workspace_id),
            "conversation_id": str(deleted.conversation_id),
            "message_id": str(deleted.message_id),
        }
        try:
            self._tracer.record_score(
                name=FEEDBACK_STATUS_SCORE_NAME,
                value="withdrawn",
                data_type="CATEGORICAL",
                trace_id=w3c_trace_id,
                score_id=f"fb-status-{deleted.id}",
                timestamp=deleted.created_at,
                metadata=metadata,
            )
        except Exception as exc:
            logger.warning(
                "feedback_langfuse_withdraw_status_failed", error_type=type(exc).__name__
            )

        try:
            await self._tracer.delete_score(
                score_id=f"fb-{deleted.id}",
                flush_first=True,
            )
        except Exception as exc:
            logger.warning(
                "feedback_langfuse_withdraw_delete_failed", error_type=type(exc).__name__
            )
