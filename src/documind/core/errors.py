"""Application error types and error envelope.

Error response format follows PRD §9.1:
    {"error": {"code": "...", "message": "...", "request_id": "..."}}
"""

from __future__ import annotations

from typing import Any


class DocuMindError(Exception):
    """Base exception for all DocuMind errors."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 500,
        *,
        detail: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail or {}
        super().__init__(message)


class NotFoundError(DocuMindError):
    """Resource not found (or not accessible to the requester)."""

    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__(code="NOT_FOUND", message=message, status_code=404)


class ValidationError(DocuMindError):
    """Input validation failure."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code=code, message=message, status_code=422)


class AuthenticationError(DocuMindError):
    """Authentication failure."""

    def __init__(self, message: str = "Authentication required") -> None:
        super().__init__(code="UNAUTHORIZED", message=message, status_code=401)


class ForbiddenError(DocuMindError):
    """Forbidden request (used for CSRF/origin checks, never tenant resources)."""

    def __init__(self, code: str = "FORBIDDEN", message: str = "Forbidden") -> None:
        super().__init__(code=code, message=message, status_code=403)


class ConflictError(DocuMindError):
    """Resource conflict (e.g. duplicate email)."""

    def __init__(self, code: str = "CONFLICT", message: str = "Resource conflict") -> None:
        super().__init__(code=code, message=message, status_code=409)


class PayloadTooLargeError(DocuMindError):
    """Upload payload exceeds configured limit."""

    def __init__(self, message: str = "File exceeds maximum allowed size.") -> None:
        super().__init__(code="FILE_TOO_LARGE", message=message, status_code=413)


class UnsupportedMediaTypeError(DocuMindError):
    """Uploaded file type or signature is unsupported."""

    def __init__(self, message: str = "Unsupported file type.") -> None:
        super().__init__(code="UNSUPPORTED_FILE_TYPE", message=message, status_code=415)


class LeaseLostError(Exception):
    """Raised when a worker loses lease ownership on an ingestion job."""


class DocumentDeletedDuringIngestionError(Exception):
    """Raised when a document is soft-deleted while an ingestion job is running."""


class PermanentIngestionError(Exception):
    """Non-retryable ingestion failure (e.g. NO_TEXT_LAYER, TOO_MANY_PAGES)."""

    def __init__(self, error_code: str, detail: str) -> None:
        self.error_code = error_code
        self.detail = detail
        super().__init__(detail)


class TransientIngestionError(Exception):
    """Retryable ingestion failure (e.g. temporary ObjectStore or network failure)."""

    def __init__(self, error_code: str, detail: str) -> None:
        self.error_code = error_code
        self.detail = detail
        super().__init__(detail)


class RateLimitError(DocuMindError):
    """Rate limit exceeded."""

    def __init__(self, retry_after: int = 60) -> None:
        safe_retry = max(1, int(retry_after))
        super().__init__(
            code="RATE_LIMITED",
            message="Rate limit exceeded.",
            status_code=429,
            detail={"retry_after": safe_retry},
        )


class QuotaExceededError(DocuMindError):
    """Daily application token admission quota exceeded."""

    def __init__(
        self,
        retry_after: int = 3600,
        *,
        message: str = "Daily token quota exceeded.",
    ) -> None:
        safe_retry = max(1, int(retry_after))
        super().__init__(
            code="QUOTA_EXCEEDED",
            message=message,
            status_code=429,
            detail={"retry_after": safe_retry},
        )


class ServiceUnavailableError(DocuMindError):
    """Dependent retrieval or backend service unavailable."""

    def __init__(
        self,
        message: str = "Service temporarily unavailable.",
        *,
        code: str = "RETRIEVAL_UNAVAILABLE",
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code=code, message=message, status_code=503, detail=detail)


def error_envelope(code: str, message: str, request_id: str = "") -> dict[str, Any]:
    """Build the standard error response envelope (PRD §9.1)."""
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
        }
    }
