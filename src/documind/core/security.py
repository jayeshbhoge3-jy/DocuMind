"""Security primitives: Argon2id password hashing, JWT sessions, CSRF origin validation.

Never logs passwords, hashes, JWTs, or secrets (PRD §10.5).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import jwt
from jwt import InvalidTokenError
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from documind.core.errors import AuthenticationError
from documind.core.settings import Settings

_password_hasher = PasswordHash((Argon2Hasher(),))
# Pre-computed Argon2id dummy hash for constant-time missing-user login checks
_DUMMY_HASH = _password_hasher.hash("documind-timing-protection-dummy-password")


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _password_hasher.verify(plain_password, password_hash)
    except Exception:
        return False


def dummy_verify_password(plain_password: str) -> None:
    """Perform a constant-time Argon2id check when the user record does not exist."""
    verify_password(plain_password, _DUMMY_HASH)


def create_access_token(user_id: UUID, settings: Settings) -> str:
    """Create a signed, short-lived JWT access token."""
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> UUID:
    """Validate JWT signature, expiry, and claims, returning the subject user UUID.

    Raises AuthenticationError on any invalid, expired, or malformed token.
    """
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "iat", "type"]},
        )
    except InvalidTokenError as exc:
        raise AuthenticationError("Invalid or expired session") from exc

    if payload.get("type") != "access":
        raise AuthenticationError("Invalid session token type")

    sub = payload.get("sub")
    if not isinstance(sub, str):
        raise AuthenticationError("Invalid session subject")

    try:
        return UUID(sub)
    except ValueError as exc:
        raise AuthenticationError("Invalid session subject") from exc


def extract_origin(origin: str | None, referer: str | None) -> str | None:
    """Extract normalized scheme://netloc origin from Origin or Referer header."""
    raw = origin.strip() if origin else None
    if not raw and referer:
        parsed = urlparse(referer.strip())
        if parsed.scheme and parsed.netloc:
            raw = f"{parsed.scheme}://{parsed.netloc}"
    if not raw:
        return None
    parsed_origin = urlparse(raw)
    if parsed_origin.scheme not in ("http", "https") or not parsed_origin.netloc:
        return None
    if parsed_origin.path not in ("", "/") or parsed_origin.query or parsed_origin.fragment:
        return None
    return f"{parsed_origin.scheme.lower()}://{parsed_origin.netloc.lower()}"


def validate_csrf_origin(
    origin: str | None,
    referer: str | None,
    allowed_origins: list[str],
) -> bool:
    """Return True if the request Origin/Referer matches one of allowed_origins."""
    normalized_origin = extract_origin(origin, referer)
    if normalized_origin is None:
        return False
    allowed = {o.strip().rstrip("/").lower() for o in allowed_origins}
    return normalized_origin in allowed
