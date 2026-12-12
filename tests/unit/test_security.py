"""Unit tests for Argon2id password hashing, JWT validation, and CSRF origin checks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt
import pytest

from documind.core.errors import AuthenticationError
from documind.core.security import (
    create_access_token,
    decode_access_token,
    dummy_verify_password,
    hash_password,
    validate_csrf_origin,
    verify_password,
)
from documind.core.settings import Settings


def _make_settings(*, expire_minutes: int = 60) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit-test-jwt-secret-at-least-32-bytes-long",
        jwt_expire_minutes=expire_minutes,
    )


def test_argon2id_hash_and_verify() -> None:
    hashed = hash_password("correct-horse-battery-staple")
    assert hashed.startswith("$argon2id$")
    assert verify_password("correct-horse-battery-staple", hashed) is True
    assert verify_password("wrong-password", hashed) is False
    assert verify_password("anything", "not-a-valid-hash") is False
    dummy_verify_password("missing-user-pw")


def test_jwt_roundtrip() -> None:
    settings = _make_settings()
    user_id = uuid4()
    token = create_access_token(user_id, settings)
    decoded = decode_access_token(token, settings)
    assert decoded == user_id


def test_jwt_rejects_expired_tampered_and_invalid_claims() -> None:
    settings = _make_settings()
    user_id = uuid4()

    # Expired token
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": str(user_id),
            "type": "access",
            "iat": int((now - timedelta(hours=2)).timestamp()),
            "exp": int((now - timedelta(hours=1)).timestamp()),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(expired, settings)

    # Wrong signature
    wrong_sig = jwt.encode(
        {
            "sub": str(user_id),
            "type": "access",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        "a-completely-different-secret-key-32-bytes",
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(wrong_sig, settings)

    # Wrong token type
    wrong_type = jwt.encode(
        {
            "sub": str(user_id),
            "type": "refresh",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(wrong_type, settings)

    # Non-UUID subject
    bad_sub = jwt.encode(
        {
            "sub": "not-a-uuid",
            "type": "access",
            "iat": int(now.timestamp()),
            "exp": int((now + timedelta(minutes=10)).timestamp()),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(AuthenticationError):
        decode_access_token(bad_sub, settings)


def test_csrf_origin_validation() -> None:
    allowed = ["http://localhost:5173", "http://localhost:8080"]

    assert validate_csrf_origin("http://localhost:5173", None, allowed) is True
    assert validate_csrf_origin("HTTP://LOCALHOST:8080", None, allowed) is True
    assert validate_csrf_origin(None, "http://localhost:5173/dashboard", allowed) is True

    # Missing both headers rejected
    assert validate_csrf_origin(None, None, allowed) is False
    # Evil origin and subdomain spoofing rejected
    assert validate_csrf_origin("https://evil.com", None, allowed) is False
    assert validate_csrf_origin("http://localhost:8080.evil.com", None, allowed) is False
    assert validate_csrf_origin(None, "https://evil.com/phish", allowed) is False
    assert validate_csrf_origin("http://localhost:5173/path", None, allowed) is False
