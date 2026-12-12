"""Unit tests for Slice 9.1: bounded auth rate limiting and security headers."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
from starlette.requests import Request

from documind.api.app import create_app
from documind.core.rate_limit import BoundedSlidingWindowLimiter, extract_client_ip
from documind.core.settings import Settings, get_settings
from documind.domain.models import UserDTO
from documind.storage.database import get_session


class _FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_request(
    *,
    client_host: str = "198.51.100.10",
    headers: dict[str, str] | None = None,
) -> Request:
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": raw_headers,
        "client": (client_host, 12345),
    }
    return Request(scope)


def test_bounded_sliding_window_limiter_enforces_limit_window_and_max_keys() -> None:
    clock = _FakeClock()
    limiter = BoundedSlidingWindowLimiter(max_keys=3, clock=clock)

    assert limiter.check_and_consume([("k1", 2, 60)]) is None
    assert limiter.check_and_consume([("k1", 2, 60)]) is None
    retry = limiter.check_and_consume([("k1", 2, 60)])
    assert retry == 60

    clock.advance(61.0)
    assert limiter.check_and_consume([("k1", 2, 60)]) is None

    # Bounded key eviction keeps memory capped at max_keys=3
    for i in range(10):
        assert limiter.check_and_consume([(f"ip:{i}", 5, 60)]) is None
    assert len(limiter) == 3


def test_bounded_limiter_multi_rule_is_atomic() -> None:
    clock = _FakeClock()
    limiter = BoundedSlidingWindowLimiter(max_keys=10, clock=clock)

    # Exhaust account bucket via a different IP
    assert limiter.check_and_consume([("ip:a", 5, 60), ("acct:x", 2, 60)]) is None
    assert limiter.check_and_consume([("ip:b", 5, 60), ("acct:x", 2, 60)]) is None

    # Now ip:c + acct:x fails on acct:x, and ip:c should not be consumed
    assert limiter.check_and_consume([("ip:c", 1, 60), ("acct:x", 2, 60)]) == 60
    assert limiter.check_and_consume([("ip:c", 1, 60)]) is None


def test_extract_client_ip_ignores_spoofed_headers_from_untrusted_peers() -> None:
    req = _make_request(
        client_host="198.51.100.10",
        headers={"X-Forwarded-For": "203.0.113.9, 10.0.0.1", "X-Real-IP": "203.0.113.8"},
    )
    assert extract_client_ip(req) == "198.51.100.10"
    assert (
        extract_client_ip(
            req,
            trust_proxy_headers=True,
            trusted_proxy_cidrs=["10.0.0.0/8"],
        )
        == "198.51.100.10"
    )


def test_extract_client_ip_resolves_trusted_proxy_chain_right_to_left() -> None:
    req = _make_request(
        client_host="10.0.0.5",
        headers={"X-Forwarded-For": "203.0.113.9, 10.0.0.1"},
    )
    assert (
        extract_client_ip(req, trust_proxy_headers=True, trusted_proxy_cidrs=["10.0.0.0/8"])
        == "203.0.113.9"
    )


def test_extract_client_ip_ignores_attacker_prepended_forwarded_hops() -> None:
    req = _make_request(
        client_host="10.0.0.5",
        headers={"X-Forwarded-For": "198.51.100.77, 203.0.113.9"},
    )
    assert (
        extract_client_ip(req, trust_proxy_headers=True, trusted_proxy_cidrs=["10.0.0.0/8"])
        == "203.0.113.9"
    )


def test_extract_client_ip_handles_malformed_and_ipv6_chains() -> None:
    malformed = _make_request(
        client_host="10.0.0.5",
        headers={"X-Forwarded-For": "not-an-ip", "X-Real-IP": "203.0.113.8"},
    )
    assert (
        extract_client_ip(malformed, trust_proxy_headers=True, trusted_proxy_cidrs=["10.0.0.0/8"])
        == "203.0.113.8"
    )

    ipv6 = _make_request(
        client_host="2001:db8:1::5",
        headers={"X-Forwarded-For": "2001:db8:2::9"},
    )
    assert (
        extract_client_ip(ipv6, trust_proxy_headers=True, trusted_proxy_cidrs=["2001:db8:1::/48"])
        == "2001:db8:2::9"
    )


def test_extract_client_ip_ignores_proxy_headers_without_trusted_cidrs() -> None:
    req = _make_request(
        client_host="10.0.0.5",
        headers={"X-Forwarded-For": "203.0.113.9", "X-Real-IP": "203.0.113.8"},
    )
    assert extract_client_ip(req, trust_proxy_headers=True) == "10.0.0.5"


def test_production_rejects_disabled_auth_rate_limits() -> None:
    with pytest.raises(ValidationError, match="AUTH_RATE_LIMIT"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            embedding_provider="openai",
            auth_rate_limit_login_per_min=0,
        )


def _production_settings(**overrides: object) -> Settings:
    baseline: dict[str, object] = {
        "_env_file": None,
        "environment": "production",
        "database_url": "postgresql+asyncpg://user:pass@db:5432/documind",
        "jwt_secret": "unit_test_production_jwt_secret_value_32_plus",
        "llm_provider": "groq",
        "groq_api_key": "gsk-dummy-prod",
        "allowed_origins": ["https://app.documind.example.com"],
        "object_store_access_key": "test-access-key",
        "object_store_secret_key": "test-secret-key",
    }
    baseline.update(overrides)
    return Settings(**baseline)  # type: ignore[arg-type]


def test_production_requires_https_origins_and_normalizes_them() -> None:
    settings = _production_settings(allowed_origins=["https://APP.documind.example.com/"])
    assert settings.allowed_origins == ["https://app.documind.example.com"]

    for bad_origin in (
        "http://app.documind.example.com",
        "https://localhost:5173",
        "https://127.0.0.1:5173",
        "https://10.0.0.5",
        "https://[::1]:5173",
        "*",
        "null",
        "https://user:pass@example.com",
        "https://app.documind.example.com/dashboard",
    ):
        with pytest.raises(ValidationError, match="ALLOWED_ORIGINS"):
            _production_settings(allowed_origins=[bad_origin])

    with pytest.raises(ValidationError, match="ALLOWED_ORIGINS"):
        _production_settings(allowed_origins=[])


def test_production_requires_s3_credentials_or_explicit_iam_role() -> None:
    with pytest.raises(ValidationError, match="OBJECT_STORE_ACCESS_KEY"):
        _production_settings(object_store_access_key="", object_store_secret_key="")
    with pytest.raises(ValidationError, match="OBJECT_STORE_ACCESS_KEY"):
        _production_settings(object_store_secret_key="")
    with pytest.raises(ValidationError, match="OBJECT_STORE_ACCESS_KEY"):
        _production_settings(object_store_access_key="")

    iam_settings = _production_settings(
        object_store_access_key="",
        object_store_secret_key="",
        object_store_use_iam_role=True,
    )
    assert iam_settings.object_store_use_iam_role is True

    with pytest.raises(ValidationError, match="must be empty"):
        _production_settings(object_store_use_iam_role=True)

    with pytest.raises(ValidationError, match="OBJECT_STORE_BUCKET"):
        _production_settings(object_store_bucket="   ")


def test_production_embedding_base_url_must_be_https_and_verified() -> None:
    with pytest.raises(ValidationError, match="EMBEDDING_BASE_URL must use https"):
        _production_settings(embedding_base_url="http://embedding.example.com/v1")
    with pytest.raises(ValidationError, match="Custom EMBEDDING_BASE_URL"):
        _production_settings(embedding_base_url="https://embedding.example.com/v1")

    custom_allowed = _production_settings(
        embedding_base_url="https://embedding.example.com/v1",
        embedding_allow_unverified_proxy_in_prod=True,
    )
    assert custom_allowed.embedding_base_url == "https://embedding.example.com/v1"

    official = _production_settings(embedding_base_url="https://api.openai.com/v1")
    assert official.embedding_base_url == "https://api.openai.com/v1"

    with pytest.raises(ValidationError, match="valid URL"):
        _production_settings(embedding_base_url="https:///v1")


def test_signed_url_ttl_bounds_enforced() -> None:
    for ttl in (0, -5, 59, 3601):
        with pytest.raises(ValidationError, match="SIGNED_URL_TTL_SECONDS"):
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
                jwt_secret="super-secret-jwt-key",
                signed_url_ttl_seconds=ttl,
            )

    for ttl in (60, 300, 3600):
        assert (
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
                jwt_secret="super-secret-jwt-key",
                signed_url_ttl_seconds=ttl,
            ).signed_url_ttl_seconds
            == ttl
        )


def test_production_trusted_proxy_configuration_requires_cidrs() -> None:
    with pytest.raises(ValidationError, match="TRUSTED_PROXY_CIDRS"):
        _production_settings(trust_proxy_headers=True)

    settings = _production_settings(
        trust_proxy_headers=True,
        trusted_proxy_cidrs=["10.0.0.0/8", "2001:db8:1::/48"],
    )
    assert settings.trusted_proxy_cidrs == ["10.0.0.0/8", "2001:db8:1::/48"]

    with pytest.raises(ValidationError, match="invalid CIDR"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            trusted_proxy_cidrs=["not-a-cidr"],
        )

    for broad_cidr in ("0.0.0.0/0", "::/0"):
        with pytest.raises(ValidationError, match="must not trust all addresses"):
            Settings(
                _env_file=None,  # type: ignore[call-arg]
                database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
                jwt_secret="super-secret-jwt-key",
                trusted_proxy_cidrs=[broad_cidr],
            )

    normalized = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        trusted_proxy_cidrs=["10.0.0.5/24"],
    )
    assert normalized.trusted_proxy_cidrs == ["10.0.0.0/24"]


async def test_same_origin_deployment_does_not_emit_cors_headers() -> None:
    get_settings.cache_clear()
    app = create_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        response = await ac.get(
            "/api/v1/health/live",
            headers={"Origin": "https://app.documind.example.com"},
        )
        assert response.status_code == 200
        assert "access-control-allow-origin" not in response.headers

        preflight = await ac.options(
            "/api/v1/health/live",
            headers={
                "Origin": "https://app.documind.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in preflight.headers


async def test_auth_login_and_register_rate_limit_before_argon2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH_RATE_LIMIT_LOGIN_PER_MIN", "2")
    monkeypatch.setenv("AUTH_RATE_LIMIT_REGISTER_PER_MIN", "2")
    get_settings.cache_clear()

    app = create_app()

    async def _fake_session() -> object:
        yield object()

    app.dependency_overrides[get_session] = _fake_session

    fake_user = UserDTO(
        id=uuid4(),
        email="user@example.com",
        status="active",
        created_at=datetime.now(UTC),
    )

    register_mock = AsyncMock(return_value=fake_user)
    auth_mock = AsyncMock(return_value=fake_user)

    with (
        patch("documind.services.auth_service.AuthService.register", new=register_mock),
        patch("documind.services.auth_service.AuthService.authenticate", new=auth_mock),
    ):
        headers = {"Origin": "http://localhost:8080"}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
            for idx in range(2):
                r = await ac.post(
                    "/api/v1/auth/register",
                    json={"email": f"u{idx}@example.com", "password": "strong-password-123"},
                    headers=headers,
                )
                assert r.status_code == 201

            r_limited = await ac.post(
                "/api/v1/auth/register",
                json={"email": "u3@example.com", "password": "strong-password-123"},
                headers=headers,
            )
            assert r_limited.status_code == 429
            assert r_limited.json()["error"]["code"] == "RATE_LIMITED"
            assert int(r_limited.headers["Retry-After"]) >= 1
            assert r_limited.headers["Cache-Control"] == "no-store"
            assert register_mock.await_count == 2

            for _ in range(2):
                r = await ac.post(
                    "/api/v1/auth/login",
                    json={"email": "user@example.com", "password": "strong-password-123"},
                    headers=headers,
                )
                assert r.status_code == 200

            r_login_limited = await ac.post(
                "/api/v1/auth/login",
                json={"email": "user@example.com", "password": "strong-password-123"},
                headers=headers,
            )
            assert r_login_limited.status_code == 429
            assert r_login_limited.json()["error"]["code"] == "RATE_LIMITED"
            assert int(r_login_limited.headers["Retry-After"]) >= 1
            assert auth_mock.await_count == 2


async def test_security_response_headers_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app()

    async def _fake_session() -> object:
        yield object()

    app.dependency_overrides[get_session] = _fake_session
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        live = await ac.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.headers["X-Content-Type-Options"] == "nosniff"
        assert live.headers["X-Frame-Options"] == "DENY"
        assert live.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert live.headers["Permissions-Policy"] == "camera=(), microphone=(), geolocation=()"
        assert (
            live.headers["Content-Security-Policy"] == "default-src 'none'; frame-ancestors 'none'"
        )
        assert "Strict-Transport-Security" not in live.headers

        me_unauth = await ac.get("/api/v1/auth/me")
        assert me_unauth.status_code == 401
        assert me_unauth.headers["Cache-Control"] == "no-store"
        assert me_unauth.headers["Pragma"] == "no-cache"
        assert me_unauth.headers["X-Content-Type-Options"] == "nosniff"

    # Production environment enables HSTS
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET", "unit_test_production_jwt_secret_value_32_plus")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    monkeypatch.setenv("ALLOWED_ORIGINS", '["https://app.documind.example.com"]')
    monkeypatch.setenv("OBJECT_STORE_ACCESS_KEY", "test-access-key")
    monkeypatch.setenv("OBJECT_STORE_SECRET_KEY", "test-secret-key")
    get_settings.cache_clear()

    prod_app = create_app()
    async with AsyncClient(transport=ASGITransport(app=prod_app), base_url="http://test") as ac:
        prod_live = await ac.get("/api/v1/health/live")
        assert prod_live.status_code == 200
        assert (
            prod_live.headers["Strict-Transport-Security"] == "max-age=31536000; includeSubDomains"
        )
