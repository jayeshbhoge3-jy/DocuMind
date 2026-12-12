"""Unit tests for Settings validation (PRD §13.2)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from documind.core.settings import (
    ALLOWLISTED_OPENAI_MODEL_ENCODINGS,
    OFFICIAL_GROQ_BASE_URL,
    Settings,
)


def test_settings_loads_valid_config() -> None:
    settings = Settings(
        database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert settings.app_name == "DocuMind"
    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert settings.database_url_sync.startswith("postgresql+psycopg2://")
    assert settings.max_upload_bytes == 25 * 1024 * 1024


def test_settings_converts_plain_postgresql_url() -> None:
    settings = Settings(
        database_url="postgresql://user:pass@localhost:5432/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert settings.database_url == "postgresql+asyncpg://user:pass@localhost:5432/db"


def test_settings_fails_fast_on_missing_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("JWT_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_settings_rejects_invalid_database_url() -> None:
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(
            database_url="sqlite:///local.db",
            jwt_secret="super-secret-jwt-key",
        )


def test_settings_rejects_invalid_log_level() -> None:
    with pytest.raises(ValidationError, match="LOG_LEVEL"):
        Settings(
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="super-secret-jwt-key",
            log_level="VERBOSE",
        )


def test_settings_rejects_out_of_range_upload_mb() -> None:
    with pytest.raises(ValidationError, match="MAX_UPLOAD_MB"):
        Settings(
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="super-secret-jwt-key",
            max_upload_mb=0,
        )


def test_settings_rejects_short_jwt_secret() -> None:
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="too-short",
        )


def test_settings_rejects_weak_jwt_secret_in_production() -> None:
    with pytest.raises(ValidationError, match="production"):
        Settings(
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="change-me-in-production-use-a-32-byte-random-string",
        )

    with pytest.raises(ValidationError, match="32 characters"):
        Settings(
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5432/db",
            jwt_secret="short-prod-secret-20",
        )


def test_settings_accepts_strong_production_jwt_and_cookie_defaults() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="openai",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    assert settings.effective_cookie_secure is True
    assert settings.effective_cookie_domain is None


def test_settings_object_store_public_endpoint_fallback_and_override() -> None:
    prod_default = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@db:5432/documind",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="openai",
        object_store_endpoint="https://s3.internal.example.com/",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    assert prod_default.object_store_public_endpoint is None
    assert prod_default.effective_object_store_public_endpoint == "https://s3.internal.example.com"

    blank_public = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        object_store_endpoint="http://minio:9000",
        object_store_public_endpoint="   ",
    )
    assert blank_public.object_store_public_endpoint is None
    assert blank_public.effective_object_store_public_endpoint == "http://minio:9000"

    split = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        object_store_endpoint="http://minio:9000/",
        object_store_public_endpoint="https://files.documind.example.com/",
    )
    assert split.object_store_endpoint == "http://minio:9000"
    assert split.effective_object_store_public_endpoint == "https://files.documind.example.com"


def test_settings_rejects_invalid_object_store_public_endpoint() -> None:
    with pytest.raises(ValidationError, match="OBJECT_STORE_PUBLIC_ENDPOINT"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            object_store_public_endpoint="minio:9000",
        )


def test_settings_phase4_retrieval_defaults_and_validation() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.dense_k == 30
    assert defaults.bm25_k == 30
    assert defaults.rrf_k == 60
    assert defaults.fused_k == 40
    assert defaults.bm25_k1 == 1.5
    assert defaults.bm25_b == 0.75
    assert defaults.bm25_max_workspaces == 128
    assert defaults.retrieval_branch_timeout_seconds == 5.0

    with pytest.raises(ValidationError, match="BM25_MAX_WORKSPACES"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            bm25_max_workspaces=0,
        )

    with pytest.raises(ValidationError, match="BM25_B"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            bm25_b=1.5,
        )

    with pytest.raises(ValidationError, match="RRF_K"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            rrf_k=0,
        )


def test_settings_phase5_reranker_defaults_and_validation() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.reranker_provider == "fastembed"
    assert defaults.reranker_model == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert defaults.reranker_batch_size == 16
    assert defaults.reranker_max_concurrency == 2
    assert defaults.reranker_max_queued == 2
    assert defaults.reranker_threads == 2
    assert defaults.rerank_min_score is None
    assert defaults.reranker_required_for_ready is False
    assert defaults.context_k == 8
    assert defaults.context_max_chars == 16_000

    blank_thresh = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        rerank_min_score="   ",  # type: ignore[arg-type]
    )
    assert blank_thresh.rerank_min_score is None

    calibrated_thresh = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        rerank_min_score=-2.5,
    )
    assert calibrated_thresh.rerank_min_score == -2.5

    with pytest.raises(ValidationError, match="RERANKER_PROVIDER='fake'"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            reranker_provider="fake",
        )

    with pytest.raises(ValidationError, match="RERANKER_MODEL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            reranker_provider="fastembed",
            reranker_model="   ",
        )

    with pytest.raises(ValidationError, match="RERANKER_MAX_CONCURRENCY"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            reranker_max_concurrency=0,
        )


def test_settings_phase6_llm_defaults_and_budget_validation() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.llm_provider == "fake"
    assert defaults.llm_answer_model == "gpt-4o-mini"
    assert defaults.llm_temperature == 0.1
    assert defaults.llm_max_tokens == 1024
    assert defaults.llm_timeout_seconds == 20.0
    assert defaults.llm_completion_safety_seconds == 15.0
    assert defaults.llm_concurrency == 4
    assert defaults.llm_strict_citations is True
    assert defaults.llm_max_history_turns == 6
    assert defaults.llm_max_history_messages == 12
    assert defaults.llm_max_history_bytes == 4096
    assert defaults.llm_max_question_chars == 2000
    assert defaults.llm_max_question_bytes == 4096
    assert defaults.llm_max_context_bytes == 16384
    assert defaults.http_heartbeat_interval_seconds == 10.0
    assert defaults.http_pre_dispatch_lease_seconds == 30.0
    assert defaults.http_dispatch_lease_seconds == 95.0
    assert defaults.http_claim_max_lifetime_seconds == 120.0
    assert defaults.quota_reservation_pre_dispatch_ttl_seconds == 30.0
    assert defaults.quota_reservation_dispatch_ttl_seconds == 90.0

    with pytest.raises(ValidationError, match="LLM_BASE_URL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            llm_base_url="proxy.internal:8080",
        )

    with pytest.raises(ValidationError, match="HTTP_HEARTBEAT_INTERVAL_SECONDS"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            http_heartbeat_interval_seconds=30.0,
            http_pre_dispatch_lease_seconds=30.0,
        )

    with pytest.raises(ValidationError, match="HTTP_DISPATCH_LEASE_SECONDS must be >="):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            llm_timeout_seconds=50.0,
            llm_completion_safety_seconds=50.0,
            http_dispatch_lease_seconds=95.0,
        )

    with pytest.raises(ValidationError, match="QUOTA_RESERVATION_DISPATCH_TTL_SECONDS"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            llm_timeout_seconds=60.0,
            llm_completion_safety_seconds=35.0,
            http_dispatch_lease_seconds=95.0,
            quota_reservation_dispatch_ttl_seconds=90.0,
        )


def test_settings_phase6_production_rejects_fake_unallowlisted_proxy_and_disabled_limits() -> None:
    with pytest.raises(ValidationError, match="LLM_PROVIDER='fake'"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="fake",
        )

    with pytest.raises(ValidationError, match="LLM_ANSWER_MODEL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            llm_answer_model="custom-unallowlisted-model",
        )

    with pytest.raises(ValidationError, match="LLM_BASE_URL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            llm_answer_model="gpt-4o-mini",
            llm_base_url="https://proxy.example.com/v1",
        )

    with pytest.raises(ValidationError, match="RATE_LIMIT_CHAT_PER_MIN"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            daily_token_cap=0,
        )

    for model_name in ALLOWLISTED_OPENAI_MODEL_ENCODINGS:
        cfg = Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            llm_answer_model=model_name,
            allowed_origins=["https://app.documind.example.com"],
            object_store_access_key="test-access-key",
            object_store_secret_key="test-secret-key",
        )
        assert cfg.llm_answer_model == model_name

    proxy_allowed = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="openai",
        llm_base_url="https://proxy.example.com/v1/",
        llm_allow_unverified_proxy_in_prod=True,
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    assert proxy_allowed.llm_base_url == "https://proxy.example.com/v1"


def test_settings_phase7_streaming_and_rewrite_defaults_and_validators() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.llm_stream_timeout_seconds == 45.0
    assert defaults.llm_stream_idle_timeout_seconds == 15.0
    assert defaults.sse_keepalive_interval_seconds == 15.0
    assert defaults.llm_rewrite_enabled is True
    assert defaults.llm_rewrite_timeout_seconds == 3.0
    assert defaults.llm_rewrite_max_tokens == 128
    assert defaults.effective_rewrite_model == "gpt-4o-mini"

    override = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        llm_rewrite_model="  gpt-4.1-mini  ",
    )
    assert override.effective_rewrite_model == "gpt-4.1-mini"

    with pytest.raises(ValidationError, match="LLM_REWRITE_MODEL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="openai",
            llm_answer_model="gpt-4o-mini",
            llm_rewrite_model="custom-unallowlisted-rewriter",
        )

    with pytest.raises(ValidationError, match="LLM_STREAM_IDLE_TIMEOUT_SECONDS must be <="):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            llm_stream_timeout_seconds=10.0,
            llm_stream_idle_timeout_seconds=15.0,
        )

    with pytest.raises(
        ValidationError, match="HTTP_PRE_DISPATCH_LEASE_SECONDS must be >= LLM_REWRITE"
    ):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            http_pre_dispatch_lease_seconds=12.0,
            http_heartbeat_interval_seconds=5.0,
            llm_rewrite_timeout_seconds=10.0,
        )


def test_settings_groq_provider_configurability_and_production_guards() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.llm_provider == "fake"
    assert defaults.groq_model == "openai/gpt-oss-120b"
    assert defaults.groq_rewrite_model == "openai/gpt-oss-20b"
    assert defaults.groq_base_url == OFFICIAL_GROQ_BASE_URL
    assert defaults.effective_llm_answer_model == "gpt-4o-mini"
    assert defaults.effective_rewrite_model == "gpt-4o-mini"

    # Keep GROQ_MODEL & GROQ_REWRITE_MODEL configurable without hardcoded allowlists
    groq_dev = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        llm_provider="groq",
        groq_api_key="gsk-dummy-dev",
    )
    assert groq_dev.effective_llm_answer_model == "openai/gpt-oss-120b"
    assert groq_dev.effective_rewrite_model == "openai/gpt-oss-20b"

    groq_prod = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        llm_provider="groq",
        groq_api_key="gsk-dummy-prod-value",
        groq_model="custom-future-groq-model",
        llm_rewrite_model="openai/gpt-oss-20b",
        embedding_provider="openai",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    assert groq_prod.effective_llm_answer_model == "custom-future-groq-model"
    assert groq_prod.effective_rewrite_model == "openai/gpt-oss-20b"
    assert groq_prod.groq_base_url == OFFICIAL_GROQ_BASE_URL

    with pytest.raises(ValidationError, match="GROQ_API_KEY"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="groq",
            groq_api_key="  ",
            embedding_provider="openai",
        )

    with pytest.raises(ValidationError, match="Custom GROQ_BASE_URL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            llm_provider="groq",
            groq_api_key="gsk-dummy-prod-value",
            groq_base_url="https://unverified-proxy.example.com/v1",
            embedding_provider="openai",
        )


def test_settings_phase8_langfuse_opt_in_and_validation() -> None:
    defaults = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
    )
    assert defaults.langfuse_enabled is False
    assert defaults.langfuse_trace_ingestion is False
    assert defaults.langfuse_is_active is False
    assert defaults.langfuse_sample_rate == 1.0
    assert defaults.langfuse_flush_timeout_seconds == 2.0
    assert defaults.effective_langfuse_base_url == "https://cloud.langfuse.com"

    # Keys alone without explicit LANGFUSE_ENABLED=true must stay inactive
    keys_only = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        langfuse_public_key="pk-lf-dummy",
        langfuse_secret_key="sk-lf-dummy",
        langfuse_host="http://localhost:3000/",
    )
    assert keys_only.langfuse_is_active is False
    assert keys_only.effective_langfuse_base_url == "http://localhost:3000"

    enabled_override = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        langfuse_enabled=True,
        langfuse_trace_ingestion=True,
        langfuse_public_key=" pk-lf-dummy ",
        langfuse_secret_key=" sk-lf-dummy ",
        langfuse_base_url="https://eu.cloud.langfuse.com/",
        langfuse_host="https://legacy.langfuse.example/",
        langfuse_sample_rate=0.25,
        langfuse_flush_timeout_seconds=3.5,
    )
    assert enabled_override.langfuse_is_active is True
    assert enabled_override.langfuse_trace_ingestion is True
    assert enabled_override.langfuse_public_key == "pk-lf-dummy"
    assert enabled_override.effective_langfuse_base_url == "https://eu.cloud.langfuse.com"

    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            langfuse_enabled=True,
        )

    with pytest.raises(ValidationError, match="LANGFUSE_BASE_URL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            langfuse_base_url="langfuse.internal:3000",
        )

    with pytest.raises(ValidationError, match="https:// in production"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            environment="production",
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="unit_test_production_jwt_secret_value_32_plus",
            embedding_provider="openai",
            embedding_api_key="dummy-emb",
            reranker_provider="fastembed",
            llm_provider="groq",
            groq_api_key="gsk-dummy-prod",
            langfuse_enabled=True,
            langfuse_public_key="pk-lf-prod",
            langfuse_secret_key="sk-lf-prod",
            langfuse_base_url="http://langfuse.internal:3000",
        )

    with pytest.raises(ValidationError, match="LANGFUSE_SAMPLE_RATE"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            langfuse_sample_rate=1.5,
        )

    with pytest.raises(ValidationError, match="LANGFUSE_FLUSH_TIMEOUT_SECONDS"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            langfuse_flush_timeout_seconds=0.0,
        )


def test_settings_fastembed_provider_config_and_validation() -> None:
    prod_fastembed = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="production",
        database_url="postgresql+asyncpg://user:pass@db:5432/documind",
        jwt_secret="unit_test_production_jwt_secret_value_32_plus",
        embedding_provider="fastembed",
        reranker_provider="fastembed",
        reranker_cache_dir="/app/.cache/fastembed",
        reranker_local_files_only=True,
        llm_provider="groq",
        groq_api_key="gsk-test-prod-key",
        allowed_origins=["https://app.documind.example.com"],
        object_store_access_key="test-access-key",
        object_store_secret_key="test-secret-key",
    )
    assert prod_fastembed.embedding_provider == "fastembed"
    assert prod_fastembed.embedding_model == "BAAI/bge-small-en-v1.5"
    assert prod_fastembed.embedding_dim == 384
    assert prod_fastembed.effective_embedding_cache_dir == "/app/.cache/fastembed"
    assert prod_fastembed.effective_embedding_local_files_only is True

    explicit_base = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
        jwt_secret="super-secret-jwt-key",
        embedding_provider="fastembed",
        embedding_model="BAAI/bge-base-en-v1.5",
        embedding_cache_dir="/tmp/emb-cache",
        embedding_local_files_only=False,
    )
    assert explicit_base.embedding_dim == 768
    assert explicit_base.effective_embedding_cache_dir == "/tmp/emb-cache"
    assert explicit_base.effective_embedding_local_files_only is False

    # Reject unknown provider
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            embedding_provider="cohere",  # type: ignore[arg-type]
        )

    # Reject mismatched model/dim combination
    with pytest.raises(ValidationError, match="EMBEDDING_DIM=1536 does not match FastEmbed"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            embedding_provider="fastembed",
            embedding_model="BAAI/bge-small-en-v1.5",
            embedding_dim=1536,
        )

    # Reject unsupported FastEmbed model
    with pytest.raises(ValidationError, match="Unsupported FastEmbed EMBEDDING_MODEL"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="postgresql+asyncpg://user:pass@localhost:5433/db",
            jwt_secret="super-secret-jwt-key",
            embedding_provider="fastembed",
            embedding_model="text-embedding-3-small",
            embedding_dim=1536,
        )
