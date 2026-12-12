"""Validated application settings.

Loads configuration from environment variables and .env file.
Fails fast at startup if required settings are missing or invalid.
See PRD §13.2 for the full variable list.
"""

from __future__ import annotations

import ipaddress
import json
import math
from functools import lru_cache
from types import MappingProxyType
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

OFFICIAL_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OFFICIAL_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
DEFAULT_FASTEMBED_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_FASTEMBED_EMBEDDING_DIM = 384

FASTEMBED_EMBEDDING_MODEL_DIMS: MappingProxyType[str, int] = MappingProxyType(
    {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "BAAI/bge-small-en": 384,
        "BAAI/bge-base-en": 768,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "mixedbread-ai/mxbai-embed-large-v1": 1024,
        "snowflake/snowflake-arctic-embed-xs": 384,
        "snowflake/snowflake-arctic-embed-s": 384,
        "snowflake/snowflake-arctic-embed-m": 768,
        "snowflake/snowflake-arctic-embed-l": 1024,
        "nomic-ai/nomic-embed-text-v1.5": 768,
        "thenlper/gte-base": 768,
        "thenlper/gte-large": 1024,
    }
)

ALLOWLISTED_OPENAI_MODEL_ENCODINGS: MappingProxyType[str, str] = MappingProxyType(
    {
        "gpt-4o-mini": "o200k_base",
        "gpt-4o": "o200k_base",
        "gpt-4.1-mini": "o200k_base",
        "gpt-4.1": "o200k_base",
        "gpt-4-turbo": "cl100k_base",
    }
)

_WEAK_JWT_SECRETS = frozenset(
    {
        "change-me",
        "change-me-in-production-use-a-32-byte-random-string",
        "secret",
        "supersecret",
        "password",
        "jwt-secret",
        "ci-test-secret-not-for-production",
        "test-secret-key-not-for-production-use",
    }
)


def is_strong_application_secret(secret: str) -> bool:
    """Return True if secret meets minimum entropy/placeholder rules for signing & HMAC."""
    cleaned = secret.strip()
    return len(cleaned) >= 32 and cleaned.lower() not in _WEAK_JWT_SECRETS


def _normalize_production_origin(origin: str) -> str:
    """Validate one browser origin for production use and return it normalized."""
    cleaned = origin.strip()
    if not cleaned:
        msg = "ALLOWED_ORIGINS must not contain empty entries in production"
        raise ValueError(msg)
    if cleaned == "*" or cleaned.lower() == "null":
        msg = "ALLOWED_ORIGINS must not contain wildcard or null origins in production"
        raise ValueError(msg)
    try:
        parsed = urlsplit(cleaned)
        host = parsed.hostname
        _ = parsed.port  # validate port syntax; raises ValueError on bad values
    except ValueError as exc:
        msg = "ALLOWED_ORIGINS contains an invalid origin"
        raise ValueError(msg) from exc
    if parsed.scheme.lower() != "https":
        msg = "ALLOWED_ORIGINS entries must use https:// in production"
        raise ValueError(msg)
    if not parsed.netloc or parsed.username or parsed.password or not host:
        msg = "ALLOWED_ORIGINS entries must be valid origins without credentials in production"
        raise ValueError(msg)
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        msg = "ALLOWED_ORIGINS entries must be origins without paths, queries, or fragments"
        raise ValueError(msg)
    normalized_host = host.strip().lower()
    if "*" in normalized_host:
        msg = "ALLOWED_ORIGINS must not contain wildcard origins in production"
        raise ValueError(msg)
    if normalized_host in {"localhost", "localhost.localdomain"} or normalized_host.endswith(
        ".localhost"
    ):
        msg = "ALLOWED_ORIGINS must not use localhost in production"
        raise ValueError(msg)
    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError:
        address = None
    if address is not None and (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_unspecified
        or address.is_multicast
    ):
        msg = (
            "ALLOWED_ORIGINS must not use loopback, private, or link-local IP addresses "
            "in production"
        )
        raise ValueError(msg)
    return f"https://{parsed.netloc.lower()}"


def _normalize_trusted_proxy_cidrs(values: list[str]) -> list[str]:
    """Validate and normalize trusted proxy CIDR entries."""
    normalized: list[str] = []
    for raw in values:
        text = str(raw).strip()
        if not text:
            msg = "TRUSTED_PROXY_CIDRS must not contain empty entries"
            raise ValueError(msg)
        try:
            network = ipaddress.ip_network(text, strict=False)
        except ValueError as exc:
            msg = f"TRUSTED_PROXY_CIDRS contains an invalid CIDR: {text!r}"
            raise ValueError(msg) from exc
        if network.prefixlen == 0:
            msg = "TRUSTED_PROXY_CIDRS must not trust all addresses (0.0.0.0/0 or ::/0)"
            raise ValueError(msg)
        normalized.append(str(network))
    return normalized


class Settings(BaseSettings):
    """DocuMind configuration — single source of truth for all settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # -- Application -----------------------------------------------------------
    app_name: str = "DocuMind"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    log_json: bool = True
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:8080",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:8080",
        ]
    )

    # -- PostgreSQL (required) -------------------------------------------------
    database_url: str
    test_database_url: str | None = None
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # -- ChromaDB --------------------------------------------------------------
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_token: str | None = None
    chroma_ssl: bool = False
    chroma_tenant: str = "default_tenant"
    chroma_database: str = "default_database"
    chroma_timeout_seconds: float = 15.0

    # -- Object Storage (S3-compatible / MinIO) --------------------------------
    object_store_endpoint: str = "http://localhost:9000"
    object_store_public_endpoint: str | None = None
    object_store_bucket: str = "documind"
    object_store_access_key: str = ""
    object_store_secret_key: str = ""
    object_store_use_iam_role: bool = False
    object_store_region: str = "us-east-1"
    object_store_addressing_style: Literal["auto", "path", "virtual"] = "path"
    signed_url_ttl_seconds: int = 300

    # -- JWT & Session (required) ----------------------------------------------
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    cookie_name: str = "documind_session"
    cookie_domain: str = "localhost"
    cookie_secure: bool | None = None

    # -- LLM -------------------------------------------------------------------
    llm_provider: Literal["openai", "groq", "fake"] = "fake"
    llm_api_key: str = ""
    llm_answer_model: str = "gpt-4o-mini"
    llm_rewrite_model: str = ""
    llm_base_url: str = ""
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_rewrite_model: str = "openai/gpt-oss-20b"
    groq_base_url: str = OFFICIAL_GROQ_BASE_URL
    llm_allow_unverified_proxy_in_prod: bool = False
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_timeout_seconds: float = 20.0
    llm_stream_timeout_seconds: float = 45.0
    llm_stream_idle_timeout_seconds: float = 15.0
    sse_keepalive_interval_seconds: float = 15.0
    llm_rewrite_enabled: bool = True
    llm_rewrite_timeout_seconds: float = 3.0
    llm_rewrite_max_tokens: int = 128
    llm_completion_safety_seconds: float = 15.0
    llm_concurrency: int = 4
    llm_input_cost_per_1m_tokens: float | None = None
    llm_output_cost_per_1m_tokens: float | None = None
    llm_rewrite_input_cost_per_1m_tokens: float | None = None
    llm_rewrite_output_cost_per_1m_tokens: float | None = None
    llm_strict_citations: bool = True
    llm_max_history_turns: int = 6
    llm_max_history_bytes: int = 4096
    llm_max_question_chars: int = 2000
    llm_max_question_bytes: int = 4096
    llm_max_context_bytes: int = 16384
    quota_reservation_pre_dispatch_ttl_seconds: float = 30.0
    quota_reservation_dispatch_ttl_seconds: float = 90.0
    http_pre_dispatch_lease_seconds: float = 30.0
    http_heartbeat_interval_seconds: float = 10.0
    http_dispatch_lease_seconds: float = 95.0
    http_claim_max_lifetime_seconds: float = 120.0

    # -- Embeddings ------------------------------------------------------------
    embedding_provider: Literal["fastembed", "openai", "fake"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_model_version: str = "v1"
    embedding_dim: int = 1536
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_allow_unverified_proxy_in_prod: bool = False
    embedding_cache_dir: str = ""
    embedding_local_files_only: bool | None = None
    embedding_threads: int = 2
    embedding_batch_size: int = 64
    embedding_max_batch_tokens: int = 20_000
    embedding_concurrency: int = 2
    embedding_timeout_seconds: float = 30.0
    embedding_cost_per_1m_tokens: float = 0.02

    # -- Reranker (Phase 5) ----------------------------------------------------
    reranker_provider: Literal["fastembed", "fake"] = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_cache_dir: str = ""
    reranker_local_files_only: bool = False
    reranker_preload: bool = True
    reranker_required_for_ready: bool = False
    reranker_batch_size: int = 16
    reranker_max_chars: int = 4000
    reranker_max_query_chars: int = 1000
    reranker_threads: int = 2
    reranker_max_concurrency: int = 2
    reranker_max_queued: int = 2
    reranker_timeout_seconds: float = 3.0
    reranker_shutdown_timeout_seconds: float = 5.0

    # -- Langfuse --------------------------------------------------------------
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = ""
    langfuse_host: str = ""
    langfuse_sample_rate: float = 1.0
    langfuse_flush_timeout_seconds: float = 2.0
    langfuse_trace_ingestion: bool = False

    # -- Limits ----------------------------------------------------------------
    max_upload_mb: int = 25
    max_files_per_upload: int = 10
    max_request_upload_mb: int = 50
    max_concurrent_uploads: int = 4
    max_pdf_pages: int = 500
    rate_limit_chat_per_min: int = 20
    daily_token_cap: int = 100_000
    auth_rate_limit_login_per_min: int = 10
    auth_rate_limit_register_per_min: int = 5
    auth_rate_limit_window_seconds: int = 60
    auth_rate_limit_max_keys: int = 10_000
    trust_proxy_headers: bool = False
    trusted_proxy_cidrs: list[str] = Field(default_factory=list)

    # -- Worker ----------------------------------------------------------------
    worker_poll_interval_seconds: float = 1.5
    worker_lease_seconds: int = 180
    worker_heartbeat_seconds: int = 60
    worker_reaper_interval_seconds: int = 60
    worker_retry_base_seconds: int = 10
    worker_cleanup_interval_seconds: int = 900
    worker_rate_limit_retention_hours: int = 24

    # -- Retrieval tuning (PRD §6.1 defaults) ----------------------------------
    chunk_size: int = 512
    chunk_overlap: int = 64
    dense_k: int = 30
    bm25_k: int = 30
    rrf_k: int = 60
    fused_k: int = 40
    rerank_in: int = 30
    context_k: int = 8
    context_max_chars: int = 16_000
    rerank_min_score: float | None = None
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_max_workspaces: int = 128
    retrieval_branch_timeout_seconds: float = 5.0

    # -- Validators ------------------------------------------------------------

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not v.startswith("postgresql"):
            msg = "DATABASE_URL must start with 'postgresql'"
            raise ValueError(msg)
        # Auto-convert to async driver if plain postgresql:// is given
        if v.startswith("postgresql://"):
            v = v.replace("postgresql://", "postgresql+asyncpg://", 1)
        return v

    @field_validator("db_pool_size")
    @classmethod
    def validate_db_pool_size(cls, v: int) -> int:
        if v < 1 or v > 100:
            msg = "DB_POOL_SIZE must be between 1 and 100"
            raise ValueError(msg)
        return v

    @field_validator("db_max_overflow")
    @classmethod
    def validate_db_max_overflow(cls, v: int) -> int:
        if v < 0 or v > 100:
            msg = "DB_MAX_OVERFLOW must be between 0 and 100"
            raise ValueError(msg)
        return v

    @field_validator("worker_cleanup_interval_seconds")
    @classmethod
    def validate_worker_cleanup_interval(cls, v: int) -> int:
        if v < 60 or v > 86_400:
            msg = "WORKER_CLEANUP_INTERVAL_SECONDS must be between 60 and 86400"
            raise ValueError(msg)
        return v

    @field_validator("worker_rate_limit_retention_hours")
    @classmethod
    def validate_worker_rate_limit_retention(cls, v: int) -> int:
        if v < 1 or v > 720:
            msg = "WORKER_RATE_LIMIT_RETENTION_HOURS must be between 1 and 720"
            raise ValueError(msg)
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            msg = f"LOG_LEVEL must be one of {allowed}"
            raise ValueError(msg)
        return upper

    @field_validator("max_upload_mb")
    @classmethod
    def validate_max_upload_mb(cls, v: int) -> int:
        if v < 1 or v > 100:
            msg = "MAX_UPLOAD_MB must be between 1 and 100"
            raise ValueError(msg)
        return v

    @field_validator("object_store_endpoint")
    @classmethod
    def validate_object_store_endpoint(cls, v: str) -> str:
        cleaned = v.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            msg = "OBJECT_STORE_ENDPOINT must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("object_store_public_endpoint", mode="before")
    @classmethod
    def validate_object_store_public_endpoint(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            msg = "OBJECT_STORE_PUBLIC_ENDPOINT must be a string"
            raise ValueError(msg)
        cleaned = v.strip().rstrip("/")
        if not cleaned:
            return None
        if not cleaned.startswith(("http://", "https://")):
            msg = "OBJECT_STORE_PUBLIC_ENDPOINT must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("jwt_secret")
    @classmethod
    def validate_jwt_secret_length(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 16:
            msg = "JWT_SECRET must be at least 16 characters"
            raise ValueError(msg)
        return stripped

    @field_validator("jwt_expire_minutes")
    @classmethod
    def validate_jwt_expire_minutes(cls, v: int) -> int:
        if v < 1 or v > 1440:
            msg = "JWT_EXPIRE_MINUTES must be between 1 and 1440"
            raise ValueError(msg)
        return v

    @field_validator("embedding_dim")
    @classmethod
    def validate_embedding_dim(cls, v: int) -> int:
        if v < 1 or v > 8192:
            msg = "EMBEDDING_DIM must be between 1 and 8192"
            raise ValueError(msg)
        return v

    @field_validator("embedding_batch_size")
    @classmethod
    def validate_embedding_batch_size(cls, v: int) -> int:
        if v < 1 or v > 256:
            msg = "EMBEDDING_BATCH_SIZE must be between 1 and 256"
            raise ValueError(msg)
        return v

    @field_validator("embedding_threads")
    @classmethod
    def validate_embedding_threads(cls, v: int) -> int:
        if v < 1 or v > 32:
            msg = "EMBEDDING_THREADS must be between 1 and 32"
            raise ValueError(msg)
        return v

    @field_validator("embedding_base_url", mode="before")
    @classmethod
    def validate_embedding_base_url(cls, v: str | None) -> str:
        if not v:
            return ""
        cleaned = str(v).strip().rstrip("/")
        if cleaned and not cleaned.startswith(("http://", "https://")):
            msg = "EMBEDDING_BASE_URL must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("bm25_max_workspaces")
    @classmethod
    def validate_bm25_max_workspaces(cls, v: int) -> int:
        if v < 1 or v > 2048:
            msg = "BM25_MAX_WORKSPACES must be between 1 and 2048"
            raise ValueError(msg)
        return v

    @field_validator("bm25_b")
    @classmethod
    def validate_bm25_b(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            msg = "BM25_B must be between 0.0 and 1.0"
            raise ValueError(msg)
        return v

    @field_validator("rrf_k")
    @classmethod
    def validate_rrf_k(cls, v: int) -> int:
        if v < 1:
            msg = "RRF_K must be >= 1"
            raise ValueError(msg)
        return v

    @field_validator("rerank_in")
    @classmethod
    def validate_rerank_in(cls, v: int) -> int:
        if v < 1 or v > 100:
            msg = "RERANK_IN must be between 1 and 100"
            raise ValueError(msg)
        return v

    @field_validator("context_k")
    @classmethod
    def validate_context_k(cls, v: int) -> int:
        if v < 1 or v > 40:
            msg = "CONTEXT_K must be between 1 and 40"
            raise ValueError(msg)
        return v

    @field_validator("context_max_chars")
    @classmethod
    def validate_context_max_chars(cls, v: int) -> int:
        if v < 1000 or v > 100_000:
            msg = "CONTEXT_MAX_CHARS must be between 1000 and 100000"
            raise ValueError(msg)
        return v

    @field_validator("rerank_min_score", mode="before")
    @classmethod
    def validate_rerank_min_score(cls, v: object) -> float | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        score = float(v)  # type: ignore[arg-type]
        if score < -100.0 or score > 100.0:
            msg = "RERANK_MIN_SCORE must be between -100.0 and 100.0"
            raise ValueError(msg)
        return score

    @field_validator("reranker_batch_size")
    @classmethod
    def validate_reranker_batch_size(cls, v: int) -> int:
        if v < 1 or v > 128:
            msg = "RERANKER_BATCH_SIZE must be between 1 and 128"
            raise ValueError(msg)
        return v

    @field_validator("reranker_max_chars")
    @classmethod
    def validate_reranker_max_chars(cls, v: int) -> int:
        if v < 256 or v > 20_000:
            msg = "RERANKER_MAX_CHARS must be between 256 and 20000"
            raise ValueError(msg)
        return v

    @field_validator("reranker_max_query_chars")
    @classmethod
    def validate_reranker_max_query_chars(cls, v: int) -> int:
        if v < 128 or v > 4000:
            msg = "RERANKER_MAX_QUERY_CHARS must be between 128 and 4000"
            raise ValueError(msg)
        return v

    @field_validator("reranker_threads", "reranker_max_concurrency")
    @classmethod
    def validate_reranker_workers(cls, v: int) -> int:
        if v < 1 or v > 16:
            msg = "RERANKER_THREADS and RERANKER_MAX_CONCURRENCY must be between 1 and 16"
            raise ValueError(msg)
        return v

    @field_validator("reranker_max_queued")
    @classmethod
    def validate_reranker_max_queued(cls, v: int) -> int:
        if v < 0 or v > 16:
            msg = "RERANKER_MAX_QUEUED must be between 0 and 16"
            raise ValueError(msg)
        return v

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def validate_llm_base_url(cls, v: str | None) -> str:
        if not v:
            return ""
        cleaned = str(v).strip().rstrip("/")
        if cleaned and not cleaned.startswith(("http://", "https://")):
            msg = "LLM_BASE_URL must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("groq_base_url", mode="before")
    @classmethod
    def validate_groq_base_url(cls, v: str | None) -> str:
        if v is None or (isinstance(v, str) and not v.strip()):
            return OFFICIAL_GROQ_BASE_URL
        cleaned = str(v).strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            msg = "GROQ_BASE_URL must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("llm_temperature")
    @classmethod
    def validate_llm_temperature(cls, v: float) -> float:
        if v < 0.0 or v > 1.0:
            msg = "LLM_TEMPERATURE must be between 0.0 and 1.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_max_tokens")
    @classmethod
    def validate_llm_max_tokens(cls, v: int) -> int:
        if v < 1 or v > 4096:
            msg = "LLM_MAX_TOKENS must be between 1 and 4096"
            raise ValueError(msg)
        return v

    @field_validator("llm_timeout_seconds")
    @classmethod
    def validate_llm_timeout_seconds(cls, v: float) -> float:
        if v <= 0.0 or v > 60.0:
            msg = "LLM_TIMEOUT_SECONDS must be between 0.0 and 60.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_stream_timeout_seconds")
    @classmethod
    def validate_llm_stream_timeout_seconds(cls, v: float) -> float:
        if v <= 0.0 or v > 90.0:
            msg = "LLM_STREAM_TIMEOUT_SECONDS must be between 0.0 and 90.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_stream_idle_timeout_seconds")
    @classmethod
    def validate_llm_stream_idle_timeout_seconds(cls, v: float) -> float:
        if v <= 0.0 or v > 60.0:
            msg = "LLM_STREAM_IDLE_TIMEOUT_SECONDS must be between 0.0 and 60.0"
            raise ValueError(msg)
        return v

    @field_validator("sse_keepalive_interval_seconds")
    @classmethod
    def validate_sse_keepalive_interval_seconds(cls, v: float) -> float:
        if v < 1.0 or v > 60.0:
            msg = "SSE_KEEPALIVE_INTERVAL_SECONDS must be between 1.0 and 60.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_rewrite_timeout_seconds")
    @classmethod
    def validate_llm_rewrite_timeout_seconds(cls, v: float) -> float:
        if v <= 0.0 or v > 15.0:
            msg = "LLM_REWRITE_TIMEOUT_SECONDS must be between 0.0 and 15.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_rewrite_max_tokens")
    @classmethod
    def validate_llm_rewrite_max_tokens(cls, v: int) -> int:
        if v < 16 or v > 512:
            msg = "LLM_REWRITE_MAX_TOKENS must be between 16 and 512"
            raise ValueError(msg)
        return v

    @field_validator("llm_rewrite_model")
    @classmethod
    def validate_llm_rewrite_model(cls, v: str) -> str:
        return v.strip()

    @field_validator("llm_completion_safety_seconds")
    @classmethod
    def validate_llm_completion_safety_seconds(cls, v: float) -> float:
        if v < 5.0 or v > 60.0:
            msg = "LLM_COMPLETION_SAFETY_SECONDS must be between 5.0 and 60.0"
            raise ValueError(msg)
        return v

    @field_validator(
        "llm_input_cost_per_1m_tokens",
        "llm_output_cost_per_1m_tokens",
        "llm_rewrite_input_cost_per_1m_tokens",
        "llm_rewrite_output_cost_per_1m_tokens",
        mode="before",
    )
    @classmethod
    def normalize_optional_llm_cost(cls, v: object) -> object:
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip()
            return cleaned if cleaned else None
        return v

    @field_validator(
        "llm_input_cost_per_1m_tokens",
        "llm_output_cost_per_1m_tokens",
        "llm_rewrite_input_cost_per_1m_tokens",
        "llm_rewrite_output_cost_per_1m_tokens",
    )
    @classmethod
    def validate_nonneg_llm_cost(cls, v: float | None) -> float | None:
        if v is None:
            return None
        if not math.isfinite(v) or v < 0.0:
            msg = "LLM cost per 1M tokens must be a finite number >= 0.0"
            raise ValueError(msg)
        return v

    @field_validator("langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def normalize_langfuse_keys(cls, v: object) -> str:
        if v is None:
            return ""
        return str(v).strip()

    @field_validator("langfuse_base_url", "langfuse_host", mode="before")
    @classmethod
    def validate_langfuse_url(cls, v: object) -> str:
        if v is None:
            return ""
        cleaned = str(v).strip().rstrip("/")
        if cleaned and not cleaned.startswith(("http://", "https://")):
            msg = "LANGFUSE_BASE_URL and LANGFUSE_HOST must start with 'http://' or 'https://'"
            raise ValueError(msg)
        return cleaned

    @field_validator("langfuse_sample_rate")
    @classmethod
    def validate_langfuse_sample_rate(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            msg = "LANGFUSE_SAMPLE_RATE must be between 0.0 and 1.0"
            raise ValueError(msg)
        return v

    @field_validator("langfuse_flush_timeout_seconds")
    @classmethod
    def validate_langfuse_flush_timeout(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0.0 or v > 30.0:
            msg = "LANGFUSE_FLUSH_TIMEOUT_SECONDS must be between 0.0 and 30.0"
            raise ValueError(msg)
        return v

    @field_validator("llm_concurrency")
    @classmethod
    def validate_llm_concurrency(cls, v: int) -> int:
        if v < 1 or v > 32:
            msg = "LLM_CONCURRENCY must be between 1 and 32"
            raise ValueError(msg)
        return v

    @field_validator("llm_max_history_turns")
    @classmethod
    def validate_llm_max_history_turns(cls, v: int) -> int:
        if v < 1 or v > 20:
            msg = "LLM_MAX_HISTORY_TURNS must be between 1 and 20"
            raise ValueError(msg)
        return v

    @field_validator("llm_max_history_bytes", "llm_max_question_bytes")
    @classmethod
    def validate_llm_message_bytes(cls, v: int) -> int:
        if v < 256 or v > 16_384:
            msg = "LLM_MAX_HISTORY_BYTES and LLM_MAX_QUESTION_BYTES must be between 256 and 16384"
            raise ValueError(msg)
        return v

    @field_validator("llm_max_question_chars")
    @classmethod
    def validate_llm_max_question_chars(cls, v: int) -> int:
        if v < 100 or v > 8000:
            msg = "LLM_MAX_QUESTION_CHARS must be between 100 and 8000"
            raise ValueError(msg)
        return v

    @field_validator("llm_max_context_bytes")
    @classmethod
    def validate_llm_max_context_bytes(cls, v: int) -> int:
        if v < 1024 or v > 65_536:
            msg = "LLM_MAX_CONTEXT_BYTES must be between 1024 and 65536"
            raise ValueError(msg)
        return v

    @field_validator("rate_limit_chat_per_min", "daily_token_cap")
    @classmethod
    def validate_chat_limits_nonneg(cls, v: int) -> int:
        if v < 0:
            msg = "RATE_LIMIT_CHAT_PER_MIN and DAILY_TOKEN_CAP must be >= 0"
            raise ValueError(msg)
        return v

    @field_validator("auth_rate_limit_login_per_min", "auth_rate_limit_register_per_min")
    @classmethod
    def validate_auth_limits_nonneg(cls, v: int) -> int:
        if v < 0:
            msg = "AUTH_RATE_LIMIT_LOGIN_PER_MIN and AUTH_RATE_LIMIT_REGISTER_PER_MIN must be >= 0"
            raise ValueError(msg)
        return v

    @field_validator("auth_rate_limit_window_seconds")
    @classmethod
    def validate_auth_window_seconds(cls, v: int) -> int:
        if v < 1 or v > 3600:
            msg = "AUTH_RATE_LIMIT_WINDOW_SECONDS must be between 1 and 3600"
            raise ValueError(msg)
        return v

    @field_validator("auth_rate_limit_max_keys")
    @classmethod
    def validate_auth_max_keys(cls, v: int) -> int:
        if v < 100 or v > 100_000:
            msg = "AUTH_RATE_LIMIT_MAX_KEYS must be between 100 and 100000"
            raise ValueError(msg)
        return v

    @field_validator("signed_url_ttl_seconds")
    @classmethod
    def validate_signed_url_ttl_seconds(cls, v: int) -> int:
        if v < 60 or v > 3600:
            msg = "SIGNED_URL_TTL_SECONDS must be between 60 and 3600 seconds"
            raise ValueError(msg)
        return v

    @field_validator("trusted_proxy_cidrs", mode="before")
    @classmethod
    def validate_trusted_proxy_cidrs(cls, v: object) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            text = v.strip()
            if not text:
                return []
            if text.startswith("["):
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError as exc:
                    msg = "TRUSTED_PROXY_CIDRS must be a JSON list of CIDRs"
                    raise ValueError(msg) from exc
                v = decoded
            else:
                v = text.split(",")
        if not isinstance(v, (list, tuple)):
            msg = "TRUSTED_PROXY_CIDRS must be a list of CIDRs"
            raise ValueError(msg)
        return _normalize_trusted_proxy_cidrs([str(item) for item in v])

    @field_validator(
        "reranker_timeout_seconds",
        "reranker_shutdown_timeout_seconds",
        "quota_reservation_pre_dispatch_ttl_seconds",
        "quota_reservation_dispatch_ttl_seconds",
        "http_pre_dispatch_lease_seconds",
        "http_heartbeat_interval_seconds",
        "http_dispatch_lease_seconds",
        "http_claim_max_lifetime_seconds",
    )
    @classmethod
    def validate_positive_timeout(cls, v: float) -> float:
        if v <= 0.0:
            msg = "Timeout seconds must be > 0.0"
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def validate_production_security(self) -> Settings:
        if self.embedding_provider == "fastembed":
            if "embedding_model" not in self.model_fields_set:
                self.embedding_model = DEFAULT_FASTEMBED_EMBEDDING_MODEL
            clean_emb_model = self.embedding_model.strip()
            if not clean_emb_model:
                msg = "EMBEDDING_MODEL must not be empty when EMBEDDING_PROVIDER='fastembed'"
                raise ValueError(msg)
            self.embedding_model = clean_emb_model
            expected_dim = FASTEMBED_EMBEDDING_MODEL_DIMS.get(clean_emb_model)
            if expected_dim is None:
                supported = ", ".join(sorted(FASTEMBED_EMBEDDING_MODEL_DIMS))
                msg = (
                    f"Unsupported FastEmbed EMBEDDING_MODEL={clean_emb_model!r}; "
                    f"supported models: {supported}"
                )
                raise ValueError(msg)
            if "embedding_dim" not in self.model_fields_set:
                self.embedding_dim = expected_dim
            elif self.embedding_dim != expected_dim:
                msg = (
                    f"EMBEDDING_DIM={self.embedding_dim} does not match FastEmbed "
                    f"EMBEDDING_MODEL={clean_emb_model!r} (expected {expected_dim})"
                )
                raise ValueError(msg)
        if self.reranker_provider == "fastembed" and not self.reranker_model.strip():
            msg = "RERANKER_MODEL must not be empty when RERANKER_PROVIDER='fastembed'"
            raise ValueError(msg)
        if self.http_heartbeat_interval_seconds >= self.http_pre_dispatch_lease_seconds:
            msg = "HTTP_HEARTBEAT_INTERVAL_SECONDS must be < HTTP_PRE_DISPATCH_LEASE_SECONDS"
            raise ValueError(msg)
        if self.http_pre_dispatch_lease_seconds > self.http_claim_max_lifetime_seconds:
            msg = "HTTP_PRE_DISPATCH_LEASE_SECONDS must be <= HTTP_CLAIM_MAX_LIFETIME_SECONDS"
            raise ValueError(msg)
        if self.http_dispatch_lease_seconds > self.http_claim_max_lifetime_seconds:
            msg = "HTTP_DISPATCH_LEASE_SECONDS must be <= HTTP_CLAIM_MAX_LIFETIME_SECONDS"
            raise ValueError(msg)
        required_dispatch_window = self.llm_timeout_seconds + self.llm_completion_safety_seconds
        if self.http_dispatch_lease_seconds < required_dispatch_window:
            msg = (
                "HTTP_DISPATCH_LEASE_SECONDS must be >= "
                "LLM_TIMEOUT_SECONDS + LLM_COMPLETION_SAFETY_SECONDS"
            )
            raise ValueError(msg)
        if self.quota_reservation_dispatch_ttl_seconds < required_dispatch_window:
            msg = (
                "QUOTA_RESERVATION_DISPATCH_TTL_SECONDS must be >= "
                "LLM_TIMEOUT_SECONDS + LLM_COMPLETION_SAFETY_SECONDS"
            )
            raise ValueError(msg)
        if self.llm_stream_idle_timeout_seconds > self.llm_stream_timeout_seconds:
            msg = "LLM_STREAM_IDLE_TIMEOUT_SECONDS must be <= LLM_STREAM_TIMEOUT_SECONDS"
            raise ValueError(msg)
        enforce_stream_window = (
            self.environment == "production"
            or "llm_stream_timeout_seconds" in self.model_fields_set
        )
        if enforce_stream_window:
            required_stream_window = (
                max(self.llm_timeout_seconds, self.llm_stream_timeout_seconds)
                + self.llm_completion_safety_seconds
            )
            if self.http_dispatch_lease_seconds < required_stream_window:
                msg = (
                    "HTTP_DISPATCH_LEASE_SECONDS must be >= "
                    "max(LLM_TIMEOUT_SECONDS, LLM_STREAM_TIMEOUT_SECONDS) + "
                    "LLM_COMPLETION_SAFETY_SECONDS"
                )
                raise ValueError(msg)
            if self.quota_reservation_dispatch_ttl_seconds < required_stream_window:
                msg = (
                    "QUOTA_RESERVATION_DISPATCH_TTL_SECONDS must be >= "
                    "max(LLM_TIMEOUT_SECONDS, LLM_STREAM_TIMEOUT_SECONDS) + "
                    "LLM_COMPLETION_SAFETY_SECONDS"
                )
                raise ValueError(msg)
        enforce_rewrite_lease = (
            self.environment == "production"
            or "llm_rewrite_timeout_seconds" in self.model_fields_set
        )
        if enforce_rewrite_lease and (
            self.http_pre_dispatch_lease_seconds < self.llm_rewrite_timeout_seconds + 5.0
        ):
            msg = "HTTP_PRE_DISPATCH_LEASE_SECONDS must be >= LLM_REWRITE_TIMEOUT_SECONDS + 5.0"
            raise ValueError(msg)
        if self.langfuse_enabled:
            if not self.langfuse_public_key or not self.langfuse_secret_key:
                msg = (
                    "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required when "
                    "LANGFUSE_ENABLED=true"
                )
                raise ValueError(msg)
            if self.environment == "production" and self.effective_langfuse_base_url.startswith(
                "http://"
            ):
                msg = "LANGFUSE_BASE_URL/LANGFUSE_HOST must use https:// in production"
                raise ValueError(msg)
        if self.environment == "production":
            if len(self.jwt_secret) < 32:
                msg = "JWT_SECRET must be at least 32 characters in production"
                raise ValueError(msg)
            if self.jwt_secret.lower() in _WEAK_JWT_SECRETS:
                msg = "JWT_SECRET uses an insecure placeholder value in production"
                raise ValueError(msg)
            if self.embedding_provider == "fake":
                msg = "EMBEDDING_PROVIDER='fake' is forbidden in production"
                raise ValueError(msg)
            if self.reranker_provider == "fake":
                msg = "RERANKER_PROVIDER='fake' is forbidden in production"
                raise ValueError(msg)
            if self.llm_provider == "fake":
                msg = "LLM_PROVIDER='fake' is forbidden in production"
                raise ValueError(msg)
            if self.llm_provider == "openai":
                if self.llm_answer_model not in ALLOWLISTED_OPENAI_MODEL_ENCODINGS:
                    msg = (
                        "LLM_ANSWER_MODEL must be one of "
                        f"{sorted(ALLOWLISTED_OPENAI_MODEL_ENCODINGS)} in production"
                    )
                    raise ValueError(msg)
                if self.effective_rewrite_model not in ALLOWLISTED_OPENAI_MODEL_ENCODINGS:
                    msg = (
                        "LLM_REWRITE_MODEL must be one of "
                        f"{sorted(ALLOWLISTED_OPENAI_MODEL_ENCODINGS)} in production"
                    )
                    raise ValueError(msg)
                if self.llm_base_url and not self.llm_allow_unverified_proxy_in_prod:
                    msg = (
                        "Custom LLM_BASE_URL proxy is disabled in production unless "
                        "LLM_ALLOW_UNVERIFIED_PROXY_IN_PROD=true"
                    )
                    raise ValueError(msg)
            elif self.llm_provider == "groq":
                if not self.groq_api_key.strip():
                    msg = "GROQ_API_KEY must not be empty when LLM_PROVIDER='groq' in production"
                    raise ValueError(msg)
                if not self.effective_llm_answer_model:
                    msg = "GROQ_MODEL must not be empty when LLM_PROVIDER='groq'"
                    raise ValueError(msg)
                if not self.effective_rewrite_model:
                    msg = "LLM_REWRITE_MODEL/GROQ_MODEL must not be empty in production"
                    raise ValueError(msg)
                if (
                    self.groq_base_url != OFFICIAL_GROQ_BASE_URL
                    and not self.llm_allow_unverified_proxy_in_prod
                ):
                    msg = (
                        "Custom GROQ_BASE_URL proxy is disabled in production unless "
                        "LLM_ALLOW_UNVERIFIED_PROXY_IN_PROD=true"
                    )
                    raise ValueError(msg)
            if self.rate_limit_chat_per_min <= 0 or self.daily_token_cap <= 0:
                msg = "RATE_LIMIT_CHAT_PER_MIN and DAILY_TOKEN_CAP must be > 0 in production"
                raise ValueError(msg)
            if (
                self.auth_rate_limit_login_per_min <= 0
                or self.auth_rate_limit_register_per_min <= 0
            ):
                msg = (
                    "AUTH_RATE_LIMIT_LOGIN_PER_MIN and "
                    "AUTH_RATE_LIMIT_REGISTER_PER_MIN must be > 0 in production"
                )
                raise ValueError(msg)
            if not self.object_store_bucket.strip():
                msg = "OBJECT_STORE_BUCKET must not be empty in production"
                raise ValueError(msg)
            if self.object_store_use_iam_role:
                if self.object_store_access_key.strip() or self.object_store_secret_key.strip():
                    msg = (
                        "OBJECT_STORE_ACCESS_KEY and OBJECT_STORE_SECRET_KEY must be empty "
                        "when OBJECT_STORE_USE_IAM_ROLE=true in production"
                    )
                    raise ValueError(msg)
            elif not (
                self.object_store_access_key.strip() and self.object_store_secret_key.strip()
            ):
                msg = (
                    "OBJECT_STORE_ACCESS_KEY and OBJECT_STORE_SECRET_KEY must both be set "
                    "in production unless OBJECT_STORE_USE_IAM_ROLE=true"
                )
                raise ValueError(msg)
            if not self.allowed_origins:
                msg = "ALLOWED_ORIGINS must contain at least one HTTPS origin in production"
                raise ValueError(msg)
            self.allowed_origins = [
                _normalize_production_origin(origin) for origin in self.allowed_origins
            ]
            if self.embedding_base_url:
                if not self.embedding_base_url.startswith("https://"):
                    msg = "EMBEDDING_BASE_URL must use https:// in production"
                    raise ValueError(msg)
                parsed_embedding_url = urlsplit(self.embedding_base_url)
                if not parsed_embedding_url.netloc:
                    msg = "EMBEDDING_BASE_URL must be a valid URL in production"
                    raise ValueError(msg)
                if (
                    parsed_embedding_url.hostname != "api.openai.com"
                    and not self.embedding_allow_unverified_proxy_in_prod
                ):
                    msg = (
                        "Custom EMBEDDING_BASE_URL proxy is disabled in production unless "
                        "EMBEDDING_ALLOW_UNVERIFIED_PROXY_IN_PROD=true"
                    )
                    raise ValueError(msg)
            if self.trust_proxy_headers and not self.trusted_proxy_cidrs:
                msg = (
                    "TRUSTED_PROXY_CIDRS must be configured when TRUST_PROXY_HEADERS=true "
                    "in production"
                )
                raise ValueError(msg)
        return self

    @property
    def effective_cookie_secure(self) -> bool:
        """Whether auth cookies require HTTPS."""
        if self.cookie_secure is not None:
            return self.cookie_secure
        return self.environment == "production" or not self.debug

    @property
    def effective_cookie_domain(self) -> str | None:
        """Cookie domain; None for localhost so browsers/HTTPX store host-only cookies."""
        if not self.cookie_domain or self.cookie_domain == "localhost":
            return None
        return self.cookie_domain

    @property
    def database_url_sync(self) -> str:
        """Synchronous database URL for Alembic migrations."""
        return self.database_url.replace("+asyncpg", "+psycopg2")

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload size per file in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_request_upload_bytes(self) -> int:
        """Maximum cumulative upload size per request in bytes."""
        return self.max_request_upload_mb * 1024 * 1024

    @property
    def effective_object_store_public_endpoint(self) -> str:
        """Browser-accessible S3 endpoint used when signing pre-signed download URLs."""
        if self.object_store_public_endpoint:
            return self.object_store_public_endpoint
        return self.object_store_endpoint

    @property
    def effective_embedding_api_key(self) -> str:
        """Embedding API key, falling back to LLM_API_KEY when omitted."""
        return (self.embedding_api_key or self.llm_api_key).strip()

    @property
    def effective_embedding_cache_dir(self) -> str | None:
        """Resolved cache directory for local embedding weights (falls back to reranker cache)."""
        clean = self.embedding_cache_dir.strip() or self.reranker_cache_dir.strip()
        return clean or None

    @property
    def effective_embedding_local_files_only(self) -> bool:
        """Whether local embedding initialization must run offline using cached weights only."""
        if self.embedding_local_files_only is not None:
            return self.embedding_local_files_only
        return self.reranker_local_files_only

    @property
    def chroma_base_url(self) -> str:
        """HTTP(S) base URL for the ChromaDB server."""
        scheme = "https" if self.chroma_ssl else "http"
        return f"{scheme}://{self.chroma_host}:{self.chroma_port}"

    @property
    def llm_max_history_messages(self) -> int:
        """Maximum prior user/assistant messages loaded (2 * llm_max_history_turns)."""
        return 2 * self.llm_max_history_turns

    @property
    def effective_llm_answer_model(self) -> str:
        """Primary answer model resolved from active LLM provider."""
        if self.llm_provider == "groq":
            return self.groq_model.strip()
        return self.llm_answer_model

    @property
    def effective_rewrite_model(self) -> str:
        """Model identifier used for conversational query rewriting."""
        explicit = self.llm_rewrite_model.strip()
        if explicit:
            return explicit
        if self.llm_provider == "groq":
            return self.groq_rewrite_model.strip() or self.effective_llm_answer_model
        return self.effective_llm_answer_model

    @property
    def effective_langfuse_base_url(self) -> str:
        """Resolved Langfuse endpoint preferring LANGFUSE_BASE_URL over legacy LANGFUSE_HOST."""
        return self.langfuse_base_url or self.langfuse_host or DEFAULT_LANGFUSE_BASE_URL

    @property
    def langfuse_is_active(self) -> bool:
        """True only when Langfuse tracing is explicitly opted in with both credentials."""
        return bool(self.langfuse_enabled and self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def langfuse_ingestion_is_active(self) -> bool:
        """True only when Langfuse tracing and worker ingestion tracing are both opted in."""
        return bool(self.langfuse_is_active and self.langfuse_trace_ingestion)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings. Fails fast on invalid config."""
    return Settings()
