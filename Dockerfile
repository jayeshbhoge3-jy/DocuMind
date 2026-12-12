# DocuMind — multi-stage Dockerfile
# Shared image for API and Worker (different CMD in docker-compose)

# ---------------------------------------------------------------------------
# Stage 1: Build dependencies
# ---------------------------------------------------------------------------
FROM python:3.14-slim AS builder

WORKDIR /build

# Install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy hash-verified runtime lockfile and install dependencies first for caching
COPY requirements.lock ./
RUN pip install --no-cache-dir --ignore-installed --require-hashes --prefix=/install -r requirements.lock

# Copy application package and install without dependencies
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps --prefix=/install .

# ---------------------------------------------------------------------------
# Stage 2: Runtime
# ---------------------------------------------------------------------------
FROM python:3.14-slim AS runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY src/ ./src/
COPY workers/ ./workers/
COPY migrations/ ./migrations/
COPY alembic.ini ./

# Non-root user for security and writable cache mount point
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/.cache/fastembed \
    && chown -R appuser:appuser /app/.cache
USER appuser

# Default command (overridden in docker-compose per service)
CMD ["uvicorn", "documind.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
