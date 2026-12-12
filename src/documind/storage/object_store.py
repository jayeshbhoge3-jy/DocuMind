"""S3-compatible ObjectStore adapter backed by boto3 (MinIO locally, S3 in prod)."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from documind.core.logging import get_logger

logger = get_logger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def sanitize_attachment_filename(filename: str | None) -> str:
    """Sanitize filename for safe use in Content-Disposition header."""
    if not filename:
        return "document"
    cleaned = _SAFE_FILENAME_RE.sub("_", filename.strip()).strip(" .")
    return cleaned[:150] or "document"


def _build_s3_client(
    *,
    endpoint_url: str,
    access_key: str,
    secret_key: str,
    region: str,
    addressing_style: Literal["auto", "path", "virtual"] = "path",
    use_iam_role: bool = False,
    connect_timeout: int = 5,
    read_timeout: int = 30,
    max_attempts: int | None = None,
) -> Any:
    """Create a SigV4 boto3 S3 client with configurable addressing style.

    When ``use_iam_role`` is true, static keys are omitted so boto3 resolves
    ambient credentials (instance profile, ECS task role, or environment).
    """
    config_kwargs: dict[str, Any] = {
        "signature_version": "s3v4",
        "s3": {"addressing_style": addressing_style},
        "connect_timeout": connect_timeout,
        "read_timeout": read_timeout,
    }
    if max_attempts is not None:
        config_kwargs["retries"] = {"total_max_attempts": max_attempts, "mode": "standard"}
    client_kwargs: dict[str, Any] = {
        "endpoint_url": endpoint_url,
        "region_name": region,
        "config": Config(**config_kwargs),
    }
    if not use_iam_role:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key
    return boto3.client("s3", **client_kwargs)


class S3ObjectStore:
    """Async wrapper around boto3 S3 client implementing the ObjectStore port."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "us-east-1",
        public_endpoint_url: str | None = None,
        addressing_style: Literal["auto", "path", "virtual"] = "path",
        use_iam_role: bool = False,
    ) -> None:
        self._bucket = bucket
        internal_endpoint = endpoint_url.strip().rstrip("/")
        public_endpoint = (public_endpoint_url or "").strip().rstrip("/")

        self._client: Any = _build_s3_client(
            endpoint_url=internal_endpoint,
            access_key=access_key,
            secret_key=secret_key,
            region=region,
            addressing_style=addressing_style,
            use_iam_role=use_iam_role,
        )
        self._health_client: Any = _build_s3_client(
            endpoint_url=internal_endpoint,
            access_key=access_key,
            secret_key=secret_key,
            region=region,
            addressing_style=addressing_style,
            use_iam_role=use_iam_role,
            connect_timeout=2,
            read_timeout=2,
            max_attempts=1,
        )
        if public_endpoint and public_endpoint != internal_endpoint:
            self._public_client: Any = _build_s3_client(
                endpoint_url=public_endpoint,
                access_key=access_key,
                secret_key=secret_key,
                region=region,
                addressing_style=addressing_style,
                use_iam_role=use_iam_role,
            )
        else:
            self._public_client = self._client

    async def check_health(self) -> None:
        """Verify S3/MinIO reachability and bucket readiness using bounded head_bucket."""
        await asyncio.to_thread(self._health_client.head_bucket, Bucket=self._bucket)

    async def ensure_bucket(self) -> None:
        """Create the configured bucket if it does not already exist."""

        def _ensure() -> None:
            try:
                self._client.head_bucket(Bucket=self._bucket)
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code in ("404", "NoSuchBucket", "NotFound"):
                    self._client.create_bucket(Bucket=self._bucket)
                    logger.info("object_store_bucket_created", bucket=self._bucket)
                else:
                    raise

        await asyncio.to_thread(_ensure)

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        """Upload raw bytes to object storage."""

        def _put() -> None:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )

        await asyncio.to_thread(_put)

    async def get(self, key: str) -> bytes:
        """Download object bytes from storage."""

        def _get() -> bytes:
            resp = self._client.get_object(Bucket=self._bucket, Key=key)
            body = resp["Body"]
            try:
                data: bytes = body.read()
                return data
            finally:
                body.close()

        return await asyncio.to_thread(_get)

    async def signed_url(self, key: str, ttl_seconds: int, *, filename: str | None = None) -> str:
        """Generate a short-lived pre-signed GET URL with Content-Disposition attachment."""
        safe_name = sanitize_attachment_filename(filename)

        def _sign() -> str:
            url: str = self._public_client.generate_presigned_url(
                "get_object",
                Params={
                    "Bucket": self._bucket,
                    "Key": key,
                    "ResponseContentDisposition": f'attachment; filename="{safe_name}"',
                },
                ExpiresIn=ttl_seconds,
            )
            return url

        return await asyncio.to_thread(_sign)

    async def delete(self, key: str) -> None:
        """Delete an object from storage."""

        def _delete() -> None:
            self._client.delete_object(Bucket=self._bucket, Key=key)

        await asyncio.to_thread(_delete)
