"""Unit tests for S3ObjectStore internal and public endpoint SigV4 signing."""

from __future__ import annotations

from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from documind.storage.object_store import S3ObjectStore


async def test_s3_object_store_reuses_client_when_public_endpoint_matches_or_omitted() -> None:
    default_store = S3ObjectStore(
        endpoint_url="http://localhost:9000/",
        bucket="documind",
        access_key="minioadmin",
        secret_key="minioadmin",
    )
    assert default_store._public_client is default_store._client

    same_store = S3ObjectStore(
        endpoint_url="http://localhost:9000",
        public_endpoint_url="http://localhost:9000/",
        bucket="documind",
        access_key="minioadmin",
        secret_key="minioadmin",
    )
    assert same_store._public_client is same_store._client


async def test_s3_object_store_signs_presigned_url_against_public_endpoint() -> None:
    split_store = S3ObjectStore(
        endpoint_url="http://minio:9000",
        public_endpoint_url="http://localhost:9000",
        bucket="documind",
        access_key="minioadmin",
        secret_key="minioadmin",
        region="us-east-1",
    )
    internal_only_store = S3ObjectStore(
        endpoint_url="http://minio:9000",
        bucket="documind",
        access_key="minioadmin",
        secret_key="minioadmin",
        region="us-east-1",
    )

    assert split_store._client.meta.endpoint_url == "http://minio:9000"
    assert split_store._public_client.meta.endpoint_url == "http://localhost:9000"

    key = "workspaces/ws-1/doc-1/original"
    public_url = await split_store.signed_url(key, 300, filename='report "2026".pdf')
    internal_url = await internal_only_store.signed_url(key, 300, filename='report "2026".pdf')

    parsed_public = urlparse(public_url)
    parsed_internal = urlparse(internal_url)
    qs_public = parse_qs(parsed_public.query)
    qs_internal = parse_qs(parsed_internal.query)

    assert parsed_public.scheme == "http"
    assert parsed_public.netloc == "localhost:9000"
    assert parsed_public.path == f"/documind/{key}"
    assert qs_public["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
    assert qs_public["X-Amz-SignedHeaders"] == ["host"]
    assert qs_public["response-content-disposition"] == ['attachment; filename="report _2026_.pdf"']

    # Confirm SigV4 signature was computed against localhost:9000 rather than minio:9000
    assert parsed_internal.netloc == "minio:9000"
    assert qs_public["X-Amz-Signature"] != qs_internal["X-Amz-Signature"]


def test_s3_client_omits_static_keys_in_iam_role_mode() -> None:
    captured: list[dict[str, object]] = []

    def _fake_client(service_name: str, **kwargs: object) -> object:
        captured.append({"service_name": service_name, **kwargs})
        return object()

    with patch("documind.storage.object_store.boto3.client", new=_fake_client):
        S3ObjectStore(
            endpoint_url="https://s3.example.com",
            bucket="documind",
            access_key="",
            secret_key="",
            use_iam_role=True,
        )

    assert captured
    assert all(kwargs["service_name"] == "s3" for kwargs in captured)
    assert all("aws_access_key_id" not in kwargs for kwargs in captured)
    assert all("aws_secret_access_key" not in kwargs for kwargs in captured)


def test_s3_client_keeps_static_keys_outside_iam_role_mode() -> None:
    captured: list[dict[str, object]] = []

    def _fake_client(service_name: str, **kwargs: object) -> object:
        captured.append({"service_name": service_name, **kwargs})
        return object()

    with patch("documind.storage.object_store.boto3.client", new=_fake_client):
        S3ObjectStore(
            endpoint_url="https://s3.example.com",
            bucket="documind",
            access_key="static-access-key",
            secret_key="static-secret-key",
        )

    assert captured
    assert captured[0]["aws_access_key_id"] == "static-access-key"
    assert captured[0]["aws_secret_access_key"] == "static-secret-key"
