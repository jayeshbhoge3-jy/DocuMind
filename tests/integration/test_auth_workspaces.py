"""Integration tests for Phase 1: Auth, Cookies, CSRF, Workspaces, Isolation, DB Constraints."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from documind.api.app import create_app
from documind.storage.models import ChunkModel, DocumentModel, UserModel, WorkspaceModel

pytestmark = pytest.mark.integration

_TRUSTED_HEADERS = {"Origin": "http://localhost:8080"}


async def test_migration_0002_creates_all_core_tables(db_session: AsyncSession) -> None:
    """Verify core migrations created all 9 PRD tables and stamped head revision."""
    rev = (await db_session.execute(text("SELECT version_num FROM alembic_version"))).scalar_one()
    assert rev == "0005"

    rows = (
        (
            await db_session.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename != 'alembic_version'"
                )
            )
        )
        .scalars()
        .all()
    )
    expected = {
        "users",
        "workspaces",
        "memberships",
        "documents",
        "chunks",
        "ingestion_jobs",
        "conversations",
        "messages",
        "feedback",
    }
    assert expected.issubset(set(rows))


async def test_auth_register_login_me_logout_and_cookie_security(
    api_client: AsyncClient,
) -> None:
    """Full auth lifecycle with httpOnly/SameSite cookie verification and logout clearing."""
    # Register (mixed-case email normalized to lowercase)
    reg = await api_client.post(
        "/api/v1/auth/register",
        json={"email": "Alice@Example.com", "password": "strong-password-123"},
        headers=_TRUSTED_HEADERS,
    )
    assert reg.status_code == 201
    user_data = reg.json()
    assert user_data["email"] == "alice@example.com"
    assert user_data["status"] == "active"
    assert "password" not in user_data
    assert "password_hash" not in user_data

    set_cookie = reg.headers.get("set-cookie", "")
    assert "documind_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie

    # /auth/me succeeds with session cookie
    me_resp = await api_client.get("/api/v1/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["id"] == user_data["id"]

    # Case-insensitive duplicate email returns 409
    dup = await api_client.post(
        "/api/v1/auth/register",
        json={"email": "ALICE@example.com", "password": "another-password-123"},
        headers=_TRUSTED_HEADERS,
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "EMAIL_ALREADY_EXISTS"

    # Logout clears cookie
    logout = await api_client.post("/api/v1/auth/logout", headers=_TRUSTED_HEADERS)
    assert logout.status_code == 204
    clear_cookie = logout.headers.get("set-cookie", "")
    assert "Max-Age=0" in clear_cookie or 'documind_session=""' in clear_cookie

    # /auth/me now fails with 401
    me_after = await api_client.get("/api/v1/auth/me")
    assert me_after.status_code == 401

    # Wrong password returns 401
    bad_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "wrong-password"},
        headers=_TRUSTED_HEADERS,
    )
    assert bad_login.status_code == 401

    # Valid login sets fresh cookie
    good_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "Alice@Example.com", "password": "strong-password-123"},
        headers=_TRUSTED_HEADERS,
    )
    assert good_login.status_code == 200
    assert "documind_session=" in good_login.headers.get("set-cookie", "")


async def test_concurrent_duplicate_registrations_return_clean_409(db_env: str) -> None:
    """Two simultaneous registrations for the same email yield one 201 and one 409 (never 500)."""
    app = create_app()
    transport = ASGITransport(app=app)
    async with (
        AsyncClient(transport=transport, base_url="http://localhost:8080") as c1,
        AsyncClient(transport=transport, base_url="http://localhost:8080") as c2,
    ):
        r1, r2 = await asyncio.gather(
            c1.post(
                "/api/v1/auth/register",
                json={"email": "race@example.com", "password": "password-12345"},
                headers=_TRUSTED_HEADERS,
            ),
            c2.post(
                "/api/v1/auth/register",
                json={"email": "RACE@example.com", "password": "password-12345"},
                headers=_TRUSTED_HEADERS,
            ),
        )
    statuses = sorted([r1.status_code, r2.status_code])
    assert statuses == [201, 409]


async def test_csrf_origin_protection_on_cookie_authenticated_mutations(
    api_client: AsyncClient,
) -> None:
    """Cookie-authenticated state-changing requests require a trusted Origin/Referer."""
    reg = await api_client.post(
        "/api/v1/auth/register",
        json={"email": "csrf@example.com", "password": "strong-password-123"},
        headers=_TRUSTED_HEADERS,
    )
    assert reg.status_code == 201

    # Missing Origin and Referer -> 403
    no_origin = await api_client.post("/api/v1/workspaces", json={"name": "No Origin WS"})
    assert no_origin.status_code == 403
    assert no_origin.json()["error"]["code"] == "CSRF_ORIGIN_MISMATCH"

    # Untrusted Origin -> 403
    evil_origin = await api_client.post(
        "/api/v1/workspaces",
        json={"name": "Evil WS"},
        headers={"Origin": "https://evil.example.com"},
    )
    assert evil_origin.status_code == 403

    # Untrusted Origin on logout -> 403
    evil_logout = await api_client.post(
        "/api/v1/auth/logout",
        headers={"Origin": "https://evil.example.com"},
    )
    assert evil_logout.status_code == 403

    # Trusted Origin -> 201
    ok = await api_client.post(
        "/api/v1/workspaces",
        json={"name": "Trusted WS"},
        headers=_TRUSTED_HEADERS,
    )
    assert ok.status_code == 201


async def test_workspace_creation_listing_and_404_cross_tenant_isolation(db_env: str) -> None:
    """User A creates/lists workspaces; User B receives 404 for User A's workspace."""
    app = create_app()
    transport = ASGITransport(app=app)

    async with (
        AsyncClient(transport=transport, base_url="http://localhost:8080") as client_a,
        AsyncClient(transport=transport, base_url="http://localhost:8080") as client_b,
        AsyncClient(transport=transport, base_url="http://localhost:8080") as anon,
    ):
        # Unauthenticated request returns 401
        unauth = await anon.get("/api/v1/workspaces")
        assert unauth.status_code == 401

        reg_a = await client_a.post(
            "/api/v1/auth/register",
            json={"email": "usera@example.com", "password": "password-user-a"},
            headers=_TRUSTED_HEADERS,
        )
        assert reg_a.status_code == 201
        user_a_id = reg_a.json()["id"]

        reg_b = await client_b.post(
            "/api/v1/auth/register",
            json={"email": "userb@example.com", "password": "password-user-b"},
            headers=_TRUSTED_HEADERS,
        )
        assert reg_b.status_code == 201

        # User A creates workspace
        create_a = await client_a.post(
            "/api/v1/workspaces",
            json={"name": "  Alpha Research  "},
            headers=_TRUSTED_HEADERS,
        )
        assert create_a.status_code == 201
        ws_a = create_a.json()
        assert ws_a["owner_id"] == user_a_id
        assert ws_a["name"] == "Alpha Research"
        assert ws_a["role"] == "owner"

        # User A lists workspaces
        list_a = await client_a.get("/api/v1/workspaces")
        assert list_a.status_code == 200
        assert [w["id"] for w in list_a.json()] == [ws_a["id"]]

        # User A can fetch own workspace
        get_a = await client_a.get(f"/api/v1/workspaces/{ws_a['id']}")
        assert get_a.status_code == 200

        # User B does not see User A's workspace in list
        list_b = await client_b.get("/api/v1/workspaces")
        assert list_b.status_code == 200
        assert list_b.json() == []

        # Cross-tenant isolation: User B gets 404 (not 403, not 200) for User A's workspace
        cross = await client_b.get(f"/api/v1/workspaces/{ws_a['id']}")
        assert cross.status_code == 404
        assert cross.json()["error"]["code"] == "NOT_FOUND"

        # Missing workspace UUID also returns 404
        missing = await client_b.get(f"/api/v1/workspaces/{uuid4()}")
        assert missing.status_code == 404


async def test_database_constraints_and_composite_fk_integrity(
    db_session: AsyncSession,
) -> None:
    """Verify composite FK (chunks->documents), CHECK constraints, and partial dedupe index."""
    user = UserModel(email="dbcheck@example.com", password_hash="hash", status="active")
    db_session.add(user)
    await db_session.flush()

    ws1 = WorkspaceModel(owner_id=user.id, name="WS One")
    ws2 = WorkspaceModel(owner_id=user.id, name="WS Two")
    db_session.add_all([ws1, ws2])
    await db_session.flush()

    doc1 = DocumentModel(
        workspace_id=ws1.id,
        uploader_id=user.id,
        kind="pdf",
        filename="policy.pdf",
        sha256="abc123",
        storage_key="workspaces/1/doc/original",
        status="indexed",
    )
    db_session.add(doc1)
    await db_session.commit()

    # Capture scalar UUIDs before rollback expires ORM attributes
    user_id = user.id
    ws1_id = ws1.id
    ws2_id = ws2.id
    doc1_id = doc1.id

    # 1. Composite FK blocks chunk linking doc1 (ws1) to ws2
    bad_chunk = ChunkModel(
        id=uuid4(),
        document_id=doc1_id,
        workspace_id=ws2_id,
        chunk_index=0,
        content="cross-tenant mismatch",
        token_count=3,
        content_hash="h1",
        chunker_version="rc-512-64-v1",
        embedding_model="fake",
    )
    db_session.add(bad_chunk)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # 2. Partial unique index documents_dedupe blocks duplicate active sha256 in same workspace
    dup_doc = DocumentModel(
        workspace_id=ws1_id,
        uploader_id=user_id,
        kind="pdf",
        filename="policy-copy.pdf",
        sha256="abc123",
        storage_key="workspaces/1/doc2/original",
        status="queued",
    )
    db_session.add(dup_doc)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

    # 3. Soft-deleting doc1 allows re-uploading same sha256 in ws1
    await db_session.execute(
        text("UPDATE documents SET deleted_at = :now, status = 'deleted' WHERE id = :id"),
        {"now": datetime.now(UTC), "id": doc1_id},
    )
    await db_session.commit()

    reupload = DocumentModel(
        workspace_id=ws1_id,
        uploader_id=user_id,
        kind="pdf",
        filename="policy-reupload.pdf",
        sha256="abc123",
        storage_key="workspaces/1/doc3/original",
        status="queued",
    )
    db_session.add(reupload)
    await db_session.commit()

    # 4. CHECK constraint rejects invalid document kind
    bad_kind = DocumentModel(
        workspace_id=ws1_id,
        uploader_id=user_id,
        kind="exe",
        sha256="deadbeef",
        storage_key="bad",
    )
    db_session.add(bad_kind)
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()
