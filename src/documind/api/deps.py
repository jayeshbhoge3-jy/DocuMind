"""FastAPI dependencies for authentication, CSRF/Origin checks, and tenant isolation."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.errors import AuthenticationError, ForbiddenError
from documind.core.logging import get_logger
from documind.core.security import decode_access_token, validate_csrf_origin
from documind.core.settings import Settings, get_settings
from documind.domain.models import UserDTO, WorkspaceDTO
from documind.services.auth_service import AuthService
from documind.services.workspace_service import WorkspaceService
from documind.storage.database import get_session
from documind.storage.repositories import UserRepository, WorkspaceRepository

logger = get_logger(__name__)

_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

AppSettings = Annotated[Settings, Depends(get_settings)]
DbSession = Annotated[AsyncSession, Depends(get_session)]


async def verify_csrf_origin(
    request: Request,
    settings: AppSettings,
) -> None:
    """Enforce Origin/Referer validation on cookie-authenticated state-changing requests.

    Prevents cross-site request forgery when session JWTs are carried in httpOnly cookies.
    """
    if request.method.upper() not in _STATE_CHANGING_METHODS:
        return

    has_session_cookie = settings.cookie_name in request.cookies
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")

    if has_session_cookie:
        if not validate_csrf_origin(origin, referer, settings.allowed_origins):
            logger.warning(
                "csrf_origin_rejected",
                method=request.method,
                path=request.url.path,
            )
            raise ForbiddenError(
                code="CSRF_ORIGIN_MISMATCH",
                message="Cross-origin state-changing request rejected.",
            )
    elif (origin or referer) and not validate_csrf_origin(
        origin, referer, settings.allowed_origins
    ):
        # Defense-in-depth for pre-auth endpoints (login/register) if browser sends Origin
        logger.warning(
            "csrf_origin_rejected",
            method=request.method,
            path=request.url.path,
        )
        raise ForbiddenError(
            code="CSRF_ORIGIN_MISMATCH",
            message="Cross-origin state-changing request rejected.",
        )


async def get_current_user(
    request: Request,
    session: DbSession,
    settings: AppSettings,
) -> UserDTO:
    """Resolve and validate the currently authenticated user from the session cookie."""
    token = request.cookies.get(settings.cookie_name)
    if not token:
        raise AuthenticationError("Authentication required")

    user_id = decode_access_token(token, settings)
    auth_service = AuthService(UserRepository(session), settings)
    return await auth_service.get_active_user(user_id)


CurrentUser = Annotated[UserDTO, Depends(get_current_user)]


async def require_membership(
    workspace_id: UUID,
    current_user: CurrentUser,
    session: DbSession,
) -> WorkspaceDTO:
    """Verify workspace membership; returns 404 NOT_FOUND for missing or unauthorized access."""
    service = WorkspaceService(WorkspaceRepository(session))
    return await service.get_workspace(workspace_id=workspace_id, user_id=current_user.id)


ActiveWorkspace = Annotated[WorkspaceDTO, Depends(require_membership)]
