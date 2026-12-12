"""Authentication routes: register, login, logout, current user."""

from __future__ import annotations

import hashlib

from fastapi import APIRouter, Depends, Request, Response, status

from documind.api.deps import AppSettings, CurrentUser, DbSession, verify_csrf_origin
from documind.api.schemas import LoginRequest, RegisterRequest, UserResponse
from documind.core.errors import RateLimitError
from documind.core.logging import get_logger
from documind.core.rate_limit import BoundedSlidingWindowLimiter, extract_client_ip
from documind.core.settings import Settings
from documind.domain.models import UserDTO
from documind.services.auth_service import AuthService
from documind.storage.repositories import UserRepository

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


def get_auth_rate_limiter(request: Request, settings: AppSettings) -> BoundedSlidingWindowLimiter:
    """Resolve app-scoped bounded auth rate limiter."""
    limiter: BoundedSlidingWindowLimiter | None = getattr(
        request.app.state, "auth_rate_limiter", None
    )
    if limiter is None:
        limiter = BoundedSlidingWindowLimiter(max_keys=settings.auth_rate_limit_max_keys)
        request.app.state.auth_rate_limiter = limiter
    return limiter


def _hash_email_key(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:32]


def _set_session_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        key=settings.cookie_name,
        value=token,
        max_age=settings.jwt_expire_minutes * 60,
        path="/",
        domain=settings.effective_cookie_domain,
        secure=settings.effective_cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _clear_session_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=settings.cookie_name,
        path="/",
        domain=settings.effective_cookie_domain,
        secure=settings.effective_cookie_secure,
        httponly=True,
        samesite="lax",
    )


def _to_user_response(user: UserDTO) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        status=user.status,
        created_at=user.created_at,
    )


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_csrf_origin)],
)
async def register(
    request: Request,
    body: RegisterRequest,
    response: Response,
    session: DbSession,
    settings: AppSettings,
) -> UserResponse:
    """Register a new user account and establish an httpOnly JWT session cookie."""
    client_ip = extract_client_ip(
        request,
        trust_proxy_headers=settings.trust_proxy_headers,
        trusted_proxy_cidrs=settings.trusted_proxy_cidrs,
    )
    limiter = get_auth_rate_limiter(request, settings)
    retry_after = limiter.check_and_consume(
        [
            (
                f"register:ip:{client_ip}",
                settings.auth_rate_limit_register_per_min,
                settings.auth_rate_limit_window_seconds,
            )
        ]
    )
    if retry_after is not None:
        logger.warning("auth_rate_limited", endpoint="register", retry_after=retry_after)
        raise RateLimitError(retry_after=retry_after)

    service = AuthService(UserRepository(session), settings)
    user = await service.register(email=body.email, password=body.password)
    token = service.issue_session_token(user.id)
    _set_session_cookie(response, token, settings)
    return _to_user_response(user)


@router.post(
    "/login",
    response_model=UserResponse,
    dependencies=[Depends(verify_csrf_origin)],
)
async def login(
    request: Request,
    body: LoginRequest,
    response: Response,
    session: DbSession,
    settings: AppSettings,
) -> UserResponse:
    """Authenticate with email and password and set an httpOnly JWT session cookie."""
    client_ip = extract_client_ip(
        request,
        trust_proxy_headers=settings.trust_proxy_headers,
        trusted_proxy_cidrs=settings.trusted_proxy_cidrs,
    )
    limiter = get_auth_rate_limiter(request, settings)
    retry_after = limiter.check_and_consume(
        [
            (
                f"login:ip:{client_ip}",
                settings.auth_rate_limit_login_per_min,
                settings.auth_rate_limit_window_seconds,
            ),
            (
                f"login:acct:{_hash_email_key(body.email)}",
                settings.auth_rate_limit_login_per_min,
                settings.auth_rate_limit_window_seconds,
            ),
        ]
    )
    if retry_after is not None:
        logger.warning("auth_rate_limited", endpoint="login", retry_after=retry_after)
        raise RateLimitError(retry_after=retry_after)

    service = AuthService(UserRepository(session), settings)
    user = await service.authenticate(email=body.email, password=body.password)
    token = service.issue_session_token(user.id)
    _set_session_cookie(response, token, settings)
    return _to_user_response(user)


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(verify_csrf_origin)],
)
async def logout(
    response: Response,
    settings: AppSettings,
) -> Response:
    """Clear the authentication session cookie."""
    _clear_session_cookie(response, settings)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response


@router.get("/me", response_model=UserResponse)
async def me(current_user: CurrentUser) -> UserResponse:
    """Return the authenticated user's profile."""
    return _to_user_response(current_user)
