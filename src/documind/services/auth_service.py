"""Authentication service: registration, credential verification, session issuance."""

from __future__ import annotations

from uuid import UUID

from documind.core.errors import AuthenticationError
from documind.core.logging import get_logger
from documind.core.security import (
    create_access_token,
    dummy_verify_password,
    hash_password,
    verify_password,
)
from documind.core.settings import Settings
from documind.domain.models import UserDTO
from documind.storage.repositories import UserRepository

logger = get_logger(__name__)


class AuthService:
    """Handles user registration, login verification, and active session lookup."""

    def __init__(self, user_repo: UserRepository, settings: Settings) -> None:
        self._users = user_repo
        self._settings = settings

    async def register(self, email: str, password: str) -> UserDTO:
        """Register a new user with an Argon2id password hash."""
        password_hash = hash_password(password)
        user = await self._users.create(email=email, password_hash=password_hash)
        logger.info("user_registered", user_id=str(user.id))
        return user

    async def authenticate(self, email: str, password: str) -> UserDTO:
        """Verify email and password, returning the active user or raising 401."""
        user = await self._users.get_by_email(email)
        if user is None:
            dummy_verify_password(password)
            raise AuthenticationError("Invalid email or password")

        if not verify_password(password, user.password_hash):
            raise AuthenticationError("Invalid email or password")

        if user.status != "active":
            raise AuthenticationError("Account is disabled")

        logger.info("user_authenticated", user_id=str(user.id))
        return UserDTO(
            id=user.id,
            email=user.email,
            status=user.status,
            created_at=user.created_at,
        )

    async def get_active_user(self, user_id: UUID) -> UserDTO:
        """Fetch an active user by ID for session validation."""
        user = await self._users.get_by_id(user_id)
        if user is None or user.status != "active":
            raise AuthenticationError("Invalid or expired session")
        return UserDTO(
            id=user.id,
            email=user.email,
            status=user.status,
            created_at=user.created_at,
        )

    def issue_session_token(self, user_id: UUID) -> str:
        """Issue a signed JWT session token for the authenticated user."""
        return create_access_token(user_id, self._settings)
