"""Workspace service: creation, listing, and membership-enforced lookup."""

from __future__ import annotations

from uuid import UUID

from documind.core.errors import NotFoundError, ValidationError
from documind.core.logging import get_logger
from documind.domain.models import WorkspaceDTO
from documind.storage.repositories import WorkspaceRepository

logger = get_logger(__name__)


class WorkspaceService:
    """Manages workspace lifecycle with strict tenant membership enforcement."""

    def __init__(self, workspace_repo: WorkspaceRepository) -> None:
        self._workspaces = workspace_repo

    async def create_workspace(self, owner_id: UUID, name: str) -> WorkspaceDTO:
        """Create a workspace owned by the authenticated user."""
        trimmed = name.strip()
        if not trimmed:
            raise ValidationError("INVALID_WORKSPACE_NAME", "Workspace name cannot be empty.")
        ws = await self._workspaces.create_with_owner(owner_id=owner_id, name=trimmed)
        logger.info("workspace_created", workspace_id=str(ws.id), owner_id=str(owner_id))
        return ws

    async def list_workspaces(self, user_id: UUID) -> list[WorkspaceDTO]:
        """List workspaces where the authenticated user is a member."""
        return await self._workspaces.list_for_user(user_id)

    async def get_workspace(self, workspace_id: UUID, user_id: UUID) -> WorkspaceDTO:
        """Return workspace only if user is a member; otherwise 404 NOT_FOUND."""
        ws = await self._workspaces.get_for_member(workspace_id=workspace_id, user_id=user_id)
        if ws is None:
            raise NotFoundError("Workspace not found")
        return ws
